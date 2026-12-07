"""
serialize_client.py  --  CryptoTensors SERIALIZATION (client side)

The model files being secured live on the CLIENT. This script turns them into
an encrypted, signed CryptoTensors model file that can be shipped to the
server. (Deserialization / decryption is the server's job and is NOT here.)

Inputs (client side):
  model.safetensors   headers + weight tensors of the base model
  header.json         header file kept in the repo (model info + encryption policy)
  weights.pt          extra / updated weight tensors (PyTorch state dict)

Pipeline (matches the CryptoTensors diagram):
  1. Read headers + weight tensors from model.safetensors and weights.pt
  2. DEK random generation           -> dek_generation.py   (one DEK per tensor)
  3. Fine-grained encryption          -> fine_grained_encryption.py (AES-256-GCM)
  4. DEK wrapping with master key     -> key_wrapping.py     (AES-256-KW)
  5. Metadata + header generation     -> here
  6. Sign header with sign key        -> signing.py          (Ed25519)
  7. Write CryptoTensors model file   -> here

Output layout is the safetensors layout:
  [8-byte little-endian header length][JSON header][encrypted tensor bytes]
Tensor entries keep their original dtype/shape/data_offsets; all crypto
material lives in "__metadata__" under "cryptotensors.*" keys.

Usage:
  python serialize_client.py
  python serialize_client.py --model model.safetensors --header header.json \
      --weights weights.pt --output model.cryptotensors --keys-dir keys
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from dek_generation import generate_tensor_deks
from fine_grained_encryption import CIPHER_ALGORITHM, encrypt_tensor
from key_wrapping import WRAP_ALGORITHM, load_or_create_master_key, master_key_id, wrap_deks
from signing import load_or_create_signing_key, sign_header

FORMAT_VERSION = "1.0"
META_PREFIX = "cryptotensors."
MAX_HEADER_BYTES = 100 * 1024 * 1024  # same sanity limit safetensors uses

# safetensors dtype string -> bytes per element
DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

TORCH_TO_ST_DTYPE = {
    torch.bool: "BOOL", torch.uint8: "U8", torch.int8: "I8",
    torch.int16: "I16", torch.int32: "I32", torch.int64: "I64",
    torch.float16: "F16", torch.bfloat16: "BF16",
    torch.float32: "F32", torch.float64: "F64",
}
for _name, _st in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
    if hasattr(torch, _name):
        TORCH_TO_ST_DTYPE[getattr(torch, _name)] = _st

# name -> (dtype string, shape, raw little-endian bytes)
TensorRecord = Tuple[str, List[int], bytes]


# --------------------------------------------------------------------------- #
# 1. Read client-side inputs
# --------------------------------------------------------------------------- #
def read_safetensors(path: Path) -> Tuple[Dict[str, str], Dict[str, TensorRecord]]:
    """Parse a .safetensors file directly, keeping each tensor's exact raw bytes."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: file too short to be safetensors")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: header length {header_len} is unreasonably large")
        header = json.loads(f.read(header_len))
        data = f.read()

    metadata = header.pop("__metadata__", {}) or {}
    tensors: Dict[str, TensorRecord] = {}
    for name, info in header.items():
        dtype, shape = info["dtype"], list(info["shape"])
        start, end = info["data_offsets"]
        if dtype not in DTYPE_SIZES:
            raise ValueError(f"{path}: tensor {name!r} has unsupported dtype {dtype}")
        expected = math.prod(shape) * DTYPE_SIZES[dtype]
        if end - start != expected or end > len(data):
            raise ValueError(f"{path}: tensor {name!r} has inconsistent data_offsets")
        tensors[name] = (dtype, shape, data[start:end])
    return metadata, tensors


def tensor_to_record(name: str, t: torch.Tensor) -> TensorRecord:
    if t.dtype not in TORCH_TO_ST_DTYPE:
        raise TypeError(f"Tensor {name!r} has unsupported dtype {t.dtype}")
    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return TORCH_TO_ST_DTYPE[t.dtype], list(t.shape), raw


def read_pt_weights(path: Path) -> Dict[str, TensorRecord]:
    """Load weights.pt safely (weights_only=True: no arbitrary code execution)."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected a dict of tensors (state_dict), got {type(obj).__name__}")
    out: Dict[str, TensorRecord] = {}
    for name, t in obj.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{path}: entry {name!r} is {type(t).__name__}, not a tensor")
        out[str(name)] = tensor_to_record(name, t)
    return out


def read_header_file(path: Path) -> dict:
    header = json.loads(Path(path).read_text(encoding="utf-8"))
    if "model_info" not in header or not isinstance(header["model_info"], dict):
        raise ValueError(f"{path}: missing 'model_info' object")
    policy = header.setdefault("encryption_policy", {})
    policy.setdefault("encrypt", ["*"])
    policy.setdefault("exclude", [])
    access = header.get("access_policy")
    if access is not None:
        if not isinstance(access, dict) or set(access) - {"local", "remote"}:
            raise ValueError(f"{path}: 'access_policy' may only contain 'local' and 'remote' objects")
        for part in ("local", "remote"):
            if not isinstance(access.get(part, {}), dict):
                raise ValueError(f"{path}: access_policy.{part} must be an object")
    return header


def merge_tensors(base: Dict[str, TensorRecord], extra: Dict[str, TensorRecord]) -> Dict[str, TensorRecord]:
    merged = dict(base)
    for name, rec in extra.items():
        if name in merged:
            print(f"  ! '{name}' exists in model.safetensors; using the version from weights.pt")
        merged[name] = rec
    return merged


def select_tensors_to_encrypt(names: List[str], policy: dict) -> List[str]:
    """Fine-grained selection using glob patterns from header.json."""
    inc, exc = policy["encrypt"], policy["exclude"]
    return [
        n for n in names
        if any(fnmatch.fnmatchcase(n, p) for p in inc)
        and not any(fnmatch.fnmatchcase(n, p) for p in exc)
    ]


# --------------------------------------------------------------------------- #
# 7. Write the CryptoTensors file
# --------------------------------------------------------------------------- #
def write_cryptotensors_file(path: Path, header: dict, payloads: List[bytes]) -> None:
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)  # 8-byte alignment, like safetensors
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for p in payloads:
            f.write(p)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Main serialization pipeline
# --------------------------------------------------------------------------- #
def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def serialize(model_path: Path, header_path: Path, weights_path: Optional[Path],
              output_path: Path, keys_dir: Path) -> None:
    print("== CryptoTensors client-side serialization ==")

    # 1. Inputs
    st_meta, tensors = read_safetensors(model_path)
    print(f"[1] {model_path}: {len(tensors)} tensors")
    if weights_path is not None:
        pt_tensors = read_pt_weights(weights_path)
        print(f"    {weights_path}: {len(pt_tensors)} tensors")
        tensors = merge_tensors(tensors, pt_tensors)
    header_file = read_header_file(header_path)
    print(f"    {header_path}: model '{header_file['model_info'].get('name', '?')}'")

    names = sorted(tensors)
    to_encrypt = select_tensors_to_encrypt(names, header_file["encryption_policy"])
    plaintext = [n for n in names if n not in set(to_encrypt)]
    print(f"    {len(to_encrypt)} tensors to encrypt, {len(plaintext)} left in plaintext")

    # Keys held by the client
    master_key = load_or_create_master_key(keys_dir / "master.key")
    sign_key = load_or_create_signing_key(keys_dir / "sign_key.pem", keys_dir / "verify_key.pem")

    # 2. DEK random generation (one per tensor)
    deks = generate_tensor_deks(to_encrypt)
    print(f"[2] Generated {len(deks)} random 256-bit DEKs")

    # 3. Fine-grained encryption
    encrypted = {}
    for n in to_encrypt:
        dtype, shape, raw = tensors[n]
        encrypted[n] = encrypt_tensor(deks[n], n, dtype, shape, raw)
    print(f"[3] Encrypted {len(encrypted)} tensors with {CIPHER_ALGORITHM}")

    # 4. DEK wrapping with the master key; then drop plaintext DEKs
    wrapped = wrap_deks(master_key, deks)
    deks.clear()
    print(f"[4] Wrapped DEKs with master key ({WRAP_ALGORITHM})")

    # 5. Metadata + header generation
    header: dict = {}
    payloads: List[bytes] = []
    offset = 0
    for n in names:
        dtype, shape, raw = tensors[n]
        data = encrypted[n].ciphertext if n in encrypted else raw
        header[n] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        payloads.append(data)
        offset += len(data)

    encryption_meta = {
        "cipher": CIPHER_ALGORITHM,
        "key_wrap": WRAP_ALGORITHM,
        "master_key_id": master_key_id(master_key),
        "aad": "canonical_json({name, dtype, shape})",
        "tensors": {
            n: {
                "wrapped_dek": b64(wrapped[n]),
                "nonce": b64(encrypted[n].nonce),
                "tag": b64(encrypted[n].tag),
            }
            for n in to_encrypt
        },
    }
    # Plaintext tensors (if the policy left any) get a hash so the signature covers them too.
    integrity_meta = {
        "hash": "sha256",
        "plaintext_tensors": {n: hashlib.sha256(tensors[n][2]).hexdigest() for n in plaintext},
    }

    metadata: Dict[str, str] = {}
    for k, v in st_meta.items():
        if k.startswith(META_PREFIX):
            raise ValueError(f"Input metadata key {k!r} uses the reserved prefix {META_PREFIX!r}")
        metadata[k] = str(v)
    metadata.setdefault("format", "pt")
    metadata[META_PREFIX + "version"] = FORMAT_VERSION
    metadata[META_PREFIX + "model_info"] = json.dumps(header_file["model_info"], sort_keys=True)
    metadata[META_PREFIX + "encryption"] = json.dumps(encryption_meta, sort_keys=True)
    metadata[META_PREFIX + "integrity"] = json.dumps(integrity_meta, sort_keys=True)
    if "access_policy" in header_file:
        # Signed together with the rest of the header, so it cannot be stripped or edited.
        metadata[META_PREFIX + "policy"] = json.dumps(header_file["access_policy"], sort_keys=True)
    header["__metadata__"] = metadata
    print("[5] Generated CryptoTensors header + metadata")

    # 6. Sign the header
    sig_key, sig_block = sign_header(sign_key, header)
    metadata[sig_key] = json.dumps(sig_block, sort_keys=True)
    print(f"[6] Signed header (Ed25519, key_id={sig_block['key_id']})")

    # 7. Write output
    write_cryptotensors_file(output_path, header, payloads)
    print(f"[7] Wrote {output_path} ({output_path.stat().st_size:,} bytes)")
    print()
    print("Send to server   : the CryptoTensors file + keys/verify_key.pem")
    print("Register with KBS: keys/master.key + keys/verify_key.pem (secure channel, never in the repo)")
    print("Keep private     : keys/sign_key.pem")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="CryptoTensors client-side serialization")
    p.add_argument("--model", default="model.safetensors", help="Input safetensors model file")
    p.add_argument("--header", default="header.json", help="Header file from the repo")
    p.add_argument("--weights", default="weights.pt", help="Weight tensors file (.pt); 'none' to skip")
    p.add_argument("--output", default="model.cryptotensors", help="Output CryptoTensors file")
    p.add_argument("--keys-dir", default="keys", help="Folder holding master/sign keys (created if missing)")
    a = p.parse_args(argv)

    weights = None if a.weights.lower() == "none" else Path(a.weights)
    for path in [Path(a.model), Path(a.header)] + ([weights] if weights else []):
        if not path.exists():
            print(f"Error: input file not found: {path}", file=sys.stderr)
            return 1

    serialize(Path(a.model), Path(a.header), weights, Path(a.output), Path(a.keys_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
