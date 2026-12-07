"""
deserialize_server.py  --  CryptoTensors DESERIALIZATION (server side)

Turns the encrypted, signed CryptoTensors model file received from the client
back into a normal safetensors model, following the diagram:

  1. Read the CryptoTensors file (headers + encrypted tensors)  -> cryptotensors_reader.py
  2. Verify signature with the owner's verify key                -> signature_verification.py
  3. Verify local policy against the user local environment       -> policy_verification.py
  4. KBS: verify remote policy, release the master key            -> kbs_client.py (+ ../kbs/kbs.py)
  5. DEK unwrapping with the master key                           -> dek_unwrapping.py
  6. Fine-grained decryption of every tensor                      -> fine_grained_decryption.py
  7. Write the Safetensors model file (or load in memory)         -> here

Any failed check stops the process before a single weight is decrypted.

Usage:
  export CRYPTOTENSORS_ENV=production          # demo local-policy rule
  python deserialize_server.py --input model.cryptotensors --verify-key verify_key.pem \
      --requester-id inference-server-01 --token-file server.token --output model.safetensors

Library use (keeps plaintext weights in memory only):
  from deserialize_server import load_cryptotensors
  state_dict = load_cryptotensors("model.cryptotensors", "verify_key.pem",
                                  "inference-server-01", token)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cryptotensors_reader import CryptoTensorsFile, FormatError, read_cryptotensors
from dek_unwrapping import UnwrapError, unwrap_deks
from fine_grained_decryption import DecryptionError, decrypt_tensor
from format_spec import (
    CIPHER_ALGORITHM, ENCRYPTION_KEY, INTEGRITY_KEY, MODEL_INFO_KEY,
    POLICY_KEY, SUPPORTED_VERSIONS, VERSION_KEY,
)
from kbs_client import KBSError, request_master_key
from policy_verification import PolicyError, collect_local_environment, verify_local_policy
from signature_verification import SignatureError, load_verify_key, verify_header_signature

TensorRecord = Tuple[str, List[int], bytes]  # (dtype, shape, raw bytes)


def _log(quiet: bool, msg: str) -> None:
    if not quiet:
        print(msg)


def _check_coverage(ctf: CryptoTensorsFile, enc: dict, integ: dict) -> None:
    """Every tensor must be either encrypted or hash-protected -- exactly once."""
    encrypted = set(enc.get("tensors", {}))
    plain = set(integ.get("plaintext_tensors", {}))
    names = set(ctf.tensor_names)
    if encrypted & plain:
        raise FormatError(f"tensors listed as both encrypted and plaintext: {sorted(encrypted & plain)}")
    if encrypted | plain != names:
        missing, extra = names - (encrypted | plain), (encrypted | plain) - names
        raise FormatError(f"metadata/tensor mismatch (unprotected: {sorted(missing)}, unknown: {sorted(extra)})")


def deserialize(input_path: Path, verify_key_path: Path, requester_id: str, token: str,
                kbs_url: Optional[str] = None, quiet: bool = False) -> Tuple[Dict[str, str], Dict[str, TensorRecord]]:
    """Run the full pipeline; return (original metadata, {name: (dtype, shape, plaintext bytes)})."""
    _log(quiet, "== CryptoTensors server-side deserialization ==")

    # 1. Read file
    ctf = read_cryptotensors(input_path)
    _log(quiet, f"[1] Read {input_path}: {len(ctf.tensor_names)} tensors, layout OK")

    # 2. Verify signature (before trusting anything in the header)
    verify_key = load_verify_key(verify_key_path)
    sig = verify_header_signature(ctf.header, verify_key)
    _log(quiet, f"[2] Signature valid ({sig['alg']}, key_id={sig['key_id']})")

    version = ctf.metadata.get(VERSION_KEY)
    if version not in SUPPORTED_VERSIONS:
        raise FormatError(f"unsupported CryptoTensors version {version!r}")
    enc = ctf.meta_json(ENCRYPTION_KEY)
    integ = ctf.meta_json(INTEGRITY_KEY)
    if enc.get("cipher") != CIPHER_ALGORITHM:
        raise FormatError(f"unsupported cipher {enc.get('cipher')!r}")
    _check_coverage(ctf, enc, integ)
    model_info = ctf.meta_json(MODEL_INFO_KEY) if MODEL_INFO_KEY in ctf.metadata else {}
    _log(quiet, f"    Model: {model_info.get('name', '?')} v{model_info.get('version', '?')} "
                f"(owner: {model_info.get('owner', '?')})")

    # 3. Verify local policy
    policy = ctf.meta_json(POLICY_KEY) if POLICY_KEY in ctf.metadata else {}
    local = policy.get("local", {})
    env = collect_local_environment(list(local.get("required_env", {})))
    passed = verify_local_policy(local, env)
    _log(quiet, f"[3] Local policy OK ({', '.join(passed) if passed else 'no local rules'})")

    # 4. KBS: remote policy + master key release
    url = kbs_url or policy.get("remote", {}).get("kbs_url")
    if not url:
        raise KBSError("no KBS URL given (--kbs-url) and none in the model's remote policy")
    master_key = request_master_key(url, requester_id, token, ctf.header_bytes, env, enc["master_key_id"])
    _log(quiet, f"[4] KBS at {url} verified remote policy and released master key {enc['master_key_id']}")

    # 5. DEK unwrapping
    deks = unwrap_deks(master_key, enc)
    del master_key
    _log(quiet, f"[5] Unwrapped {len(deks)} DEKs")

    # 6. Fine-grained decryption (+ hash check of any plaintext tensors)
    tensors: Dict[str, TensorRecord] = {}
    for name in ctf.tensor_names:
        info = ctf.tensor_info(name)
        dtype, shape, blob = info["dtype"], info["shape"], ctf.tensor_bytes(name)
        if name in deks:
            blob = decrypt_tensor(deks[name], name, dtype, shape, blob, enc["tensors"][name])
        elif hashlib.sha256(blob).hexdigest() != integ["plaintext_tensors"][name]:
            raise DecryptionError(f"plaintext tensor '{name}' failed its integrity hash")
        tensors[name] = (dtype, shape, blob)
    deks.clear()
    _log(quiet, f"[6] Decrypted {len(enc['tensors'])} tensors, "
                f"verified {len(integ.get('plaintext_tensors', {}))} plaintext tensors")

    return ctf.passthrough_metadata(), tensors


def to_safetensors_bytes(metadata: Dict[str, str], tensors: Dict[str, TensorRecord]) -> bytes:
    header: dict = {"__metadata__": metadata} if metadata else {}
    offset, parts = 0, []
    for name in sorted(tensors):
        dtype, shape, blob = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        parts.append(blob)
        offset += len(blob)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb + b"".join(parts)


def write_safetensors(path: Path, metadata: Dict[str, str], tensors: Dict[str, TensorRecord]) -> None:
    data = to_safetensors_bytes(metadata, tensors)
    tmp = Path(str(path) + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # decrypted weights: owner-only
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load_cryptotensors(input_path, verify_key_path, requester_id: str, token: str,
                       kbs_url: Optional[str] = None, quiet: bool = True):
    """Decrypt straight into a {name: torch.Tensor} dict without writing plaintext to disk."""
    from safetensors.torch import load as st_load
    metadata, tensors = deserialize(Path(input_path), Path(verify_key_path), requester_id, token, kbs_url, quiet)
    return st_load(to_safetensors_bytes(metadata, tensors))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CryptoTensors server-side deserialization")
    p.add_argument("--input", default="model.cryptotensors", help="CryptoTensors file from the client")
    p.add_argument("--verify-key", default="verify_key.pem", help="Model owner's Ed25519 public key")
    p.add_argument("--output", default="model.safetensors", help="Decrypted safetensors file to write")
    p.add_argument("--kbs-url", default=None, help="Override the KBS URL from the model's remote policy")
    p.add_argument("--requester-id", required=True, help="This server's identity at the KBS")
    p.add_argument("--token-file", default=None,
                   help="File holding the KBS API token (or set CRYPTOTENSORS_KBS_TOKEN)")
    a = p.parse_args(argv)

    token = Path(a.token_file).read_text().strip() if a.token_file else os.environ.get("CRYPTOTENSORS_KBS_TOKEN")
    if not token:
        print("Error: provide --token-file or set CRYPTOTENSORS_KBS_TOKEN", file=sys.stderr)
        return 2

    try:
        metadata, tensors = deserialize(Path(a.input), Path(a.verify_key), a.requester_id, token, a.kbs_url)
    except (FormatError, SignatureError, PolicyError, KBSError, UnwrapError, DecryptionError) as e:
        print(f"\nDESERIALIZATION REFUSED: [{type(e).__name__}] {e}", file=sys.stderr)
        return 1

    write_safetensors(Path(a.output), metadata, tensors)
    print(f"[7] Wrote {a.output} ({Path(a.output).stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
