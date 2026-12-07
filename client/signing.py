"""
signing.py  --  "Sign key" + "Sign" steps (client side)

Signs the generated CryptoTensors header with an Ed25519 key.

What is signed: the canonical JSON of the full header (tensor entries +
all metadata, including wrapped DEKs, nonces and GCM tags) with only the
signature entry removed. Because each tensor's GCM tag is inside the signed
header, the signature also transitively covers every encrypted weight.

Keys (default location keys/):
  sign_key.pem    Ed25519 private key  -> stays on the client (0600)
  verify_key.pem  Ed25519 public key   -> give this to the server
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Tuple

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

SIGNATURE_ALGORITHM = "Ed25519"
SIGNATURE_METADATA_KEY = "cryptotensors.signature"


def load_or_create_signing_key(private_path: Path, public_path: Path) -> Ed25519PrivateKey:
    private_path, public_path = Path(private_path), Path(public_path)
    if private_path.exists():
        key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise TypeError(f"{private_path} is not an Ed25519 private key")
    else:
        print(f"[signing] No sign key found -> generating Ed25519 key pair in {private_path.parent}")
        key = Ed25519PrivateKey.generate()
        private_path.parent.mkdir(parents=True, exist_ok=True)
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        fd = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem)

    # (Re)write the public key so the server always has the matching one.
    public_path.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return key


def public_key_id(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def canonical_header_bytes(header: dict) -> bytes:
    """Header without the signature entry, as canonical JSON (server must match)."""
    h = copy.deepcopy(header)
    h.get("__metadata__", {}).pop(SIGNATURE_METADATA_KEY, None)
    return json.dumps(h, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_header(private_key: Ed25519PrivateKey, header: dict) -> Tuple[str, dict]:
    """Return (metadata key, signature block) for the given header."""
    signature = private_key.sign(canonical_header_bytes(header))
    block = {
        "alg": SIGNATURE_ALGORITHM,
        "key_id": public_key_id(private_key.public_key()),
        "signed_content": "canonical_json(header minus cryptotensors.signature)",
        "value": base64.b64encode(signature).decode("ascii"),
    }
    return SIGNATURE_METADATA_KEY, block
