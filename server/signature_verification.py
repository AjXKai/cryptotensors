"""
signature_verification.py  --  "Verify signature" step (server side)

Checks the Ed25519 signature over the canonical header with the model owner's
verify key (verify_key.pem from the client). Everything else in the header --
policy, wrapped DEKs, nonces, GCM tags -- is only trusted after this passes.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from format_spec import SIGNATURE_ALGORITHM, SIGNATURE_KEY, canonical_header_bytes


class SignatureError(Exception):
    pass


def load_verify_key(path: Path) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(Path(path).read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError(f"{path} is not an Ed25519 public key")
    return key


def public_key_id(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def verify_header_signature(header: dict, verify_key: Ed25519PublicKey) -> dict:
    """Raise SignatureError unless the header is signed by `verify_key`."""
    meta = header.get("__metadata__", {})
    if SIGNATURE_KEY not in meta:
        raise SignatureError("file is not signed")
    try:
        block = json.loads(meta[SIGNATURE_KEY])
        signature = base64.b64decode(block["value"], validate=True)
    except (ValueError, KeyError, TypeError) as e:
        raise SignatureError("signature block is malformed") from e
    if block.get("alg") != SIGNATURE_ALGORITHM:
        raise SignatureError(f"unsupported signature algorithm {block.get('alg')!r}")
    if block.get("key_id") != public_key_id(verify_key):
        raise SignatureError("file was signed by a different key than the trusted verify key")
    try:
        verify_key.verify(signature, canonical_header_bytes(header))
    except InvalidSignature as e:
        raise SignatureError("signature does not match the header (file was modified)") from e
    return block
