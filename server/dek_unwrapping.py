"""
dek_unwrapping.py  --  "DEK unwrapping" step (server side)

Unwraps each tensor's DEK with the master key released by the KBS
(AES-256 Key Wrap, RFC 3394 -- the inverse of client/key_wrapping.py).
The unwrap has a built-in integrity check, so a wrong master key or a
corrupted wrapped DEK raises instead of producing a bad key.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Dict

from cryptography.hazmat.primitives.keywrap import InvalidUnwrap, aes_key_unwrap

MASTER_KEY_ID_DOMAIN = b"cryptotensors/master-key-id/v1"
WRAP_ALGORITHM = "AES-256-KW (RFC 3394)"


class UnwrapError(Exception):
    pass


def master_key_id(master_key: bytes) -> str:
    return hashlib.sha256(MASTER_KEY_ID_DOMAIN + master_key).hexdigest()[:16]


def unwrap_deks(master_key: bytes, encryption_meta: dict) -> Dict[str, bytes]:
    if encryption_meta.get("key_wrap") != WRAP_ALGORITHM:
        raise UnwrapError(f"unsupported key wrap {encryption_meta.get('key_wrap')!r}")
    if master_key_id(master_key) != encryption_meta.get("master_key_id"):
        raise UnwrapError("master key does not match the file's master_key_id")
    deks: Dict[str, bytes] = {}
    for name, entry in encryption_meta["tensors"].items():
        try:
            dek = aes_key_unwrap(master_key, base64.b64decode(entry["wrapped_dek"], validate=True))
        except (InvalidUnwrap, KeyError, ValueError) as e:
            raise UnwrapError(f"could not unwrap the DEK for tensor '{name}'") from e
        if len(dek) != 32:
            raise UnwrapError(f"DEK for tensor '{name}' has the wrong length")
        deks[name] = dek
    return deks
