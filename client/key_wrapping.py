"""
key_wrapping.py  --  "Master key" + "DEK wrapping" steps (client side)

Wraps every per-tensor DEK with the client's master key using AES-256 Key Wrap
(RFC 3394, via the `cryptography` library). Only the *wrapped* DEKs are put in
the CryptoTensors metadata; without the master key they are useless.

The master key is a raw 32-byte file (default: keys/master.key) created with
0600 permissions. It must reach the server through a secure channel (KMS,
secrets manager, sealed envelope, ...) -- never inside the model file or repo.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from pathlib import Path
from typing import Dict

from cryptography.hazmat.primitives.keywrap import aes_key_wrap

MASTER_KEY_SIZE_BYTES = 32  # AES-256 key-encryption key (KEK)
WRAP_ALGORITHM = "AES-256-KW (RFC 3394)"
_KEY_ID_DOMAIN = b"cryptotensors/master-key-id/v1"


def _write_secret_file(path: Path, data: bytes) -> None:
    """Create a new file readable only by the current user (fails if it exists)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def generate_master_key(path: Path) -> bytes:
    """Generate a new random master key and save it to `path` (never overwrites)."""
    key = secrets.token_bytes(MASTER_KEY_SIZE_BYTES)
    _write_secret_file(Path(path), key)
    return key


def load_master_key(path: Path) -> bytes:
    key = Path(path).read_bytes()
    if len(key) != MASTER_KEY_SIZE_BYTES:
        raise ValueError(
            f"Master key at {path} is {len(key)} bytes; expected {MASTER_KEY_SIZE_BYTES}."
        )
    return key


def load_or_create_master_key(path: Path) -> bytes:
    path = Path(path)
    if path.exists():
        return load_master_key(path)
    print(f"[key_wrapping] No master key found -> generating new one at {path}")
    return generate_master_key(path)


def master_key_id(master_key: bytes) -> str:
    """Non-secret identifier so the server can tell which master key to use."""
    return hashlib.sha256(_KEY_ID_DOMAIN + master_key).hexdigest()[:16]


def wrap_dek(master_key: bytes, dek: bytes) -> bytes:
    """Wrap one DEK with the master key (output is len(dek) + 8 bytes)."""
    return aes_key_wrap(master_key, dek)


def wrap_deks(master_key: bytes, deks: Dict[str, bytes]) -> Dict[str, bytes]:
    """Wrap a {tensor_name: DEK} map -> {tensor_name: wrapped DEK}."""
    return {name: wrap_dek(master_key, dek) for name, dek in deks.items()}
