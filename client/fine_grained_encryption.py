"""
fine_grained_encryption.py  --  "Fine-grained encryption" step (client side)

Encrypts each tensor's raw bytes independently with AES-256-GCM using that
tensor's own DEK and a fresh 96-bit nonce.

* The ciphertext is exactly as long as the plaintext (GCM is a stream mode),
  so the output file keeps the original dtype/shape/data_offsets layout.
* The 16-byte GCM tag is stored separately in the header metadata.
* The tensor's name, dtype and shape are bound in as Associated Data (AAD),
  so ciphertexts cannot be swapped between tensors or re-labelled.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from typing import List

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CIPHER_ALGORITHM = "AES-256-GCM"
NONCE_SIZE_BYTES = 12
TAG_SIZE_BYTES = 16


def build_aad(name: str, dtype: str, shape: List[int]) -> bytes:
    """Canonical AAD; the server must rebuild exactly the same bytes."""
    return json.dumps(
        {"name": name, "dtype": dtype, "shape": list(shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass
class EncryptedTensor:
    ciphertext: bytes  # same length as the plaintext
    nonce: bytes       # 12 bytes
    tag: bytes         # 16 bytes


def encrypt_tensor(dek: bytes, name: str, dtype: str, shape: List[int], data: bytes) -> EncryptedTensor:
    nonce = secrets.token_bytes(NONCE_SIZE_BYTES)
    sealed = AESGCM(dek).encrypt(nonce, data, build_aad(name, dtype, shape))
    return EncryptedTensor(
        ciphertext=sealed[:-TAG_SIZE_BYTES],
        nonce=nonce,
        tag=sealed[-TAG_SIZE_BYTES:],
    )
