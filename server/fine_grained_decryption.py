"""
fine_grained_decryption.py  --  "Fine-grained decryption" step (server side)

Decrypts each tensor independently with its own DEK (AES-256-GCM). The GCM
tag and the AAD (name, dtype, shape) are checked, so any change to the
ciphertext or a swapped/relabelled tensor makes decryption fail.
"""

from __future__ import annotations

import base64
from typing import List

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from format_spec import build_aad


class DecryptionError(Exception):
    pass


def decrypt_tensor(dek: bytes, name: str, dtype: str, shape: List[int],
                   ciphertext: bytes, entry: dict) -> bytes:
    try:
        nonce = base64.b64decode(entry["nonce"], validate=True)
        tag = base64.b64decode(entry["tag"], validate=True)
    except (KeyError, ValueError) as e:
        raise DecryptionError(f"tensor '{name}' has malformed nonce/tag") from e
    if len(nonce) != 12 or len(tag) != 16:
        raise DecryptionError(f"tensor '{name}' has a nonce/tag of the wrong size")
    try:
        plaintext = AESGCM(dek).decrypt(nonce, ciphertext + tag, build_aad(name, dtype, shape))
    except InvalidTag as e:
        raise DecryptionError(f"tensor '{name}' failed authentication (tampered or wrong key)") from e
    if len(plaintext) != len(ciphertext):
        raise DecryptionError(f"tensor '{name}' decrypted to an unexpected length")
    return plaintext
