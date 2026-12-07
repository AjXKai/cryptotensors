"""
format_spec.py  --  CryptoTensors format constants shared by the server modules.

These MUST stay byte-for-byte compatible with the client
(client/signing.py and client/fine_grained_encryption.py).
"""

from __future__ import annotations

import copy
import json
from typing import List

META_PREFIX = "cryptotensors."
SIGNATURE_KEY = META_PREFIX + "signature"
ENCRYPTION_KEY = META_PREFIX + "encryption"
INTEGRITY_KEY = META_PREFIX + "integrity"
POLICY_KEY = META_PREFIX + "policy"
MODEL_INFO_KEY = META_PREFIX + "model_info"
VERSION_KEY = META_PREFIX + "version"

SUPPORTED_VERSIONS = {"1.0"}
CIPHER_ALGORITHM = "AES-256-GCM"
SIGNATURE_ALGORITHM = "Ed25519"
MAX_HEADER_BYTES = 100 * 1024 * 1024

DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


def canonical_header_bytes(header: dict) -> bytes:
    """Header minus the signature entry, as canonical JSON (what the client signed)."""
    h = copy.deepcopy(header)
    h.get("__metadata__", {}).pop(SIGNATURE_KEY, None)
    return json.dumps(h, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def build_aad(name: str, dtype: str, shape: List[int]) -> bytes:
    """AES-GCM associated data: binds each ciphertext to its name, dtype and shape."""
    return json.dumps(
        {"name": name, "dtype": dtype, "shape": list(shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
