"""
dek_generation.py  --  "DEK random generation" step (client side)

Generates the Data Encryption Keys (DEKs) used for fine-grained encryption.
Every tensor gets its OWN fresh, random 256-bit DEK, so compromising one
tensor key never exposes any other tensor.

The DEKs only ever exist in memory on the client. They are never written to
disk in plaintext; key_wrapping.py wraps them with the master key before they
are stored in the CryptoTensors header metadata.
"""

from __future__ import annotations

import secrets
from typing import Dict, Iterable

DEK_SIZE_BYTES = 32  # AES-256



def generate_dek() -> bytes:
    """Return one random 256-bit DEK from the OS CSPRNG."""
    return secrets.token_bytes(DEK_SIZE_BYTES)


def generate_tensor_deks(tensor_names: Iterable[str]) -> Dict[str, bytes]:
    """Return {tensor_name: fresh DEK} -- one independent key per tensor."""
    deks: Dict[str, bytes] = {}
    for name in tensor_names:
        if name in deks:
            raise ValueError(f"Duplicate tensor name: {name!r}")
        deks[name] = generate_dek()
    return deks


if __name__ == "__main__":
    # Quick demo: show that keys are random and the right size.
    demo = generate_tensor_deks(["tensor_1", "tensor_2"])
    for n, k in demo.items():
        print(f"{n}: {len(k) * 8}-bit DEK generated (value not shown)")
