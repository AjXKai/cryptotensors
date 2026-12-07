"""
cryptotensors_reader.py  --  parse the CryptoTensors model file (server side)

Reads [u64 header length][JSON header][tensor bytes] and checks the layout
(dtypes, shapes, offsets) before anything else touches the data. Nothing in the
header is trusted yet; signature_verification.py does that next.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from format_spec import DTYPE_SIZES, MAX_HEADER_BYTES, META_PREFIX


class FormatError(Exception):
    pass


@dataclass
class CryptoTensorsFile:
    header: dict        # full header, including "__metadata__"
    header_bytes: bytes  # header exactly as stored (sent to the KBS)
    data: bytes         # tensor data section

    @property
    def metadata(self) -> Dict[str, str]:
        return self.header.get("__metadata__", {})

    @property
    def tensor_names(self) -> List[str]:
        return sorted(k for k in self.header if k != "__metadata__")

    def tensor_info(self, name: str) -> dict:
        return self.header[name]

    def tensor_bytes(self, name: str) -> bytes:
        start, end = self.header[name]["data_offsets"]
        return self.data[start:end]

    def meta_json(self, key: str):
        if key not in self.metadata:
            raise FormatError(f"metadata entry '{key}' is missing")
        try:
            return json.loads(self.metadata[key])
        except ValueError as e:
            raise FormatError(f"metadata entry '{key}' is not valid JSON") from e

    def passthrough_metadata(self) -> Dict[str, str]:
        """Original (non-CryptoTensors) metadata, e.g. {'format': 'pt'}."""
        return {k: v for k, v in self.metadata.items() if not k.startswith(META_PREFIX)}


def read_cryptotensors(path: Path) -> CryptoTensorsFile:
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise FormatError("file too short")
    (n,) = struct.unpack("<Q", raw[:8])
    if n > MAX_HEADER_BYTES or 8 + n > len(raw):
        raise FormatError("invalid header length")
    header_bytes = raw[8:8 + n]
    try:
        header = json.loads(header_bytes)
    except ValueError as e:
        raise FormatError("header is not valid JSON") from e
    if not isinstance(header, dict):
        raise FormatError("header must be a JSON object")
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise FormatError("__metadata__ must map strings to strings")

    ctf = CryptoTensorsFile(header=header, header_bytes=header_bytes, data=raw[8 + n:])
    _validate_layout(ctf)
    return ctf


def _validate_layout(ctf: CryptoTensorsFile) -> None:
    spans = []
    for name in ctf.tensor_names:
        info = ctf.header[name]
        try:
            dtype, shape, (start, end) = info["dtype"], info["shape"], info["data_offsets"]
        except (KeyError, TypeError, ValueError) as e:
            raise FormatError(f"tensor '{name}' has an invalid entry") from e
        if dtype not in DTYPE_SIZES:
            raise FormatError(f"tensor '{name}' has unsupported dtype {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise FormatError(f"tensor '{name}' has an invalid shape")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end):
            raise FormatError(f"tensor '{name}' has invalid data_offsets")
        if end - start != math.prod(shape) * DTYPE_SIZES[dtype]:
            raise FormatError(f"tensor '{name}' byte length does not match dtype/shape")
        spans.append((start, end, name))

    # Offsets must tile the data section exactly: no gaps, overlaps or trailing bytes.
    pos = 0
    for start, end, name in sorted(spans):
        if start != pos:
            raise FormatError(f"tensor '{name}' does not start where the previous one ends")
        pos = end
    if pos != len(ctf.data):
        raise FormatError("data section size does not match the tensor offsets")
