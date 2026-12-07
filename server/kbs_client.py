"""
kbs_client.py  --  ask the KBS for the master key ("Verify remote policy" -> "Master key")

Sends the signed header, the requester identity and a one-time X25519 public
key to the KBS. The KBS verifies the signature and the REMOTE policy, then
returns the master key encrypted to that one-time key.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

TRANSPORT_INFO = b"cryptotensors/kbs-key-release/v1"


class KBSError(Exception):
    pass


def _derive_transport_key(shared: bytes, requester_pub: bytes, kbs_pub: bytes, mk_id: str) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=requester_pub + kbs_pub,
        info=TRANSPORT_INFO + b"|" + mk_id.encode("ascii"),
    ).derive(shared)


def request_master_key(kbs_url: str, requester_id: str, token: str, header_bytes: bytes,
                       environment: dict, expected_master_key_id: str, timeout: float = 30.0) -> bytes:
    eph = X25519PrivateKey.generate()
    eph_pub = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    body = json.dumps({
        "requester_id": requester_id,
        "token": token,
        "header_b64": base64.b64encode(header_bytes).decode(),
        "ephemeral_public_key": base64.b64encode(eph_pub).decode(),
        "environment": environment,
    }).encode()

    req = urllib.request.Request(
        kbs_url.rstrip("/") + "/v1/key-release",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            reply = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            reason = json.loads(e.read()).get("error", str(e))
        except ValueError:
            reason = str(e)
        raise KBSError(f"KBS refused key release ({e.code}): {reason}") from None
    except urllib.error.URLError as e:
        raise KBSError(f"cannot reach KBS at {kbs_url}: {e.reason}") from None

    mk_id = reply.get("master_key_id")
    if mk_id != expected_master_key_id:
        raise KBSError("KBS returned a key for a different master_key_id")
    try:
        kbs_pub = base64.b64decode(reply["kbs_public_key"])
        shared = eph.exchange(X25519PublicKey.from_public_bytes(kbs_pub))
        tkey = _derive_transport_key(shared, eph_pub, kbs_pub, mk_id)
        return AESGCM(tkey).decrypt(
            base64.b64decode(reply["nonce"]),
            base64.b64decode(reply["encrypted_master_key"]),
            mk_id.encode("ascii"),
        )
    except Exception as e:  # noqa: BLE001
        raise KBSError("could not decrypt the master key returned by the KBS") from e
