"""
kbs.py  --  Key Broker Service (KBS): "Verify remote policy" -> release "Master key"

The KBS holds the model owner's master keys. The inference server never sees a
master key on disk; it must ask the KBS, which releases it only when:

  1. the requester authenticates (requester id + API token),
  2. the CryptoTensors header it sends carries a valid Ed25519 signature from
     the verify key registered together with that master key,
  3. the signed REMOTE policy in that header allows this requester right now.

The master key is returned encrypted to a one-time X25519 key that the requester
generates for each request, so it never travels in clear (use HTTPS as well
in production).

In a real deployment this runs on a separate, trusted host (often with TEE
attestation). Here it is a small stdlib HTTP service for testing.

CLI:
  python kbs.py register      --store kbs_store --master-key master.key --verify-key verify_key.pem
  python kbs.py add-requester --store kbs_store --id inference-server-01 --token-out server.token
  python kbs.py serve         --store kbs_store --host 127.0.0.1 --port 8700
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

META_PREFIX = "cryptotensors."
SIGNATURE_KEY = META_PREFIX + "signature"
MASTER_KEY_ID_DOMAIN = b"cryptotensors/master-key-id/v1"
TRANSPORT_INFO = b"cryptotensors/kbs-key-release/v1"
REMOTE_POLICY_KEYS = {"kbs_url", "allowed_requesters", "not_before", "not_after"}
MAX_REQUEST_BYTES = 64 * 1024 * 1024


class KBSDenied(Exception):
    """Key release refused; message is safe to return to the requester."""

    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


# --------------------------------------------------------------------------- #
# Shared helpers (must match client + server exactly)
# --------------------------------------------------------------------------- #
def canonical_header_bytes(header: dict) -> bytes:
    h = copy.deepcopy(header)
    h.get("__metadata__", {}).pop(SIGNATURE_KEY, None)
    return json.dumps(h, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def public_key_id(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def master_key_id(master_key: bytes) -> str:
    return hashlib.sha256(MASTER_KEY_ID_DOMAIN + master_key).hexdigest()[:16]


def derive_transport_key(shared: bytes, requester_pub: bytes, kbs_pub: bytes, mk_id: str) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=requester_pub + kbs_pub,
        info=TRANSPORT_INFO + b"|" + mk_id.encode("ascii"),
    ).derive(shared)


def parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _write_secret(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


# --------------------------------------------------------------------------- #
# Key store
# --------------------------------------------------------------------------- #
class KeyStore:
    """
    kbs_store/
      registry.json
      requesters.json         
      master_keys/<id>.key    
      verify_keys/<id>.pem    
      audit.log               
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()

    def _load(self, name: str) -> dict:
        p = self.root / name
        return json.loads(p.read_text()) if p.exists() else {}

    def _save(self, name: str, obj: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(json.dumps(obj, indent=2, sort_keys=True))

    # ---- provisioning ----
    def register_model_keys(self, master_key: bytes, verify_key_pem: bytes) -> Tuple[str, str]:
        if len(master_key) != 32:
            raise ValueError("master key must be 32 bytes")
        vk = serialization.load_pem_public_key(verify_key_pem)
        if not isinstance(vk, Ed25519PublicKey):
            raise TypeError("verify key must be an Ed25519 public key")
        mk_id, vk_id = master_key_id(master_key), public_key_id(vk)
        _write_secret(self.root / "master_keys" / f"{mk_id}.key", master_key)
        (self.root / "verify_keys").mkdir(parents=True, exist_ok=True)
        (self.root / "verify_keys" / f"{vk_id}.pem").write_bytes(verify_key_pem)
        reg = self._load("registry.json")
        reg[mk_id] = {"verify_key_id": vk_id, "registered_at": datetime.now(timezone.utc).isoformat()}
        self._save("registry.json", reg)
        return mk_id, vk_id

    def add_requester(self, requester_id: str) -> str:
        token = secrets.token_urlsafe(32)
        reqs = self._load("requesters.json")
        reqs[requester_id] = hashlib.sha256(token.encode()).hexdigest()
        self._save("requesters.json", reqs)
        return token

    # ---- lookups ----
    def authenticate(self, requester_id: str, token: str) -> bool:
        expected = self._load("requesters.json").get(requester_id)
        given = hashlib.sha256(token.encode()).hexdigest()
        # Compare even when the requester is unknown, so timing reveals nothing.
        return hmac.compare_digest(expected or "0" * 64, given) and expected is not None

    def binding(self, mk_id: str) -> Optional[dict]:
        return self._load("registry.json").get(mk_id)

    def verify_key(self, vk_id: str) -> Ed25519PublicKey:
        return serialization.load_pem_public_key((self.root / "verify_keys" / f"{vk_id}.pem").read_bytes())

    def master_key(self, mk_id: str) -> bytes:
        return (self.root / "master_keys" / f"{mk_id}.key").read_bytes()

    def audit(self, record: dict) -> None:
        record["time"] = datetime.now(timezone.utc).isoformat()
        with self._lock, open(self.root / "audit.log", "a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- #
# Remote policy + key release
# --------------------------------------------------------------------------- #
def verify_remote_policy(remote: dict, requester_id: str, now: datetime) -> None:
    unknown = set(remote) - REMOTE_POLICY_KEYS
    if unknown:  # fail closed on rules this KBS does not understand
        raise KBSDenied(403, f"remote policy has unsupported rules: {sorted(unknown)}")
    allowed = remote.get("allowed_requesters")
    if allowed is not None and requester_id not in allowed:
        raise KBSDenied(403, f"requester '{requester_id}' is not allowed by the remote policy")
    if "not_before" in remote and now < parse_time(remote["not_before"]):
        raise KBSDenied(403, "remote policy is not yet valid (not_before)")
    if "not_after" in remote and now > parse_time(remote["not_after"]):
        raise KBSDenied(403, "remote policy has expired (not_after)")


def handle_key_release(store: KeyStore, req: dict, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    requester_id = str(req.get("requester_id", ""))
    audit = {"requester_id": requester_id, "decision": "deny"}
    try:
        if not store.authenticate(requester_id, str(req.get("token", ""))):
            raise KBSDenied(401, "requester authentication failed")

        try:
            header = json.loads(base64.b64decode(req["header_b64"]))
            meta = header["__metadata__"]
            sig = json.loads(meta[SIGNATURE_KEY])
            enc = json.loads(meta[META_PREFIX + "encryption"])
            mk_id = enc["master_key_id"]
            requester_pub = base64.b64decode(req["ephemeral_public_key"])
        except (KeyError, ValueError, TypeError):
            raise KBSDenied(400, "malformed key-release request")
        audit["master_key_id"] = mk_id
        audit["model_info"] = meta.get(META_PREFIX + "model_info")

        binding = store.binding(mk_id)
        if binding is None:
            raise KBSDenied(404, "unknown master_key_id")
        if sig.get("alg") != "Ed25519" or sig.get("key_id") != binding["verify_key_id"]:
            raise KBSDenied(403, "header was not signed by the key registered for this model")
        try:
            store.verify_key(binding["verify_key_id"]).verify(
                base64.b64decode(sig["value"]), canonical_header_bytes(header)
            )
        except (InvalidSignature, KeyError, ValueError):
            raise KBSDenied(403, "header signature is invalid")

        policy_raw = meta.get(META_PREFIX + "policy")
        if policy_raw is None:
            raise KBSDenied(403, "model file carries no access policy; refusing key release")
        verify_remote_policy(json.loads(policy_raw).get("remote", {}), requester_id, now)

        # Encrypt the master key to the requester's one-time X25519 key.
        kbs_priv = X25519PrivateKey.generate()
        kbs_pub = kbs_priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        try:
            shared = kbs_priv.exchange(X25519PublicKey.from_public_bytes(requester_pub))
        except ValueError:
            raise KBSDenied(400, "invalid ephemeral public key")
        tkey = derive_transport_key(shared, requester_pub, kbs_pub, mk_id)
        nonce = secrets.token_bytes(12)
        sealed = AESGCM(tkey).encrypt(nonce, store.master_key(mk_id), mk_id.encode("ascii"))

        audit["decision"] = "release"
        return {
            "status": 200,
            "master_key_id": mk_id,
            "kbs_public_key": base64.b64encode(kbs_pub).decode(),
            "nonce": base64.b64encode(nonce).decode(),
            "encrypted_master_key": base64.b64encode(sealed).decode(),
        }
    except KBSDenied as e:
        audit["reason"] = e.reason
        return {"status": e.status, "error": e.reason}
    finally:
        store.audit(audit)


# --------------------------------------------------------------------------- #
# HTTP transport
# --------------------------------------------------------------------------- #
def make_handler(store: KeyStore):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/key-release":
                return self._reply(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                return self._reply(413, {"error": "request too large or empty"})
            try:
                req = json.loads(self.rfile.read(length))
            except ValueError:
                return self._reply(400, {"error": "invalid JSON"})
            result = handle_key_release(store, req)
            status = result.pop("status")
            self._reply(status, result)

        def log_message(self, fmt, *args):  # keep request bodies out of logs
            sys.stderr.write("[kbs] %s %s\n" % (self.address_string(), fmt % args))

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CryptoTensors Key Broker Service")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="register a model owner's master key + verify key")
    r.add_argument("--store", default="kbs_store")
    r.add_argument("--master-key", required=True)
    r.add_argument("--verify-key", required=True)
    a = sub.add_parser("add-requester", help="create an API token for an inference server")
    a.add_argument("--store", default="kbs_store")
    a.add_argument("--id", required=True)
    a.add_argument("--token-out", required=True, help="file to write the token to (0600)")
    s = sub.add_parser("serve", help="run the key-release HTTP service")
    s.add_argument("--store", default="kbs_store")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8700)
    args = p.parse_args(argv)

    store = KeyStore(Path(args.store))
    if args.cmd == "register":
        mk_id, vk_id = store.register_model_keys(Path(args.master_key).read_bytes(), Path(args.verify_key).read_bytes())
        print(f"Registered master_key_id={mk_id} bound to verify_key_id={vk_id}")
    elif args.cmd == "add-requester":
        token = store.add_requester(args.id)
        _write_secret(Path(args.token_out), token.encode())
        print(f"Requester '{args.id}' added; token written to {args.token_out}")
    else:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
        print(f"KBS listening on http://{args.host}:{args.port}  (store: {args.store})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
