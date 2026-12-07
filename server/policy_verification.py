"""
policy_verification.py  --  "Verify local policy" against the "User local environment"

Evaluates the signed access_policy.local from the header against facts
collected from the machine doing the deserialization. Unknown rules fail
closed, so a policy this server does not understand is never silently ignored.

Supported local rules:
  not_before / not_after   ISO-8601 time window
  allowed_platforms        e.g. ["Linux"]          (platform.system())
  allowed_hostnames        e.g. ["gpu-node-1"]     (socket.gethostname())
  min_python_version       e.g. "3.9"
  required_env             {"VAR": "value"} environment variables that must match
  allowed_machine_ids      sha256 of /etc/machine-id (Linux) -- binds to hosts
"""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

LOCAL_POLICY_KEYS = {
    "not_before", "not_after", "allowed_platforms", "allowed_hostnames",
    "min_python_version", "required_env", "allowed_machine_ids",
}


class PolicyError(Exception):
    pass


def parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _machine_id_hash() -> Optional[str]:
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            mid = Path(p).read_text().strip()
            if mid:
                return hashlib.sha256(mid.encode()).hexdigest()
        except OSError:
            continue
    return None


def collect_local_environment(env_keys: List[str] = ()) -> dict:
    """Facts about this machine. Only env vars named by the policy are read."""
    return {
        "time": datetime.now(timezone.utc).isoformat(),
        "platform": platform.system(),
        "hostname": socket.gethostname(),
        "python_version": "%d.%d.%d" % sys.version_info[:3],
        "machine_id_sha256": _machine_id_hash(),
        "env": {k: os.environ.get(k) for k in env_keys},
    }


def _version_tuple(v: str):
    return tuple(int(x) for x in v.split("."))


def verify_local_policy(local: Dict, env: dict) -> List[str]:
    """Raise PolicyError on the first failing rule; return a list of passed checks."""
    unknown = set(local) - LOCAL_POLICY_KEYS
    if unknown:
        raise PolicyError(f"local policy has unsupported rules: {sorted(unknown)}")
    now = parse_time(env["time"])
    passed = []

    if "not_before" in local:
        if now < parse_time(local["not_before"]):
            raise PolicyError(f"model may not be used before {local['not_before']}")
        passed.append("not_before")
    if "not_after" in local:
        if now > parse_time(local["not_after"]):
            raise PolicyError(f"model licence expired at {local['not_after']}")
        passed.append("not_after")
    if "allowed_platforms" in local:
        if env["platform"] not in local["allowed_platforms"]:
            raise PolicyError(f"platform '{env['platform']}' is not allowed")
        passed.append("allowed_platforms")
    if "allowed_hostnames" in local:
        if env["hostname"] not in local["allowed_hostnames"]:
            raise PolicyError(f"host '{env['hostname']}' is not allowed")
        passed.append("allowed_hostnames")
    if "min_python_version" in local:
        if _version_tuple(env["python_version"]) < _version_tuple(local["min_python_version"]):
            raise PolicyError(f"Python >= {local['min_python_version']} required")
        passed.append("min_python_version")
    if "required_env" in local:
        for k, v in local["required_env"].items():
            if env["env"].get(k) != v:
                raise PolicyError(f"environment variable {k} must be set to '{v}'")
        passed.append("required_env")
    if "allowed_machine_ids" in local:
        if env["machine_id_sha256"] not in local["allowed_machine_ids"]:
            raise PolicyError("this machine is not in allowed_machine_ids")
        passed.append("allowed_machine_ids")
    return passed
