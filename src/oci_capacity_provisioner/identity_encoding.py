"""Exact text identity encoding; malformed Unicode is rejected, never repaired."""
from __future__ import annotations

import hashlib

from oci_capacity_provisioner.errors import ConfigError


def sha256_utf8(value: str) -> str:
    """Hash exact UTF-8 identity bytes or fail without disclosing their content."""
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise ConfigError("Identity text cannot be represented as valid UTF-8.") from exc
    return hashlib.sha256(encoded).hexdigest()
