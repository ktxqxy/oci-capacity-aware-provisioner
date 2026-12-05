"""Project-wide constants.

Everything in this module is deliberately declarative. Behavioural knobs that a
user is *not* allowed to relax (the shape allowlist, the free-tier ceilings, the
minimum retry interval) live here or in :mod:`oci_capacity_provisioner.policies`
so that there is exactly one place to audit them.
"""

from __future__ import annotations

import os
from enum import IntEnum
from pathlib import Path
from typing import Final

APP_NAME: Final = "oci-capacity-aware-provisioner"
CLI_NAME: Final = "oci-capacity-provisioner"

# ---------------------------------------------------------------------------
# Shape allowlist
# ---------------------------------------------------------------------------
# There is exactly one supported shape. This tool never falls back to another
# shape, another architecture, or a paid shape. See ADR 0003.
A1_FLEX_SHAPE: Final = "VM.Standard.A1.Flex"
ALLOWED_SHAPES: Final[frozenset[str]] = frozenset({A1_FLEX_SHAPE})

# ---------------------------------------------------------------------------
# Retry pacing
# ---------------------------------------------------------------------------
# A deliberately slow floor. Sub-minute polling of launch_instance is abusive to
# a shared control plane and gets tenancies throttled; it does not make capacity
# appear sooner. See ADR 0002.
MIN_RETRY_INTERVAL_SECONDS: Final = 300
DEFAULT_RETRY_INTERVAL_SECONDS: Final = 600
DEFAULT_JITTER_SECONDS: Final = 30
DEFAULT_MAX_RUNTIME_HOURS: Final = 48
MAX_MAX_RUNTIME_HOURS: Final = 168  # one week; a hard ceiling on unattended runs

# Short-lived backoff applied to throttling/5xx *within* a single attempt,
# separate from the long capacity interval above.
TRANSIENT_BACKOFF_BASE_SECONDS: Final = 2.0
TRANSIENT_BACKOFF_MAX_SECONDS: Final = 60.0
TRANSIENT_MAX_ATTEMPTS: Final = 4

# How many times one availability domain may mint a fresh idempotency token
# after OCI rejects the previous one. Bounded so a service that keeps rejecting
# tokens cannot spin a domain forever.
MAX_TOKEN_ROTATIONS_PER_DOMAIN: Final = 1

# ---------------------------------------------------------------------------
# Instance defaults
# ---------------------------------------------------------------------------
DEFAULT_DISPLAY_NAME: Final = "oci-a1-instance"
DEFAULT_OCPUS: Final = 2
DEFAULT_MEMORY_GB: Final = 12
DEFAULT_BOOT_VOLUME_GB: Final = 50
DEFAULT_OPERATING_SYSTEM: Final = "Canonical Ubuntu"
DEFAULT_OPERATING_SYSTEM_VERSION: Final = "24.04"
DEFAULT_ARCHITECTURE: Final = "aarch64"
DEFAULT_SSH_USERNAME: Final = "ubuntu"

# Metadata key the Compute service reads for cloud-init SSH key injection.
SSH_AUTHORIZED_KEYS_METADATA_KEY: Final = "ssh_authorized_keys"

# ---------------------------------------------------------------------------
# Waiters
# ---------------------------------------------------------------------------
RUNNING_WAIT_TIMEOUT_SECONDS: Final = 900
RUNNING_WAIT_POLL_SECONDS: Final = 15
VNIC_WAIT_TIMEOUT_SECONDS: Final = 300

# ---------------------------------------------------------------------------
# Filesystem locations
# ---------------------------------------------------------------------------
DEFAULT_CONFIG_FILENAME: Final = "config.toml"
DEFAULT_LOG_PATH: Final = "./logs/provisioner.jsonl"
STATE_SCHEMA_VERSION: Final = 2
STATE_FILENAME: Final = "state.json"
LOCK_FILENAME: Final = "provisioner.lock"

# ---------------------------------------------------------------------------
# Environment variable names
# ---------------------------------------------------------------------------
ENV_CONFIG_PATH: Final = "OCI_CAPACITY_CONFIG"
ENV_PROFILE: Final = "OCI_PROFILE"
ENV_REGION: Final = "OCI_REGION"
ENV_COMPARTMENT_ID: Final = "OCI_COMPARTMENT_ID"
ENV_SUBNET_ID: Final = "OCI_SUBNET_ID"
ENV_IMAGE_ID: Final = "OCI_IMAGE_ID"
ENV_SSH_PUBLIC_KEY_PATH: Final = "OCI_SSH_PUBLIC_KEY_PATH"
ENV_WEBHOOK_URL: Final = "OCI_CAPACITY_WEBHOOK_URL"
ENV_STATE_DIR: Final = "OCI_CAPACITY_STATE_DIR"

# Testing seam. When set, the CLI uses an in-process fake gateway driven by the
# referenced JSON scenario instead of the real OCI SDK, and performs no network
# I/O at all. It cannot be used to relax any guardrail: every policy check still
# runs. Used by the simulated end-to-end suite; documented in CONTRIBUTING.md.
ENV_FAKE_SCENARIO: Final = "OCI_CAPACITY_FAKE_SCENARIO"

# Integration-test opt-ins. Absent these, no test ever touches a real tenancy.
ENV_RUN_INTEGRATION: Final = "OCI_CAPACITY_RUN_INTEGRATION"
ENV_RUN_MUTATION: Final = "OCI_CAPACITY_RUN_MUTATION"

ENV_OVERRIDES: Final[tuple[str, ...]] = (
    ENV_CONFIG_PATH,
    ENV_PROFILE,
    ENV_REGION,
    ENV_COMPARTMENT_ID,
    ENV_SUBNET_ID,
    ENV_IMAGE_ID,
    ENV_SSH_PUBLIC_KEY_PATH,
    ENV_WEBHOOK_URL,
)


def default_state_dir() -> Path:
    """Return the directory used for run state and the cross-process lock.

    Honours ``OCI_CAPACITY_STATE_DIR`` first, then ``XDG_STATE_HOME``, and
    otherwise falls back to the XDG default of ``~/.local/state``.
    """
    override = os.environ.get(ENV_STATE_DIR)
    if override:
        return Path(override).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    return base / APP_NAME


class ExitCode(IntEnum):
    """Process exit codes.

    Distinct codes let shell wrappers and systemd units react sensibly: a
    ``CAPACITY_EXHAUSTED`` exit is a normal "try again later", whereas
    ``CONFIG_ERROR`` means a human has to fix something.
    """

    OK = 0
    """Success, or a safe no-op (an instance already exists)."""

    FATAL = 1
    """Unrecoverable error; do not retry without investigating."""

    USAGE = 2
    """Bad command-line usage (reserved for Typer/Click)."""

    CONFIG_ERROR = 3
    """Configuration is missing, malformed, or fails validation."""

    PRECHECK_FAILED = 4
    """A doctor check or a guardrail refused to let the launch proceed."""

    CAPACITY_EXHAUSTED = 5
    """Ran out of max runtime while still hitting host-capacity shortages."""

    ALREADY_LOCKED = 6
    """Another provisioner process holds the lock on this machine."""

    INTERRUPTED = 130
    """SIGINT/SIGTERM: shut down cleanly at the user's request."""
