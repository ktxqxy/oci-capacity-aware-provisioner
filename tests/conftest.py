"""Shared fixtures.

Every fixture that touches the filesystem is redirected into ``tmp_path`` so a
test run can never read or write the developer's real state directory, config,
or SSH keys.
"""

from __future__ import annotations

import base64
import os
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest

from oci_capacity_provisioner.config import build_config
from oci_capacity_provisioner.constants import ENV_STATE_DIR
from oci_capacity_provisioner.models import ProvisionerConfig
from oci_capacity_provisioner.state import StateStore
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario

# Force colour before any test module imports the CLI. The CLI builds its Rich
# Console at module scope, so this cannot be done from a fixture — by then the
# console already exists and has decided whether to emit ANSI.
#
# CI sets FORCE_COLOR=1 and a developer's terminal usually does not, and that
# difference hid a real defect: Rich's highlighter injects ANSI *inside* tokens,
# so `$(oci-capacity-provisioner version)` did not equal the version and the
# release workflow's check failed. Pinning it here makes local runs catch that
# class of bug instead of leaving it to CI.
os.environ["FORCE_COLOR"] = "1"

EXAMPLE_TENANCY = "ocid1.tenancy.oc1..aaaaaaaaexampletenancy"
EXAMPLE_COMPARTMENT = "ocid1.compartment.oc1..aaaaaaaaexamplecompartment"
EXAMPLE_SUBNET = "ocid1.subnet.oc1.iad.aaaaaaaaexamplesubnet"
EXAMPLE_IMAGE = "ocid1.image.oc1.iad.aaaaaaaaexampleimage"

AD1 = "Uocm:US-ASHBURN-AD-1"
AD2 = "Uocm:US-ASHBURN-AD-2"
AD3 = "Uocm:US-ASHBURN-AD-3"


def make_ssh_public_key(key_type: str = "ssh-ed25519") -> str:
    """Build a structurally valid OpenSSH public key.

    The validator checks that the base64 blob starts with a length-prefixed copy
    of the key type, so a random string will not do.
    """
    body = b"\x00" * 32
    blob = (
        struct.pack(">I", len(key_type)) + key_type.encode() + struct.pack(">I", len(body)) + body
    )
    return f"{key_type} {base64.b64encode(blob).decode()} test@example"


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every filesystem location at the test's temporary directory."""
    monkeypatch.setenv(ENV_STATE_DIR, str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config-home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state-home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for leaked in (
        "OCI_PROFILE",
        "OCI_REGION",
        "OCI_COMPARTMENT_ID",
        "OCI_SUBNET_ID",
        "OCI_IMAGE_ID",
        "OCI_SSH_PUBLIC_KEY_PATH",
        "OCI_CAPACITY_WEBHOOK_URL",
        "OCI_CAPACITY_CONFIG",
        "OCI_CAPACITY_FAKE_SCENARIO",
        "OCI_CONFIG_FILE",
        "OCI_CONFIG_FILE_LOCATION",
        "OCI_CONFIG_PROFILE",
        "OCI_EXPECTED_TENANCY_ID",
        "OCI_CLI_CONFIG_FILE",
        "OCI_CLI_KEY_FILE",
        "OCI_CLI_KEY_CONTENT",
        "OCI_CLI_SECURITY_TOKEN_FILE",
        "OCI_CLI_AUTH",
        "OCI_CLI_ENDPOINT",
        "OCI_CLI_USER",
        "OCI_CLI_TENANCY",
        "OCI_CLI_FINGERPRINT",
        "OCI_CLI_PASSPHRASE",
        "OCI_CAPACITY_RUN_INTEGRATION",
        "OCI_CAPACITY_RUN_MUTATION",
    ):
        monkeypatch.delenv(leaked, raising=False)
    yield


@pytest.fixture
def ssh_key_path(tmp_path: Path) -> Path:
    path = tmp_path / "id_ed25519.pub"
    path.write_text(make_ssh_public_key() + "\n", encoding="utf-8")
    return path


@pytest.fixture
def config_document(ssh_key_path: Path, tmp_path: Path) -> dict:
    return {
        "oci": {
            "profile": "DEFAULT",
            "expected_tenancy_id": EXAMPLE_TENANCY,
            # Nonexistent, dedicated fake path: no credentials are needed/read.
            "config_file": str(tmp_path / "private" / "oci" / "fake-config"),
            "region": "us-ashburn-1",
            "compartment_id": EXAMPLE_COMPARTMENT,
            "subnet_id": EXAMPLE_SUBNET,
        },
        "image": {"image_id": ""},
        "instance": {
            "display_name": "test-a1",
            "ocpus": 2,
            "memory_gb": 12,
            "boot_volume_gb": 50,
            "ssh_public_key_path": str(ssh_key_path),
        },
        "retry": {"interval_seconds": 300, "max_runtime_hours": 1, "jitter_seconds": 0},
        "logging": {"level": "INFO", "json_log_path": ""},
        "notification": {"enabled": False},
    }


@pytest.fixture
def config(config_document: dict) -> ProvisionerConfig:
    return build_config(config_document)


@pytest.fixture
def state_store(tmp_path: Path) -> StateStore:
    return StateStore(tmp_path / "state")


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        tenancy_id=EXAMPLE_TENANCY,
        compartment_id=EXAMPLE_COMPARTMENT,
        subnet_id=EXAMPLE_SUBNET,
        image_id=EXAMPLE_IMAGE,
        availability_domains=[AD1, AD2, AD3],
    )


@pytest.fixture
def gateway(scenario: Scenario) -> FakeOciGateway:
    return FakeOciGateway(scenario)
