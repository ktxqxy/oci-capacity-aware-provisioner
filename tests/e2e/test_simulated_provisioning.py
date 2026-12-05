"""Simulated end-to-end provisioning.

Every test here shells out to the *installed* ``oci-capacity-provisioner``
binary — the same one a user runs — with a fake OCI gateway behind it. That
covers the parts unit tests cannot: argument parsing, exit codes, signal
handling, the file lock, state persistence across processes, and the fact that
the console-script entry point actually works.

No network traffic and no OCI credentials are involved. The fake replaces the
API layer only; every guardrail, pacing rule, and duplicate check runs exactly
as it would against a real tenancy.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from oci_capacity_provisioner.config import build_config, write_config
from oci_capacity_provisioner.constants import ENV_FAKE_SCENARIO, ENV_STATE_DIR, ExitCode
from oci_capacity_provisioner.testing import Scenario
from oci_capacity_provisioner.testing.fake_gateway import ScenarioAttempt
from tests.conftest import AD1, AD2, AD3, EXAMPLE_COMPARTMENT, EXAMPLE_SUBNET

pytestmark = pytest.mark.e2e

CLI = shutil.which("oci-capacity-provisioner")


def cli_command() -> list[str]:
    """Prefer the installed console script; fall back to ``python -m``.

    Running the console script is the point of this suite, but the module form
    keeps the tests useful in an environment where the entry point is not on
    PATH (an editable install inside a bare virtualenv, for instance).
    """
    if CLI:
        return [CLI]
    return [sys.executable, "-m", "oci_capacity_provisioner"]


@pytest.fixture
def workspace(tmp_path: Path, config_document: dict) -> dict:
    config_path = tmp_path / "config.toml"
    config_document["logging"]["json_log_path"] = str(tmp_path / "logs" / "provisioner.jsonl")
    write_config(build_config(config_document), config_path)

    scenario_path = tmp_path / "scenario.json"
    scenario = Scenario(
        compartment_id=EXAMPLE_COMPARTMENT,
        subnet_id=EXAMPLE_SUBNET,
        availability_domains=[AD1, AD2, AD3],
        capacity_report_supported=True,
        capacity_available_in=[],
        attempts=[
            ScenarioAttempt(availability_domain=AD1, result="capacity"),
            ScenarioAttempt(availability_domain=AD2, result="capacity"),
            ScenarioAttempt(availability_domain=AD3, result="success"),
        ],
    )
    scenario_path.write_text(json.dumps(scenario.to_dict(), indent=2), encoding="utf-8")

    env = dict(os.environ)
    env[ENV_FAKE_SCENARIO] = str(scenario_path)
    env[ENV_STATE_DIR] = str(tmp_path / "state")
    env["NO_COLOR"] = "1"
    env["COLUMNS"] = "200"
    for leaked in ("OCI_REGION", "OCI_COMPARTMENT_ID", "OCI_SUBNET_ID", "OCI_CAPACITY_WEBHOOK_URL"):
        env.pop(leaked, None)

    return {
        "config": config_path,
        "scenario": scenario_path,
        "env": env,
        "root": tmp_path,
        "log": tmp_path / "logs" / "provisioner.jsonl",
    }


def run(workspace: dict, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv built from the installed entry point
        [*cli_command(), *args, "--config", str(workspace["config"])],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=workspace["env"],
        cwd=workspace["root"],
        check=False,
    )


def scenario_state(workspace: dict) -> dict:
    return json.loads(workspace["scenario"].read_text(encoding="utf-8"))


def log_events(workspace: dict) -> list[dict]:
    path = workspace["log"]
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------
# The full documented flow
# ---------------------------------------------------------------------------


def test_full_provisioning_flow(workspace: dict):
    """doctor -> dry-run -> launch (AD1 full, AD2 full, AD3 succeeds) -> re-run.

    This is the exact sequence the README tells a new user to follow, and it
    asserts the twelve behaviours the project promises.
    """
    # 1. doctor passes on a healthy simulated environment.
    doctor = run(workspace, "doctor")
    assert doctor.returncode == 0, doctor.stdout + doctor.stderr
    assert "oci.authentication" in doctor.stdout
    assert "compute.shape" in doctor.stdout

    # 2. dry-run shows the request and sends nothing.
    dry = run(workspace, "launch", "--dry-run")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert "No LaunchInstance request was sent" in dry.stdout
    assert scenario_state(workspace)["instances"] == []

    # 3-9. launch: rotate AD1 -> AD2 -> AD3, succeed, wait for RUNNING, print IP.
    launch = run(workspace, "launch", "--once")
    assert launch.returncode == 0, launch.stdout + launch.stderr
    assert "Instance ready" in launch.stdout
    assert "RUNNING" in launch.stdout
    assert "203.0.113.42" in launch.stdout
    assert "ssh ubuntu@203.0.113.42" in launch.stdout

    instances = scenario_state(workspace)["instances"]
    assert len(instances) == 1
    assert instances[0]["availability_domain"] == AD3
    assert instances[0]["lifecycle_state"] == "RUNNING"

    # State was persisted by the child process.
    state_files = list((workspace["root"] / "state" / "runs").glob("*.json"))
    assert state_files, "no run state was written"
    state = json.loads(state_files[0].read_text(encoding="utf-8"))
    assert state["instance_id"]
    assert state["attempts"] == 3

    # The audit trail records the rotation and the success.
    events = [event["event"] for event in log_events(workspace)]
    assert events.count("launch.attempt") == 3
    assert "run.succeeded" in events

    # A second CLI run fails closed at the doctor gate on the live same-name
    # resource; name/specs alone are not provenance. It must not send a launch.
    second = run(workspace, "launch", "--once")
    assert second.returncode == int(ExitCode.PRECHECK_FAILED), second.stdout + second.stderr
    assert "duplicate.instance" in second.stdout
    assert len(scenario_state(workspace)["instances"]) == 1

    second_events = [event["event"] for event in log_events(workspace)]
    assert second_events.count("launch.attempt") == 3  # unchanged: nothing new was sent
    assert "run.already_exists" not in second_events


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def test_status_after_a_successful_launch(workspace: dict):
    assert run(workspace, "launch", "--once").returncode == 0
    status = run(workspace, "status")
    assert status.returncode == 0
    assert "RUNNING" in status.stdout
    assert "203.0.113.42" in status.stdout
    assert AD3 in status.stdout


def test_dry_run_after_creation_reports_recovery_without_new_send(workspace: dict):
    assert run(workspace, "launch", "--once").returncode == 0
    scenario_before = workspace["scenario"].read_bytes()
    result = run(workspace, "launch", "--dry-run", "--skip-doctor")
    assert result.returncode == int(ExitCode.PRECHECK_FAILED)
    assert "Recovery only" in result.stdout
    assert "No LaunchInstance request was sent" in result.stdout
    assert "IndexError" not in result.stderr
    assert workspace["scenario"].read_bytes() == scenario_before


def test_status_before_anything_exists(workspace: dict):
    status = run(workspace, "status")
    assert status.returncode == 0
    assert "No live instance" in status.stdout


# ---------------------------------------------------------------------------
# Guardrails, end to end
# ---------------------------------------------------------------------------


def test_allowance_guardrail_blocks_the_run(workspace: dict):
    scenario = scenario_state(workspace)
    scenario["instances"] = [
        {
            "id": "ocid1.instance.oc1.iad.aaaaaaaaother",
            "display_name": "an-unrelated-instance",
            "lifecycle_state": "RUNNING",
            "availability_domain": AD1,
            "shape": "VM.Standard.A1.Flex",
            "ocpus": 2,
            "memory_in_gbs": 12,
        }
    ]
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    result = run(workspace, "launch", "--once")
    assert result.returncode == int(ExitCode.PRECHECK_FAILED)
    # Still exactly one instance: no launch request was sent.
    assert len(scenario_state(workspace)["instances"]) == 1


def test_private_subnet_blocks_the_run(workspace: dict):
    scenario = scenario_state(workspace)
    scenario["subnet_prohibits_public_ip"] = True
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    result = run(workspace, "launch", "--once")
    assert result.returncode == int(ExitCode.PRECHECK_FAILED)
    assert scenario_state(workspace)["instances"] == []


def test_fatal_error_stops_without_a_traceback(workspace: dict):
    scenario = scenario_state(workspace)
    scenario["attempts"] = [
        {
            "availability_domain": None,
            "result": "error",
            "status": 403,
            "code": "NotAuthorized",
            "message": "Authorization failed.",
        }
    ]
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    result = run(workspace, "launch", "--once")
    assert result.returncode != 0
    assert "Traceback" not in result.stdout + result.stderr
    assert scenario_state(workspace)["instances"] == []


def test_capacity_exhausted_exit_code(workspace: dict):
    scenario = scenario_state(workspace)
    scenario["attempts"] = []
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    result = run(workspace, "launch", "--once")
    assert result.returncode == int(ExitCode.CAPACITY_EXHAUSTED)
    assert scenario_state(workspace)["instances"] == []


# ---------------------------------------------------------------------------
# Locking across processes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals are required")
def test_second_process_is_refused_while_one_holds_the_lock(workspace: dict):
    """A real second process, not a second lock object in the same interpreter."""
    scenario = scenario_state(workspace)
    scenario["attempts"] = []  # never succeeds, so the first run keeps the lock
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    first = subprocess.Popen(  # noqa: S603 - fixed argv
        [*cli_command(), "launch", "--config", str(workspace["config"])],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=workspace["env"],
        cwd=workspace["root"],
    )
    try:
        lock_meta = workspace["root"] / "state" / "provisioner.lock.json"
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not lock_meta.is_file():
            if first.poll() is not None:
                pytest.fail("the first process exited before taking the lock")
            time.sleep(0.1)
        assert lock_meta.is_file(), "the first process never took the lock"

        second = run(workspace, "launch", "--once", timeout=60)
        assert second.returncode == int(ExitCode.ALREADY_LOCKED)
        assert "lock" in (second.stdout + second.stderr).lower()
        dry = run(workspace, "launch", "--dry-run", "--skip-doctor", timeout=60)
        assert dry.returncode == int(ExitCode.ALREADY_LOCKED)
    finally:
        first.send_signal(signal.SIGTERM)
        first.wait(timeout=60)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals are required")
def test_sigint_shuts_down_cleanly_and_releases_the_lock(workspace: dict):
    """Ctrl-C must save state, release the lock, and exit 130."""
    scenario = scenario_state(workspace)
    scenario["attempts"] = []  # keeps the process in the retry loop
    workspace["scenario"].write_text(json.dumps(scenario), encoding="utf-8")

    process = subprocess.Popen(  # noqa: S603 - fixed argv
        [*cli_command(), "launch", "--config", str(workspace["config"])],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=workspace["env"],
        cwd=workspace["root"],
    )
    lock_meta = workspace["root"] / "state" / "provisioner.lock.json"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not lock_meta.is_file():
        if process.poll() is not None:
            pytest.fail("the process exited before taking the lock")
        time.sleep(0.1)
    assert lock_meta.is_file()

    # Give the run a moment to reach the interruptible sleep between rounds.
    time.sleep(1.0)
    process.send_signal(signal.SIGINT)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == int(ExitCode.INTERRUPTED), stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert not lock_meta.exists(), "the lock was not released on shutdown"

    state_files = list((workspace["root"] / "state" / "runs").glob("*.json"))
    assert state_files
    assert json.loads(state_files[0].read_text())["terminal_reason"] == "interrupted"


# ---------------------------------------------------------------------------
# Packaging surface
# ---------------------------------------------------------------------------


def test_installed_entry_point_reports_its_version(workspace: dict):
    result = subprocess.run(  # noqa: S603 - fixed argv
        [*cli_command(), "version"],
        capture_output=True,
        text=True,
        timeout=60,
        env=workspace["env"],
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip()


def test_installed_entry_point_has_help(workspace: dict):
    result = subprocess.run(  # noqa: S603 - fixed argv
        [*cli_command(), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env=workspace["env"],
        check=False,
    )
    assert result.returncode == 0
    assert "launch" in result.stdout


def test_no_credentials_are_required_anywhere(workspace: dict):
    """The whole suite must run on a machine with no ~/.oci/config at all."""
    env = dict(workspace["env"])
    env["HOME"] = str(workspace["root"] / "empty-home")
    (workspace["root"] / "empty-home").mkdir(exist_ok=True)
    result = subprocess.run(  # noqa: S603 - fixed argv
        [*cli_command(), "doctor", "--config", str(workspace["config"])],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=workspace["root"],
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
