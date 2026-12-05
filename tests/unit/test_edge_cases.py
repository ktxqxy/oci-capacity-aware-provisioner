"""Edge cases in the paths that only fire when something has gone wrong."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from oci_capacity_provisioner.config import build_config
from oci_capacity_provisioner.constants import ExitCode, default_state_dir
from oci_capacity_provisioner.errors import ConfigError, PrecheckError, ProvisionerError
from oci_capacity_provisioner.image_resolver import validate_image_section
from oci_capacity_provisioner.logging_setup import configure_logging, get_logger, shutdown_logging
from oci_capacity_provisioner.models import (
    CheckResult,
    CheckStatus,
    ImageSection,
    LaunchOutcome,
)
from oci_capacity_provisioner.provisioner import Provisioner, ShutdownSignal
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario
from oci_capacity_provisioner.testing.fake_gateway import FakeServiceError, ScenarioAttempt
from oci_capacity_provisioner.ui import (
    ConsoleReporter,
    NullReporter,
    build_console,
    format_duration,
    render_checks,
)
from tests.conftest import AD1, AD2, AD3, EXAMPLE_COMPARTMENT, EXAMPLE_SUBNET

# ---------------------------------------------------------------------------
# State directory resolution
# ---------------------------------------------------------------------------


def test_state_dir_prefers_the_explicit_override(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OCI_CAPACITY_STATE_DIR", str(tmp_path / "explicit"))
    assert default_state_dir() == tmp_path / "explicit"


def test_state_dir_honours_xdg_state_home(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("OCI_CAPACITY_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert default_state_dir().parent == tmp_path / "xdg"


def test_state_dir_falls_back_to_the_xdg_default(monkeypatch):
    monkeypatch.delenv("OCI_CAPACITY_STATE_DIR", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert default_state_dir().parts[-3:] == (
        ".local",
        "state",
        "oci-capacity-aware-provisioner",
    )


# ---------------------------------------------------------------------------
# Image section static validation
# ---------------------------------------------------------------------------


def test_pinned_image_skips_the_os_field_requirement():
    validate_image_section(ImageSection(image_id="ocid1.image.oc1.iad.aaaaaaaapinned"))


def test_missing_operating_system_is_rejected():
    section = ImageSection.model_construct(
        image_id="", operating_system="", operating_system_version="24.04", prefer_latest=False
    )
    with pytest.raises(ConfigError, match="operating_system"):
        validate_image_section(section)


def test_missing_operating_system_version_is_rejected():
    section = ImageSection.model_construct(
        image_id="",
        operating_system="Canonical Ubuntu",
        operating_system_version="",
        prefer_latest=False,
    )
    with pytest.raises(ConfigError, match="operating_system_version"):
        validate_image_section(section)


# ---------------------------------------------------------------------------
# Logging lifecycle
# ---------------------------------------------------------------------------


def test_reconfiguring_closes_the_previous_handle(tmp_path: Path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    configure_logging(level="INFO", json_log_path=first)
    get_logger().info("first.event")
    configure_logging(level="INFO", json_log_path=second)
    get_logger().info("second.event")
    shutdown_logging()

    assert "first.event" in first.read_text(encoding="utf-8")
    assert "second.event" in second.read_text(encoding="utf-8")
    assert "second.event" not in first.read_text(encoding="utf-8")


def test_shutdown_is_idempotent(tmp_path: Path):
    configure_logging(level="INFO", json_log_path=tmp_path / "log.jsonl")
    shutdown_logging()
    shutdown_logging()


def test_get_logger_configures_a_silent_logger_when_needed(capsys):
    import structlog

    structlog.reset_defaults()
    get_logger().info("no.output.expected")
    assert capsys.readouterr().out == ""
    shutdown_logging()


# ---------------------------------------------------------------------------
# Reporters and rendering
# ---------------------------------------------------------------------------


def test_null_reporter_swallows_everything():
    reporter = NullReporter()
    for method in ("heading", "info", "success", "warn", "error", "detail"):
        getattr(reporter, method)("anything")


def test_console_reporter_writes_each_severity(capsys):
    reporter = ConsoleReporter(build_console(no_color=True))
    reporter.heading("Heading")
    reporter.info("Info")
    reporter.success("Success")
    reporter.warn("Warn")
    reporter.error("Error")
    reporter.detail("Detail")
    output = capsys.readouterr().out
    for text in ("Heading", "Info", "Success", "Warn", "Error", "Detail"):
        assert text in output


def test_render_checks_prints_remedies(capsys):
    console = build_console(no_color=True)
    render_checks(
        console,
        [
            CheckResult("ok.check", CheckStatus.PASS, "fine"),
            CheckResult("bad.check", CheckStatus.FAIL, "broken", remedy="do the thing"),
        ],
        title="Example",
    )
    output = capsys.readouterr().out
    assert "bad.check" in output
    assert "do the thing" in output
    assert "What to do" in output


def test_render_checks_omits_the_remedy_block_when_all_pass(capsys):
    console = build_console(no_color=True)
    render_checks(console, [CheckResult("ok", CheckStatus.PASS, "fine")], title="Example")
    assert "What to do" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (45, "45s"), (90, "1m30s"), (3600, "1h00m"), (5400, "1h30m"), (-5, "0s")],
)
def test_duration_formatting(seconds: float, expected: str):
    assert format_duration(seconds) == expected


# ---------------------------------------------------------------------------
# Exit codes
# ---------------------------------------------------------------------------


def test_exit_codes_are_distinct():
    values = [member.value for member in ExitCode]
    assert len(values) == len(set(values))


def test_interrupted_uses_the_conventional_signal_code():
    assert int(ExitCode.INTERRUPTED) == 130


def test_every_provisioner_error_carries_an_exit_code():
    for cls in (ProvisionerError, ConfigError, PrecheckError):
        assert isinstance(cls("x").exit_code, ExitCode)


# ---------------------------------------------------------------------------
# The fake's own contract
# ---------------------------------------------------------------------------


def test_fake_service_error_exposes_the_sdk_attributes():
    error = FakeServiceError(429, "TooManyRequests", {"opc-request-id": "abc"}, "slow down")
    assert error.status == 429
    assert error.code == "TooManyRequests"
    assert error.request_id == "abc"
    assert error.message == "slow down"


def test_fake_gateway_persists_created_instances(tmp_path: Path):
    """This is what lets a second CLI process observe the first one's work."""
    import json

    path = tmp_path / "scenario.json"
    scenario = Scenario(
        compartment_id=EXAMPLE_COMPARTMENT,
        subnet_id=EXAMPLE_SUBNET,
        attempts=[ScenarioAttempt(result="success")],
        persist_path=str(path),
    )
    path.write_text(json.dumps(scenario.to_dict()), encoding="utf-8")

    gateway = FakeOciGateway(scenario)
    from oci_capacity_provisioner.models import LaunchRequest
    from oci_capacity_provisioner.state import build_idempotency_token

    request = LaunchRequest(
        display_name="demo",
        availability_domain=AD1,
        compartment_id=EXAMPLE_COMPARTMENT,
        subnet_id=EXAMPLE_SUBNET,
        image_id="ocid1.image.oc1.iad.fake",
        shape="VM.Standard.A1.Flex",
        ocpus=1,
        memory_gb=6,
        boot_volume_gb=50,
        assign_public_ip=True,
        ssh_authorized_keys="ssh-ed25519 AAAA test",
        idempotency_token=build_idempotency_token("fp", AD1, 0),
    )
    gateway.launch_instance(request)
    assert json.loads(path.read_text())["instances"][0]["display_name"] == "demo"


def test_fake_gateway_runs_off_the_end_of_the_script_as_capacity(gateway: FakeOciGateway):
    """So a scenario only has to script the interesting prefix."""
    from oci_capacity_provisioner.errors import ErrorCategory, classify_exception
    from oci_capacity_provisioner.models import LaunchRequest

    request = LaunchRequest(
        display_name="demo",
        availability_domain=AD1,
        compartment_id=EXAMPLE_COMPARTMENT,
        subnet_id=EXAMPLE_SUBNET,
        image_id="ocid1.image.oc1.iad.fake",
        shape="VM.Standard.A1.Flex",
        ocpus=1,
        memory_gb=6,
        boot_volume_gb=50,
        assign_public_ip=True,
        ssh_authorized_keys="ssh-ed25519 AAAA test",
        idempotency_token="ocap-test",
    )
    with pytest.raises(Exception) as excinfo:
        gateway.launch_instance(request)
    assert classify_exception(excinfo.value).category is ErrorCategory.CAPACITY


def test_fake_gateway_reports_a_missing_instance_as_not_found(gateway: FakeOciGateway):
    from oci_capacity_provisioner.errors import ErrorCategory, classify_exception

    with pytest.raises(Exception) as excinfo:
        gateway.get_instance("ocid1.instance.oc1.iad.aaaaaaaadoesnotexist")
    assert classify_exception(excinfo.value).category is ErrorCategory.NOT_FOUND


# ---------------------------------------------------------------------------
# Terminal outcomes on the provisioner
# ---------------------------------------------------------------------------


def test_timeout_notification_fires_when_the_budget_runs_out(
    config_document, state_store, monkeypatch
):
    """The one notification that fires without either success or a fatal error."""
    import httpx

    config_document["notification"] = {"enabled": True}
    config = build_config(
        config_document, environ={"OCI_CAPACITY_WEBHOOK_URL": "https://hooks.invalid/x"}
    )
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    from oci_capacity_provisioner.notifications import WebhookNotifier

    notifier = WebhookNotifier(
        config.webhook_url,
        enabled=True,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1, AD2, AD3],
        )
    )
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        notifier=notifier,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )
    # Keep preflight/fsync latency out of this notification test. One offline
    # round completes, then a deterministic budget gate forbids another wait.
    monkeypatch.setattr(
        "oci_capacity_provisioner.provisioner.RunDeadline.allows_wait",
        lambda self, delay: False,
    )
    outcome = provisioner.run()

    assert isinstance(outcome, LaunchOutcome)
    assert not outcome.succeeded
    assert len(sent) == 1
    import json as json_module

    assert json_module.loads(sent[0].content)["event"] == "provision.timeout"


def _record(sink: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    """Return a MockTransport handler that records each request."""

    def handler(request: httpx.Request) -> httpx.Response:
        sink.append(request)
        return httpx.Response(200)

    return handler


def test_once_does_not_send_a_timeout_notification(config_document, state_store):
    """`--once` is an explicit single attempt, not a run that ran out of time."""
    import httpx

    config_document["notification"] = {"enabled": True}
    config = build_config(
        config_document, environ={"OCI_CAPACITY_WEBHOOK_URL": "https://hooks.invalid/x"}
    )
    sent: list[httpx.Request] = []
    from oci_capacity_provisioner.notifications import WebhookNotifier

    notifier = WebhookNotifier(
        config.webhook_url,
        enabled=True,
        client=httpx.Client(transport=httpx.MockTransport(_record(sent))),
    )
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1, AD2, AD3],
        )
    )
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        notifier=notifier,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )
    provisioner.run(single_round=True)
    assert sent == []


def test_vnic_lookup_failure_does_not_fail_the_run(config, state_store):
    """The instance exists; missing addresses are a convenience, not a failure."""
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1],
            attempts=[ScenarioAttempt(result="success")],
        )
    )

    def boom(_compartment_id, _instance_id):
        raise RuntimeError("NotAuthorized")

    gateway.get_primary_vnic = boom  # type: ignore[method-assign]
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )
    outcome = provisioner.run(single_round=True)
    assert outcome.succeeded
    assert outcome.vnic is None


def test_wait_for_running_failure_reports_created_pending_not_success(config, state_store):
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1],
            attempts=[ScenarioAttempt(result="success")],
        )
    )

    def boom(_instance_id, *, timeout_seconds=900):
        raise TimeoutError("did not reach RUNNING")

    gateway.wait_for_running = boom  # type: ignore[method-assign]
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )
    outcome = provisioner.run(single_round=True)
    assert not outcome.succeeded
    assert outcome.fatal
    assert outcome.error_category == "CREATED_PENDING"
    assert outcome.instance is not None
    assert len(gateway.launch_calls) == 1
    from oci_capacity_provisioner.state import request_fingerprint

    state = state_store.load(request_fingerprint(config, gateway.scenario.image_id))
    assert state.instance_id == outcome.instance.id
    assert state.pending["status"] == "ACCEPTED"
    assert state.terminal_reason == "created_pending"


def test_a_failed_duplicate_check_never_launches(config, state_store):
    """Not knowing whether a duplicate exists must never mean "launch anyway"."""
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1],
            attempts=[ScenarioAttempt(availability_domain=AD1, result="timeout")],
        )
    )
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )

    calls = {"named": 0}
    original = gateway.list_instances

    def flaky(compartment_id, *, display_name=None):
        if display_name is not None:
            calls["named"] += 1
            # Let pre-flight's lookup through; break the per-attempt one.
            if calls["named"] > 1:
                raise RuntimeError("lookup failed in a way nobody anticipated")
        return original(compartment_id, display_name=display_name)

    gateway.list_instances = flaky  # type: ignore[method-assign]
    with pytest.raises(PrecheckError, match="Duplicate query failed"):
        provisioner.run(single_round=True)
    assert gateway.launch_calls == []


def test_an_unreadable_compartment_stops_preflight_with_guidance(config, state_store):
    """If the duplicate check cannot run at all, say so instead of guessing."""
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            subnet_id=EXAMPLE_SUBNET,
            availability_domains=[AD1],
            attempts=[ScenarioAttempt(result="success")],
        )
    )

    def boom(_compartment_id, *, display_name=None):
        raise RuntimeError("NotAuthorizedOrNotFound")

    gateway.list_instances = boom  # type: ignore[method-assign]
    provisioner = Provisioner(
        config=config,
        gateway=gateway,
        state_store=state_store,
        shutdown=ShutdownSignal(),
        use_capacity_report=False,
    )
    with pytest.raises(PrecheckError) as excinfo:
        provisioner.run(single_round=True)
    assert "incomplete or unmeasured" in excinfo.value.message
    assert gateway.launch_calls == []


def test_pid_is_recorded_in_state(config, state_store):
    from oci_capacity_provisioner.state import initialise_state

    state = initialise_state(state_store, config, "ocid1.image.oc1.iad.fake")
    assert state.pid == os.getpid()
