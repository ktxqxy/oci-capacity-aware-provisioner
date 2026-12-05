"""The provisioning state machine.

These are the tests that hold the product's promises: rotate on capacity
shortages, stop instantly on success, never double-create, never exceed the
allowance, and never keep going after an error it does not understand.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from oci_capacity_provisioner import task_guardrails
from oci_capacity_provisioner.config import build_config
from oci_capacity_provisioner.errors import (
    ErrorCategory,
    GuardrailViolation,
    PrecheckError,
    RequestOutcomeUnknown,
    StateIntegrityError,
    classify_exception,
)
from oci_capacity_provisioner.models import InstanceInfo, VolumeUsage
from oci_capacity_provisioner.provisioner import (
    Provisioner,
    ShutdownRequested,
    ShutdownSignal,
)
from oci_capacity_provisioner.retry_policy import AvailabilityDomainRotation, RunDeadline
from oci_capacity_provisioner.state import StateStore
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario
from oci_capacity_provisioner.testing.fake_gateway import ScenarioAttempt
from oci_capacity_provisioner.validators import SshKeyError
from tests.conftest import AD1, AD2, AD3, EXAMPLE_COMPARTMENT, EXAMPLE_SUBNET


@pytest.fixture
def make_provisioner(config, state_store: StateStore):
    def _build(scenario: Scenario, **kwargs) -> tuple[Provisioner, FakeOciGateway]:
        gateway = FakeOciGateway(scenario)
        provisioner = Provisioner(
            config=kwargs.pop("config", config),
            gateway=gateway,
            state_store=state_store,
            shutdown=kwargs.pop("shutdown", ShutdownSignal()),
            use_capacity_report=kwargs.pop("use_capacity_report", False),
        )
        return provisioner, gateway

    return _build


def base_scenario(**overrides: Any) -> Scenario:
    defaults: dict[str, Any] = {
        "compartment_id": EXAMPLE_COMPARTMENT,
        "subnet_id": EXAMPLE_SUBNET,
        "availability_domains": [AD1, AD2, AD3],
    }
    defaults.update(overrides)
    return Scenario(**defaults)


# ---------------------------------------------------------------------------
# The headline behaviour
# ---------------------------------------------------------------------------


def test_rotates_availability_domains_and_stops_on_the_first_success(make_provisioner):
    """AD-1 and AD-2 are full, AD-3 has room: three attempts, then stop."""
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(availability_domain=AD1, result="capacity"),
            ScenarioAttempt(availability_domain=AD2, result="capacity"),
            ScenarioAttempt(availability_domain=AD3, result="success"),
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    outcome = provisioner.run(single_round=True)

    assert outcome.succeeded
    assert outcome.instance is not None
    assert outcome.instance.lifecycle_state == "RUNNING"
    assert outcome.instance.availability_domain == AD3
    assert [call.availability_domain for call in gateway.launch_calls] == [AD1, AD2, AD3]


def test_success_stops_immediately_without_trying_later_domains(make_provisioner):
    scenario = base_scenario(attempts=[ScenarioAttempt(availability_domain=AD1, result="success")])
    provisioner, gateway = make_provisioner(scenario)
    outcome = provisioner.run(single_round=True)

    assert outcome.succeeded
    assert len(gateway.launch_calls) == 1


def test_public_ip_is_returned_on_success(make_provisioner):
    scenario = base_scenario(attempts=[ScenarioAttempt(result="success")])
    provisioner, _ = make_provisioner(scenario)
    outcome = provisioner.run(single_round=True)
    assert outcome.vnic is not None
    assert outcome.vnic.public_ip == "203.0.113.42"


def test_once_stops_after_a_single_round(make_provisioner):
    """No second round, no sleeping, one attempt per domain."""
    provisioner, gateway = make_provisioner(base_scenario())
    outcome = provisioner.run(single_round=True)

    assert not outcome.succeeded
    assert outcome.rounds == 1
    assert len(gateway.launch_calls) == 3


# ---------------------------------------------------------------------------
# Duplicate prevention
# ---------------------------------------------------------------------------


def test_unowned_existing_instance_stops_the_run(make_provisioner, config):
    scenario = base_scenario(
        instances=[
            {
                "id": "ocid1.instance.oc1.iad.aaaaaaaaexisting",
                "display_name": config.instance.display_name,
                "lifecycle_state": "RUNNING",
                "availability_domain": AD1,
                "shape": "VM.Standard.A1.Flex",
                "ocpus": 2,
                "memory_in_gbs": 12,
            }
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(RequestOutcomeUnknown, match="provenance"):
        provisioner.run()
    assert gateway.launch_calls == []


@pytest.mark.parametrize("state", ["PROVISIONING", "STARTING", "RUNNING", "STOPPING", "STOPPED"])
def test_any_non_terminated_state_counts_as_a_duplicate(make_provisioner, config, state: str):
    scenario = base_scenario(
        instances=[
            {
                "id": "ocid1.instance.oc1.iad.aaaaaaaaexisting",
                "display_name": config.instance.display_name,
                "lifecycle_state": state,
                "availability_domain": AD1,
                "shape": "VM.Standard.A1.Flex",
                "ocpus": 1,
                "memory_in_gbs": 6,
            }
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run()
    assert gateway.launch_calls == []


def test_terminated_instance_does_not_block_a_new_launch(make_provisioner, config):
    scenario = base_scenario(
        instances=[
            {
                "id": "ocid1.instance.oc1.iad.aaaaaaaagone",
                "display_name": config.instance.display_name,
                "lifecycle_state": "TERMINATED",
                "availability_domain": AD1,
                "shape": "VM.Standard.A1.Flex",
                "ocpus": 2,
                "memory_in_gbs": 12,
            }
        ],
        attempts=[ScenarioAttempt(result="success")],
    )
    provisioner, gateway = make_provisioner(scenario)
    outcome = provisioner.run(single_round=True)
    assert outcome.succeeded
    assert not outcome.already_existed
    assert len(gateway.launch_calls) == 1


def test_duplicate_check_runs_before_every_request(make_provisioner):
    """A run can last two days; the check cannot be a one-off at startup."""
    scenario = base_scenario()
    provisioner, gateway = make_provisioner(scenario)
    calls: list[str | None] = []
    original = gateway.list_instances

    def spy(compartment_id, *, display_name=None):
        calls.append(display_name)
        return original(compartment_id, display_name=display_name)

    gateway.list_instances = spy
    provisioner.run(single_round=True)

    named_lookups = [name for name in calls if name is not None]
    assert len(named_lookups) >= len(gateway.launch_calls)


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_each_domain_gets_its_own_token(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    provisioner.run(single_round=True)
    tokens = [call.idempotency_token for call in gateway.launch_calls]
    assert len(set(tokens)) == len(tokens)


def test_timeout_reconciles_against_oci_before_continuing(make_provisioner, config):
    """A timed-out launch may have created the instance; ask, do not assume."""
    scenario = base_scenario(attempts=[ScenarioAttempt(availability_domain=AD1, result="timeout")])
    provisioner, gateway = make_provisioner(scenario)

    original = gateway.list_instances
    reconciled: list[bool] = []

    def spy(compartment_id, *, display_name=None):
        if gateway.launch_calls:
            reconciled.append(True)
            # Simulate the launch having landed server-side after the timeout.
            gateway.scenario.instances = [
                {
                    "id": "ocid1.instance.oc1.iad.aaaaaaaalanded",
                    "display_name": config.instance.display_name,
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": "VM.Standard.A1.Flex",
                    "ocpus": 2,
                    "memory_in_gbs": 12,
                }
            ]
            gateway._instances = [
                strict_projection(
                    FakeOciGateway._instance_from_payload(gateway.scenario.instances[0]),
                    journal_for(provisioner, gateway),
                )
            ]
            gateway.list_instances = original
        return original(compartment_id, display_name=display_name)

    gateway.list_instances = spy
    outcome = provisioner.run(single_round=True)

    assert reconciled
    assert outcome.succeeded
    assert outcome.already_existed
    assert len(gateway.launch_calls) == 1


def test_invalidated_retry_token_is_unknown_without_rotation(make_provisioner):
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1,
                result="error",
                status=409,
                code="InvalidatedRetryToken",
                message="The provided retry token was used in an earlier request.",
            ),
            ScenarioAttempt(availability_domain=AD1, result="success"),
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    assert len(gateway.launch_calls) == 1


# ---------------------------------------------------------------------------
# Fatal errors stop the run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "NotAuthenticated"),
        (403, "NotAuthorized"),
        (400, "LimitExceeded"),
        (400, "InvalidParameter"),
        (404, "NotAuthorizedOrNotFound"),
    ],
)
def test_fatal_errors_stop_immediately(make_provisioner, status: int, code: str):
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1, result="error", status=status, code=code, message="denied"
            )
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    if status == 401:
        with pytest.raises(RequestOutcomeUnknown):
            provisioner.run()
    else:
        outcome = provisioner.run()
        assert not outcome.succeeded
    assert len(gateway.launch_calls) == 1


def test_unknown_error_stops_the_run(make_provisioner):
    """Failing closed on the unrecognised case, end to end."""
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1, result="error", status=418, code="Teapot", message="?"
            )
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run()
    assert len(gateway.launch_calls) == 1


def test_capacity_error_does_not_stop_the_run(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    provisioner.run(single_round=True)
    assert len(gateway.launch_calls) == 3


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------


def test_guardrail_violation_prevents_any_request(make_provisioner, config_document: dict):
    """Existing usage plus the request exceeds the allowance: send nothing."""
    config_document["instance"]["ocpus"] = 2
    config = build_config(config_document)
    scenario = base_scenario(
        instances=[
            {
                "id": "ocid1.instance.oc1.iad.aaaaaaaaother",
                "display_name": "someone-elses",
                "lifecycle_state": "RUNNING",
                "availability_domain": AD1,
                "shape": "VM.Standard.A1.Flex",
                "ocpus": 2,
                "memory_in_gbs": 12,
            }
        ],
        attempts=[ScenarioAttempt(result="success")],
    )
    provisioner, gateway = make_provisioner(scenario, config=config)
    with pytest.raises(GuardrailViolation):
        provisioner.run()
    assert gateway.launch_calls == []


def test_unmeasurable_usage_prevents_any_request(make_provisioner):
    scenario = base_scenario(attempts=[ScenarioAttempt(result="success")])
    provisioner, gateway = make_provisioner(scenario)

    def boom(*_args, **_kwargs):
        raise RuntimeError("no permission to list volumes")

    gateway.list_volumes = boom
    with pytest.raises(PrecheckError, match="incomplete or unmeasured"):
        provisioner.run()
    assert gateway.launch_calls == []


def test_storage_ceiling_prevents_any_request(make_provisioner):
    scenario = base_scenario(
        volumes=[{"id": "ocid1.bootvolume.oc1.iad.a", "size_in_gbs": 190, "kind": "boot"}],
        attempts=[ScenarioAttempt(result="success")],
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(GuardrailViolation, match="storage"):
        provisioner.run()
    assert gateway.launch_calls == []


# ---------------------------------------------------------------------------
# Pre-flight resolution
# ---------------------------------------------------------------------------


def test_configured_domain_not_in_the_region_is_rejected(make_provisioner, config_document: dict):
    config_document["retry"]["availability_domains"] = ["Uocm:EU-FRANKFURT-1-AD-1"]
    provisioner, gateway = make_provisioner(base_scenario(), config=build_config(config_document))
    with pytest.raises(PrecheckError, match="not present"):
        provisioner.run()
    assert gateway.launch_calls == []


def test_configured_domains_restrict_the_rotation(make_provisioner, config_document: dict):
    config_document["retry"]["availability_domains"] = [AD2]
    provisioner, gateway = make_provisioner(base_scenario(), config=build_config(config_document))
    provisioner.run(single_round=True)
    assert [call.availability_domain for call in gateway.launch_calls] == [AD2]


def test_missing_ssh_key_prevents_any_request(make_provisioner, config_document: dict):
    config_document["instance"]["ssh_public_key_path"] = "/nonexistent/key.pub"
    provisioner, gateway = make_provisioner(base_scenario(), config=build_config(config_document))
    with pytest.raises(SshKeyError):
        provisioner.run()
    assert gateway.launch_calls == []


# ---------------------------------------------------------------------------
# Capacity report
# ---------------------------------------------------------------------------


def test_capacity_report_reorders_but_never_skips_domains(make_provisioner):
    scenario = base_scenario(
        capacity_report_supported=True,
        capacity_available_in=[AD3],
        attempts=[ScenarioAttempt(availability_domain=AD3, result="success")],
    )
    provisioner, gateway = make_provisioner(scenario, use_capacity_report=True)
    outcome = provisioner.run(single_round=True)

    assert outcome.succeeded
    assert gateway.launch_calls[0].availability_domain == AD3


def test_missing_capacity_report_permission_is_only_a_warning(make_provisioner):
    scenario = base_scenario(
        capacity_report_supported=False,
        attempts=[ScenarioAttempt(availability_domain=AD1, result="success")],
    )
    provisioner, _ = make_provisioner(scenario, use_capacity_report=True)
    assert provisioner.run(single_round=True).succeeded


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


def test_shutdown_signal_interrupts_the_run(make_provisioner):
    shutdown = ShutdownSignal()
    shutdown.request("received SIGINT")
    provisioner, gateway = make_provisioner(base_scenario(), shutdown=shutdown)
    with pytest.raises(ShutdownRequested):
        provisioner.run()
    assert gateway.launch_calls == []


def test_shutdown_wakes_a_sleeping_wait_immediately():
    shutdown = ShutdownSignal()
    timer = threading.Timer(0.05, shutdown.request, args=("received SIGTERM",))
    timer.start()
    try:
        assert shutdown.wait(30.0) is True
    finally:
        timer.cancel()
    assert shutdown.reason == "received SIGTERM"


def test_shutdown_keeps_the_first_reason():
    shutdown = ShutdownSignal()
    shutdown.request("received SIGINT")
    shutdown.request("received SIGTERM")
    assert shutdown.reason == "received SIGINT"


def test_interrupted_run_records_state(make_provisioner, state_store: StateStore, config):
    shutdown = ShutdownSignal()
    provisioner, gateway = make_provisioner(base_scenario(), shutdown=shutdown)

    original = gateway.launch_instance

    def stop_after_first(request):
        shutdown.request("received SIGINT")
        return original(request)

    gateway.launch_instance = stop_after_first
    with pytest.raises(ShutdownRequested):
        provisioner.run()

    from oci_capacity_provisioner.state import request_fingerprint

    state = state_store.load(request_fingerprint(config, gateway.scenario.image_id))
    assert state.terminal_reason == "interrupted"


# ---------------------------------------------------------------------------
# Throttling
# ---------------------------------------------------------------------------


def test_explicit_throttling_waits_before_next_domain(make_provisioner, monkeypatch):
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1,
                result="error",
                status=429,
                code="TooManyRequests",
                message="slow down",
            ),
            ScenarioAttempt(availability_domain=AD2, result="success"),
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    delays = []
    monkeypatch.setattr(ShutdownSignal, "wait", lambda self, delay: delays.append(delay) or False)
    outcome = provisioner.run(single_round=True)

    assert outcome.succeeded
    assert delays == [provisioner.config.retry.interval_seconds]
    assert [call.availability_domain for call in gateway.launch_calls] == [AD1, AD2]


def test_throttling_retries_are_bounded(make_provisioner, monkeypatch):
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1,
                result="error",
                status=429,
                code="TooManyRequests",
                message="slow down",
            )
            for _ in range(20)
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    monkeypatch.setattr(ShutdownSignal, "wait", lambda self, delay: False)
    provisioner.run(single_round=True)
    ad1_calls = [c for c in gateway.launch_calls if c.availability_domain == AD1]
    assert len(ad1_calls) == 1


# ---------------------------------------------------------------------------
# The fake raises what production raises
# ---------------------------------------------------------------------------


def test_fake_capacity_error_classifies_as_capacity():
    from oci_capacity_provisioner.testing.fake_gateway import out_of_capacity_error

    assert classify_exception(out_of_capacity_error()).category is ErrorCategory.CAPACITY


# ---------------------------------------------------------------------------
# Audit regressions
# ---------------------------------------------------------------------------


def test_fatal_outcome_is_distinguishable_from_capacity_exhaustion(make_provisioner):
    """They must not share an exit code.

    The systemd unit in the docs sets `SuccessExitStatus=0 5 130`, so a fatal
    error reported as exit 5 would be seen by the supervisor as success — a
    permission or quota failure would be silently swallowed.
    """
    fatal = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=AD1,
                result="error",
                status=403,
                code="NotAuthorized",
                message="denied",
            )
        ]
    )
    provisioner, _ = make_provisioner(fatal)
    outcome = provisioner.run()
    assert not outcome.succeeded
    assert outcome.fatal
    assert outcome.error_category == "PERMISSION"

    exhausted_provisioner, _ = make_provisioner(base_scenario())
    exhausted = exhausted_provisioner.run(single_round=True)
    assert not exhausted.succeeded
    assert not exhausted.fatal


def test_usage_is_measured_over_the_whole_region_not_the_configured_subset(
    make_provisioner, config_document: dict
):
    """Restricting availability_domains must not hide storage in the others.

    Boot volumes are listed per availability domain, so measuring only the
    configured subset would undercount the 200 GB ceiling.
    """
    config_document["retry"]["availability_domains"] = [AD1]
    config = build_config(config_document)
    seen: list[list[str]] = []

    scenario = base_scenario(attempts=[ScenarioAttempt(result="success")])
    provisioner, gateway = make_provisioner(scenario, config=config)
    original = gateway.list_volumes

    def spy(compartment_id, availability_domains):
        seen.append(list(availability_domains))
        return original(compartment_id, availability_domains)

    gateway.list_volumes = spy
    preflight = provisioner.preflight()

    assert preflight.availability_domains == [AD1], "launches must honour the subset"
    assert seen, "volumes were never listed"
    for domains in seen:
        assert set(domains) == {AD1, AD2, AD3}, "usage must sweep every domain in the region"


def test_repeated_token_rejection_cannot_loop_forever(make_provisioner):
    """An unbounded rotate-and-retry would be exactly the hammering this avoids."""
    scenario = base_scenario(
        attempts=[
            ScenarioAttempt(
                availability_domain=ad,
                result="error",
                status=409,
                code="InvalidatedRetryToken",
                message="The provided retry token was used in an earlier request.",
            )
            for ad in (AD1, AD1, AD1, AD2, AD2, AD2, AD3, AD3, AD3)
        ]
    )
    provisioner, gateway = make_provisioner(scenario)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    per_domain: dict[str, int] = {}
    for call in gateway.launch_calls:
        per_domain[call.availability_domain] = per_domain.get(call.availability_domain, 0) + 1
    assert per_domain, "no launches were attempted"
    for domain, count in per_domain.items():
        assert count <= 2, f"{domain} was retried {count} times after token rejection"


def strict_projection(instance, state):
    """Authoritative mock projection; the production adapter must supply these facts."""
    fields = {}
    for name in (
        "image_id", "compartment_id", "subnet_id", "boot_volume_gb",
        "assign_public_ip", "ssh_public_key_sha256",
    ):
        fields[name] = state.request_identity[name]
    fields["time_created"] = datetime.now(UTC)
    return replace(instance, **fields)


def journal_for(provisioner, gateway):
    from oci_capacity_provisioner.state import request_fingerprint

    return provisioner.store.load(request_fingerprint(
        provisioner.config, gateway.scenario.image_id
    ))


def test_launch_observes_fsynced_pending_before_send(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    original = gateway.launch_instance

    def launch(request):
        state = journal_for(provisioner, gateway)
        assert state.pending["status"] == "PREPARED"
        assert state.pending["token"] == request.idempotency_token
        assert state.pending["availability_domain"] == request.availability_domain
        assert state.pending["identity"]["image_id"] == request.image_id
        assert provisioner.store.pending_path.exists()
        return original(request)

    gateway.launch_instance = launch
    assert provisioner.run(single_round=True).succeeded


def test_pending_persistence_failure_never_sends_launch(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(base_scenario())
    original = provisioner.store.save

    def save(state):
        if state.unresolved:
            raise OSError("fsync failed")
        return original(state)

    monkeypatch.setattr(provisioner.store, "save", save)
    with pytest.raises(OSError, match="fsync"):
        provisioner.run(single_round=True)
    assert gateway.launch_calls == []


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timeout"), ConnectionResetError("reset"), RuntimeError("bare error")],
)
def test_unknown_empty_reconcile_retains_identity_and_stops_on_restart(
    make_provisioner, error
):
    provisioner, gateway = make_provisioner(base_scenario())

    def launch(request):
        gateway.launch_calls.append(request)
        raise error

    gateway.launch_instance = launch
    with pytest.raises(RequestOutcomeUnknown) as failure:
        provisioner.run(single_round=True)
    assert failure.value.__cause__ is error
    state = journal_for(provisioner, gateway)
    assert state.pending["status"] == "UNKNOWN"
    old_pending = dict(state.pending)
    old_epoch = state.token_epoch
    state.token_issued_at = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    provisioner.store.save(state)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    saved = journal_for(provisioner, gateway)
    assert saved.pending == old_pending
    assert saved.token_epoch == old_epoch
    assert len(gateway.launch_calls) == 1


def test_failed_reconciliation_is_not_treated_as_empty(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    original = gateway.list_instances

    def lookup(*args, **kwargs):
        if gateway.launch_calls:
            raise ConnectionError("query failed")
        return original(*args, **kwargs)

    gateway.list_instances = lookup
    with pytest.raises(RequestOutcomeUnknown, match="reconciliation failed"):
        provisioner.run(single_round=True)
    assert journal_for(provisioner, gateway).pending["status"] == "UNKNOWN"
    assert len(gateway.launch_calls) == 1


def test_wait_failure_is_created_pending_and_restart_uses_ocid(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )

    def timeout(*args, **kwargs):
        raise TimeoutError("not RUNNING")

    monkeypatch.setattr(gateway, "wait_for_running", timeout)
    outcome = provisioner.run(single_round=True)
    assert not outcome.succeeded
    assert outcome.fatal and outcome.error_category == "CREATED_PENDING"
    state = journal_for(provisioner, gateway)
    assert state.pending["status"] == "ACCEPTED"
    assert state.terminal_reason == "created_pending"

    calls = []
    original_get = gateway.get_instance
    original_list = gateway.list_instances

    def get(*args, **kwargs):
        calls.append("ocid")
        return original_get(*args, **kwargs)

    def lookup(*args, **kwargs):
        calls.append("name")
        return original_list(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_instance", get)
    monkeypatch.setattr(gateway, "list_instances", lookup)
    resumed = provisioner.run(single_round=True)
    assert calls[0] == "ocid"
    assert not resumed.succeeded
    assert resumed.instance.id == outcome.instance.id
    assert len(gateway.launch_calls) == 1


def test_restart_known_running_ocid_finishes_without_launch(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    assert provisioner.run(single_round=True).succeeded
    assert provisioner.run(single_round=True).succeeded
    assert len(gateway.launch_calls) == 1


def test_known_ocid_lookup_failure_stops_without_name_fallback(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    provisioner.run(single_round=True)

    def missing(*args, **kwargs):
        raise ConnectionError("no authoritative answer")

    monkeypatch.setattr(gateway, "get_instance", missing)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    assert len(gateway.launch_calls) == 1


@pytest.mark.parametrize("mutation", ["shape", "ocpus", "memory_in_gbs", "id"])
def test_wait_response_must_match_created_identity(make_provisioner, monkeypatch, mutation):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    original = gateway.wait_for_running

    def mismatched(instance_id, **kwargs):
        running = original(instance_id, **kwargs)
        value = "wrong" if mutation in {"shape", "id"} else 99
        return replace(running, **{mutation: value})

    monkeypatch.setattr(gateway, "wait_for_running", mismatched)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    assert journal_for(provisioner, gateway).terminal_reason != "succeeded"
    assert len(gateway.launch_calls) == 1


def test_multiple_same_name_instances_cannot_be_arbitrarily_selected(make_provisioner, config):
    instance = {
        "id": "first", "display_name": config.instance.display_name,
        "shape": config.instance.shape, "ocpus": 2, "memory_in_gbs": 12,
        "availability_domain": AD1,
    }
    provisioner, gateway = make_provisioner(
        base_scenario(instances=[instance, {**instance, "id": "second"}])
    )
    with pytest.raises(RequestOutcomeUnknown, match="Multiple"):
        provisioner.run(single_round=True)
    assert gateway.launch_calls == []


def test_prepared_crash_journal_is_unknown_on_restart(make_provisioner):
    from oci_capacity_provisioner.provisioner import build_dry_run_request

    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()
    request = build_dry_run_request(provisioner.config, preflight, AD1)
    preflight.state.prepare_launch(request)
    provisioner.store.save(preflight.state)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    assert journal_for(provisioner, gateway).pending["status"] == "UNKNOWN"
    assert gateway.launch_calls == []


def test_changed_ssh_or_name_cannot_bypass_global_pending(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    provisioner.config.instance.display_name = "different-task"
    with pytest.raises(RequestOutcomeUnknown, match="Configuration changed"):
        provisioner.run(single_round=True)
    assert len(gateway.launch_calls) == 1


def test_corrupt_journal_stops_before_gateway_calls(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    path = provisioner.store.path_for("corrupt")
    path.parent.mkdir(parents=True)
    path.write_text("{")
    with pytest.raises(StateIntegrityError):
        provisioner.run(single_round=True)
    assert gateway.launch_calls == []


def test_duplicate_query_failure_before_send_never_rotates_ads(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()

    def failed(*args, **kwargs):
        raise ConnectionError("query unavailable")

    gateway.list_instances = failed
    with pytest.raises(PrecheckError, match="Duplicate query failed"):
        provisioner._attempt_domain(preflight, AD1, 1)
    assert gateway.launch_calls == []


def test_direct_engine_sdk_gateway_is_denied_before_any_io(config, state_store):
    from oci_capacity_provisioner.oci_gateway import OciSdkGateway

    gateway = object.__new__(OciSdkGateway)  # do NOT initialise or read OCI config
    provisioner = Provisioner(config=config, gateway=gateway, state_store=state_store)
    with pytest.raises(PrecheckError, match="not authorized"):
        provisioner.run(single_round=True)


def test_expired_budget_after_duplicate_query_prevents_launch(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()
    deadline = RunDeadline(60)
    original = gateway.list_instances

    def lookup(*args, **kwargs):
        result = original(*args, **kwargs)
        deadline.started_at -= 61
        return result

    monkeypatch.setattr(gateway, "list_instances", lookup)
    assert provisioner._attempt_domain(preflight, AD1, 1, deadline) is None
    assert gateway.launch_calls == []


def test_capacity_survey_stops_inside_ad_loop_when_budget_expires(gateway, monkeypatch):
    from oci_capacity_provisioner.capacity import survey_capacity

    deadline = RunDeadline(60)
    calls = []
    original = gateway.get_capacity_report

    def report(**kwargs):
        calls.append(kwargs["availability_domain"])
        deadline.started_at -= 61
        return original(**kwargs)

    monkeypatch.setattr(gateway, "get_capacity_report", report)
    survey = survey_capacity(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1, AD2, AD3],
        shape="VM.Standard.A1.Flex", ocpus=2, memory_gb=12, deadline=deadline,
    )
    assert not survey.supported
    assert calls == [AD1]


def test_empty_or_unknown_preferred_order_keeps_rotation_offset():
    rotation = AvailabilityDomainRotation([AD1, AD2, AD3])
    rotation.advance()
    assert rotation.round_order([]) == [AD2, AD3, AD1]
    assert rotation.round_order(["unknown"]) == [AD2, AD3, AD1]
    assert rotation.round_order([AD3, AD3]) == [AD3, AD2, AD1]


def test_stale_preflight_cannot_repeat_an_accepted_launch(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    stale = provisioner.preflight()
    assert provisioner.run(single_round=True).succeeded
    assert provisioner._attempt_domain(stale, AD2, 2).succeeded
    assert len(gateway.launch_calls) == 1


def test_launch_logs_do_not_include_token_or_public_key_hash(make_provisioner):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    events = []

    class Log:
        def info(self, event, **fields):
            events.append((event, fields))

        warning = info
        error = info

    provisioner.log = Log()
    provisioner.run(single_round=True)
    state = journal_for(provisioner, gateway)
    rendered = repr(events)
    assert state.pending["token"] not in rendered
    assert state.request_identity["ssh_public_key_sha256"] not in rendered
    assert state.instance_id not in rendered


def test_nonrunning_wait_response_cannot_report_success(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    monkeypatch.setattr(
        gateway, "wait_for_running",
        lambda instance_id, **kwargs: gateway.get_instance(instance_id),
    )
    outcome = provisioner.run(single_round=True)
    assert not outcome.succeeded
    assert outcome.error_category == "CREATED_PENDING"
    assert journal_for(provisioner, gateway).pending["status"] == "ACCEPTED"


def test_round_rotation_offset_is_used_without_capacity_preference(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(base_scenario())
    waits = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            provisioner.shutdown.request("two offline rounds complete")
            return True
        return False

    monkeypatch.setattr(ShutdownSignal, "wait", lambda self, seconds: wait(seconds))
    with pytest.raises(ShutdownRequested):
        provisioner.run()
    assert [call.availability_domain for call in gateway.launch_calls] == [
        AD1, AD2, AD3, AD2, AD3, AD1,
    ]


def test_expired_preflight_budget_stops_before_resolution(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    with pytest.raises(PrecheckError, match="budget exhausted"):
        provisioner.preflight(deadline=RunDeadline(0))
    assert gateway.launch_calls == []


def test_preflight_uses_actual_shared_task_guards(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(base_scenario())
    calls = []
    identity = task_guardrails.enforce_task_identity
    usage = task_guardrails.validate_usage_snapshot

    def enforce(actual_gateway, config):
        calls.append("identity")
        return identity(actual_gateway, config)

    def validate(snapshot, config):
        calls.append("usage")
        assert snapshot.complete and snapshot.measured
        assert config.oci.expected_tenancy_id in snapshot.compartment_ids
        assert config.oci.compartment_id in snapshot.compartment_ids
        assert set(snapshot.availability_domains) == {AD1, AD2, AD3}
        return usage(snapshot, config)

    monkeypatch.setattr(task_guardrails, "enforce_task_identity", enforce)
    monkeypatch.setattr(task_guardrails, "validate_usage_snapshot", validate)
    preflight = provisioner.preflight()
    assert calls == ["identity", "usage"]
    assert preflight.guardrail.allowed
    assert gateway.launch_calls == []


def test_every_send_gets_actual_prelaunch_guard_with_full_region_ads(
    make_provisioner, config_document, monkeypatch
):
    config_document["retry"]["availability_domains"] = [AD1, AD2]
    provisioner, gateway = make_provisioner(
        base_scenario(), config=build_config(config_document)
    )
    original_guard = task_guardrails.prelaunch_guard
    original_launch = gateway.launch_instance
    events = []

    def guard(actual_gateway, config, domains, *, expected_image_id):
        state = journal_for(provisioner, gateway)
        assert state.pending["status"] == "PREPARED"
        assert actual_gateway is gateway
        assert set(domains) == {AD1, AD2, AD3}
        assert expected_image_id == state.resolved_image_id
        snapshot = original_guard(
            actual_gateway, config, domains, expected_image_id=expected_image_id
        )
        events.append(("guard", state.pending["availability_domain"]))
        return snapshot

    def launch(request):
        assert events[-1] == ("guard", request.availability_domain)
        events.append(("launch", request.availability_domain))
        return original_launch(request)

    monkeypatch.setattr(task_guardrails, "prelaunch_guard", guard)
    monkeypatch.setattr(gateway, "launch_instance", launch)
    provisioner.run(single_round=True)
    assert events == [
        ("guard", AD1), ("launch", AD1), ("guard", AD2), ("launch", AD2),
    ]


def other_a1_instance():
    return InstanceInfo(
        id="ocid1.instance.oc1.iad.aaaaaaaaquotaotherfixture",
        display_name="another-task", lifecycle_state="RUNNING", availability_domain=AD3,
        shape="VM.Standard.A1.Flex", ocpus=2, memory_in_gbs=12,
    )


def test_quota_changed_after_preflight_blocks_first_send(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()
    assert preflight.guardrail.allowed
    gateway._instances.append(other_a1_instance())

    with pytest.raises(PrecheckError, match="Projected"):
        provisioner._attempt_domain(preflight, AD1, 1)
    assert gateway.launch_calls == []
    state = journal_for(provisioner, gateway)
    assert state.pending["status"] == "NOT_ACCEPTED"
    assert state.terminal_reason == "prelaunch_blocked"


def test_quota_changed_after_rejection_blocks_all_subsequent_sends(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(base_scenario())
    original = gateway.launch_instance

    def reject_and_change_quota(request):
        try:
            return original(request)
        finally:
            gateway._instances.append(other_a1_instance())

    monkeypatch.setattr(gateway, "launch_instance", reject_and_change_quota)
    with pytest.raises(PrecheckError, match="Projected"):
        provisioner.run(single_round=True)
    assert [request.availability_domain for request in gateway.launch_calls] == [AD1]
    state = journal_for(provisioner, gateway)
    assert state.pending_history[0]["status"] == "NOT_ACCEPTED"
    assert state.pending["availability_domain"] == AD2
    assert state.pending["status"] == "NOT_ACCEPTED"
    assert state.terminal_reason == "prelaunch_blocked"


def test_new_volume_in_nonlaunch_ad_blocks_prelaunch(
    make_provisioner, config_document, monkeypatch
):
    config_document["retry"]["availability_domains"] = [AD1]
    provisioner, gateway = make_provisioner(
        base_scenario(), config=build_config(config_document)
    )
    preflight = provisioner.preflight()
    assert preflight.availability_domains == [AD1]
    seen = []
    original = gateway.list_volumes
    item = VolumeUsage(
        id="ocid1.bootvolume.oc1.iad.aaaaaaaaotheradfixture",
        display_name="existing-e2-boot", size_in_gbs=151,
        lifecycle_state="AVAILABLE", kind="boot",
    )

    def volumes(compartment_id, domains):
        seen.append((compartment_id, tuple(domains)))
        # Model a boot volume stored in AD-3 in the configured child
        # compartment. A narrowed AD-1 inventory would incorrectly hide it.
        additional = [item] if compartment_id == EXAMPLE_COMPARTMENT and AD3 in domains else []
        return [*original(compartment_id, domains), *additional]

    monkeypatch.setattr(gateway, "list_volumes", volumes)
    with pytest.raises(PrecheckError, match="storage"):
        provisioner._attempt_domain(preflight, AD1, 1)
    assert (EXAMPLE_COMPARTMENT, (AD1, AD2, AD3)) in seen
    assert all(set(domains) == {AD1, AD2, AD3} for _, domains in seen)
    assert gateway.launch_calls == []
    assert journal_for(provisioner, gateway).pending["status"] == "NOT_ACCEPTED"


@pytest.mark.parametrize("field", ["display_name", "ocpus", "boot_volume_gb"])
def test_changed_pending_config_is_detected_before_target_validation(
    make_provisioner, monkeypatch, field
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    before = journal_for(provisioner, gateway)
    path = provisioner.store.path_for(before.fingerprint)
    original_bytes = path.read_bytes()
    setattr(provisioner.config.instance, field, "changed-task" if field == "display_name" else 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("changed pending must stop before validation/inventory")

    monkeypatch.setattr(task_guardrails, "validate_task_config", forbidden)
    monkeypatch.setattr(task_guardrails, "prelaunch_guard", forbidden)
    with pytest.raises(RequestOutcomeUnknown, match="Configuration changed"):
        provisioner.run(single_round=True)
    assert path.read_bytes() == original_bytes
    assert provisioner.store.load(before.fingerprint).pending == before.pending
    assert len(gateway.launch_calls) == 1


def test_successful_task_recovers_without_requesting_creation_projection(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="success")])
    )
    first = provisioner.run(single_round=True)
    assert first.succeeded
    before = journal_for(provisioner, gateway)
    identity = task_guardrails.enforce_task_identity
    identity_calls = []

    def enforce(actual_gateway, config):
        identity_calls.append(True)
        return identity(actual_gateway, config)

    def forbidden(*args, **kwargs):
        raise AssertionError("known accepted task must not enter a creation projection")

    monkeypatch.setattr(task_guardrails, "enforce_task_identity", enforce)
    monkeypatch.setattr(task_guardrails, "validate_usage_snapshot", forbidden)
    monkeypatch.setattr(task_guardrails, "prelaunch_guard", forbidden)
    monkeypatch.setattr(task_guardrails, "enforce_task_image", forbidden)
    second = provisioner.run(single_round=True)
    after = journal_for(provisioner, gateway)
    assert second.succeeded and second.already_existed
    assert second.instance.id == first.instance.id
    assert identity_calls
    assert after.pending["token"] == before.pending["token"]
    assert after.token_epoch == before.token_epoch
    assert len(gateway.launch_calls) == 1


def test_unknown_recovery_cannot_become_creation_after_guard_integration(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    before = journal_for(provisioner, gateway)

    def forbidden(*args, **kwargs):
        raise AssertionError("UNKNOWN must never enter a creation prelaunch guard")

    monkeypatch.setattr(task_guardrails, "prelaunch_guard", forbidden)
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    after = journal_for(provisioner, gateway)
    assert after.pending == before.pending
    assert after.token_epoch == before.token_epoch
    assert len(gateway.launch_calls) == 1


def test_invalid_target_config_is_rejected_before_public_key_or_gateway_work(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(base_scenario())
    provisioner.config.instance.ocpus = 1

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid target must be refused before work")

    monkeypatch.setattr("oci_capacity_provisioner.provisioner.read_ssh_public_key", forbidden)
    monkeypatch.setattr(gateway, "get_home_region", forbidden)
    with pytest.raises(PrecheckError, match="2 OCPUs"):
        provisioner.run(single_round=True)
    assert gateway.launch_calls == []


def test_pending_identity_failure_retains_unknown_and_prevents_creation(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    with pytest.raises(RequestOutcomeUnknown):
        provisioner.run(single_round=True)
    before = journal_for(provisioner, gateway)

    def identity_failure(*args, **kwargs):
        raise PrecheckError("home region cannot be verified")

    monkeypatch.setattr(task_guardrails, "enforce_task_identity", identity_failure)
    with pytest.raises(RequestOutcomeUnknown, match="gateway identity"):
        provisioner.run(single_round=True)
    after = journal_for(provisioner, gateway)
    assert after.pending == before.pending
    assert len(gateway.launch_calls) == 1


def test_preflight_rejects_an_incomplete_scope_even_with_existing_instance(
    make_provisioner, config, monkeypatch
):
    provisioner, gateway = make_provisioner(base_scenario(instances=[{
        "id": "ocid1.instance.oc1.iad.aaaaaaaaincompletescopefixture",
        "display_name": config.instance.display_name,
        "shape": config.instance.shape, "ocpus": 2, "memory_in_gbs": 12,
        "availability_domain": AD1,
    }]))

    def inaccessible(*args, **kwargs):
        raise PermissionError("synthetic inaccessible compartment inventory")

    monkeypatch.setattr(gateway, "list_compartments", inaccessible)
    with pytest.raises(PrecheckError, match="incomplete or unmeasured"):
        provisioner.preflight()
    assert gateway.launch_calls == []


def test_prelaunch_guard_failure_after_journaling_is_not_an_unknown_launch(
    make_provisioner, monkeypatch
):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()

    def failed(*args, **kwargs):
        state = journal_for(provisioner, gateway)
        assert state.pending["status"] == "PREPARED"
        raise PrecheckError("synthetic prelaunch inventory failed")

    monkeypatch.setattr(task_guardrails, "prelaunch_guard", failed)
    with pytest.raises(PrecheckError, match="prelaunch inventory failed"):
        provisioner._attempt_domain(preflight, AD1, 1)
    saved = journal_for(provisioner, gateway)
    assert saved.pending["status"] == "NOT_ACCEPTED"
    assert not saved.unresolved
    assert saved.terminal_reason == "prelaunch_blocked"
    assert gateway.launch_calls == []


def test_prelaunch_guard_budget_overrun_prevents_send(make_provisioner, monkeypatch):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()
    deadline = RunDeadline(60)
    original_guard = task_guardrails.prelaunch_guard

    def guard(*args, **kwargs):
        snapshot = original_guard(*args, **kwargs)
        deadline.started_at -= 61
        return snapshot

    monkeypatch.setattr(task_guardrails, "prelaunch_guard", guard)
    assert provisioner._attempt_domain(preflight, AD1, 1, deadline) is None
    assert journal_for(provisioner, gateway).pending["status"] == "NOT_ACCEPTED"
    assert gateway.launch_calls == []


def test_nonlaunch_ad_volume_is_counted_during_preflight(
    make_provisioner, config_document, monkeypatch
):
    config_document["retry"]["availability_domains"] = [AD1]
    provisioner, gateway = make_provisioner(
        base_scenario(), config=build_config(config_document)
    )
    item = VolumeUsage(
        id="ocid1.bootvolume.oc1.iad.aaaaaaaapreflightad3fixture",
        display_name="existing-ad3-boot", size_in_gbs=151,
        lifecycle_state="AVAILABLE", kind="boot",
    )
    seen = []

    def volumes(compartment_id, domains):
        seen.append((compartment_id, tuple(domains)))
        return [item] if compartment_id == EXAMPLE_COMPARTMENT and AD3 in domains else []

    monkeypatch.setattr(gateway, "list_volumes", volumes)
    with pytest.raises(GuardrailViolation, match="storage"):
        provisioner.preflight()
    assert (EXAMPLE_COMPARTMENT, (AD1, AD2, AD3)) in seen
    assert gateway.launch_calls == []


def test_selected_child_compartment_is_allowed_with_full_tenancy_inventory(
    make_provisioner
):
    provisioner, gateway = make_provisioner(base_scenario())
    assert provisioner.config.oci.compartment_id != provisioner.config.oci.expected_tenancy_id
    preflight = provisioner.preflight()
    assert preflight.guardrail.allowed
    assert all(
        access_level == "ANY" and subtree is True
        for _, access_level, subtree in gateway.compartment_calls
    )
    assert gateway.launch_calls == []


def test_image_catalog_change_cannot_replace_preflight_pin(make_provisioner):
    provisioner, gateway = make_provisioner(base_scenario())
    preflight = provisioner.preflight()
    original_id = preflight.image.id
    gateway.scenario.image_id = "ocid1.image.oc1.iad.aaaaaaaadifferentimagefixture"
    with pytest.raises(PrecheckError, match="fixed task image"):
        provisioner._attempt_domain(preflight, AD1, 1)
    saved = provisioner.store.load(preflight.state.fingerprint)
    assert saved.resolved_image_id == original_id
    assert saved.pending["identity"]["image_id"] == original_id
    assert saved.pending["status"] == "NOT_ACCEPTED"
    assert gateway.launch_calls == []


def test_unknown_same_name_with_missing_provenance_cannot_be_adopted(
    make_provisioner, config, monkeypatch
):
    provisioner, gateway = make_provisioner(
        base_scenario(attempts=[ScenarioAttempt(result="timeout")])
    )
    original = gateway.list_instances

    def lookup(compartment_id, *, display_name=None):
        if gateway.launch_calls:
            return [InstanceInfo(
                id="ocid1.instance.oc1.iad.aaaaaaaamissingprovenancefixture",
                display_name=config.instance.display_name,
                lifecycle_state="RUNNING", availability_domain=AD1,
                shape=config.instance.shape, ocpus=2, memory_in_gbs=12,
                time_created=datetime.now(UTC),
            )]
        return original(compartment_id, display_name=display_name)

    monkeypatch.setattr(gateway, "list_instances", lookup)
    with pytest.raises(RequestOutcomeUnknown, match="provenance"):
        provisioner.run(single_round=True)
    state = journal_for(provisioner, gateway)
    assert state.pending["status"] == "UNKNOWN"
    assert state.instance_id is None
    assert len(gateway.launch_calls) == 1


def test_legacy_pending_schema_is_not_reset_by_new_fake_configuration(
    make_provisioner, monkeypatch
):
    import json

    provisioner, gateway = make_provisioner(base_scenario())
    path = provisioner.store.path_for("oldpending")
    path.parent.mkdir(parents=True)
    original = json.dumps({
        "schema_version": 1, "fingerprint": "oldpending",
        "last_availability_domain": AD1, "attempts": 1,
    })
    path.write_text(original)

    def forbidden(*args, **kwargs):
        raise AssertionError("legacy journal must block before new fake identity work")

    monkeypatch.setattr(task_guardrails, "enforce_task_identity", forbidden)
    with pytest.raises(StateIntegrityError, match="schema"):
        provisioner.run(single_round=True)
    assert path.read_text() == original
    assert gateway.launch_calls == []
