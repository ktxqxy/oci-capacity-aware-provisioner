"""Environment diagnosis."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from oci_capacity_provisioner import doctor
from oci_capacity_provisioner.config import build_config
from oci_capacity_provisioner.doctor import run_doctor
from oci_capacity_provisioner.models import CheckResult, CheckStatus
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario
from tests.conftest import AD1, AD2, AD3, EXAMPLE_COMPARTMENT, EXAMPLE_IMAGE, EXAMPLE_SUBNET

FAKE_TENANCY = "ocid1.tenancy.oc1..aaaaaaaaexampletenancy"


@pytest.fixture
def config_document(config_document: dict) -> dict:
    """Module-local online fixture; never load or alter a real OCI profile."""
    document = deepcopy(config_document)
    document["oci"]["expected_tenancy_id"] = FAKE_TENANCY
    document["oci"]["config_file"] = "/nonexistent/doctor-dedicated-oci-fixture"
    document["image"]["image_id"] = EXAMPLE_IMAGE
    return document


@pytest.fixture(autouse=True)
def _synthetic_runtime_and_platform_evidence(monkeypatch):
    """Supply explicit fake platform evidence, not a production gateway default."""
    monkeypatch.setattr(
        doctor,
        "check_runtime",
        lambda: [
            CheckResult("python.version", CheckStatus.PASS, "synthetic Python 3.12+"),
            CheckResult("oci.sdk", CheckStatus.PASS, "synthetic SDK availability"),
        ],
    )
    original_get_image = FakeOciGateway.get_image
    original_list_images = FakeOciGateway.list_images

    def get_image(self, image_id):
        return replace(
            original_get_image(self, image_id),
            lifecycle_state="AVAILABLE",
            is_platform_image=True,
        )

    def list_images(self, compartment_id, **kwargs):
        return [
            replace(image, lifecycle_state="AVAILABLE", is_platform_image=True)
            for image in original_list_images(self, compartment_id, **kwargs)
        ]

    monkeypatch.setattr(FakeOciGateway, "get_image", get_image)
    monkeypatch.setattr(FakeOciGateway, "list_images", list_images)


def result_for(report, name: str):
    return next((r for r in report.results if r.name == name), None)


def scenario_with(**overrides: Any) -> Scenario:
    defaults: dict[str, Any] = {
        "compartment_id": EXAMPLE_COMPARTMENT,
        "subnet_id": EXAMPLE_SUBNET,
        "availability_domains": [AD1, AD2, AD3],
    }
    defaults.update(overrides)
    return Scenario(**defaults)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_healthy_environment_passes(config):
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    assert report.ok, [r for r in report.failures]
    assert result_for(report, "oci.authentication").status is CheckStatus.PASS
    assert result_for(report, "compute.shape").status is CheckStatus.PASS
    assert result_for(report, "image.resolution").status is CheckStatus.PASS
    assert report.resolved_image is not None
    assert report.availability_domains == [AD1, AD2, AD3]
    assert report.region_availability_domains == [AD1, AD2, AD3]
    assert result_for(report, "image.provenance").status is CheckStatus.PASS


def test_offline_mode_skips_network_checks(config):
    report = run_doctor(config, None)
    assert result_for(report, "oci.online").status is CheckStatus.SKIP
    assert result_for(report, "oci.authentication") is None
    assert report.ok


def test_python_and_sdk_are_reported(config):
    report = run_doctor(config, None)
    assert result_for(report, "python.version").status is CheckStatus.PASS
    assert result_for(report, "oci.sdk").status is CheckStatus.PASS


# ---------------------------------------------------------------------------
# Network problems
# ---------------------------------------------------------------------------


def test_private_subnet_with_public_ip_requested_fails(config):
    """The most common first-run mistake, caught before any launch."""
    gateway = FakeOciGateway(scenario_with(subnet_prohibits_public_ip=True))
    report = run_doctor(config, gateway)
    check = result_for(report, "network.public_ip")
    assert check.status is CheckStatus.FAIL
    assert "private" in check.detail
    assert not report.ok


def test_private_subnet_is_fine_when_no_public_ip_is_wanted(config_document: dict):
    config_document["instance"]["assign_public_ip"] = False
    gateway = FakeOciGateway(scenario_with(subnet_prohibits_public_ip=True))
    report = run_doctor(build_config(config_document), gateway)
    assert result_for(report, "network.public_ip").status is CheckStatus.SKIP
    assert report.ok


def test_missing_internet_route_is_a_warning_not_a_failure(config):
    """The launch would still succeed; only reachability suffers."""
    gateway = FakeOciGateway(scenario_with(has_internet_route=False))
    report = run_doctor(config, gateway)
    assert result_for(report, "network.internet_route").status is CheckStatus.WARN
    assert report.ok


def test_unreadable_subnet_fails(config):
    gateway = FakeOciGateway(scenario_with())

    def boom(_subnet_id):
        raise RuntimeError("NotAuthorizedOrNotFound")

    gateway.get_subnet = boom  # type: ignore[method-assign]
    report = run_doctor(config, gateway)
    assert result_for(report, "network.subnet").status is CheckStatus.FAIL


# ---------------------------------------------------------------------------
# Identity problems
# ---------------------------------------------------------------------------


def test_authentication_failure_short_circuits_the_rest(config):
    gateway = FakeOciGateway(scenario_with())

    def boom():
        raise RuntimeError("NotAuthenticated")

    gateway.get_tenancy_name = boom  # type: ignore[method-assign]
    report = run_doctor(config, gateway)
    assert result_for(report, "oci.authentication").status is CheckStatus.FAIL
    assert result_for(report, "oci.online").status is CheckStatus.SKIP
    assert result_for(report, "network.subnet") is None
    assert not report.ok


# ---------------------------------------------------------------------------
# Availability domains
# ---------------------------------------------------------------------------


def test_configured_domain_absent_from_the_region_fails(config_document: dict):
    config_document["retry"]["availability_domains"] = ["Uocm:EU-FRANKFURT-1-AD-1"]
    report = run_doctor(build_config(config_document), FakeOciGateway(scenario_with()))
    check = result_for(report, "oci.availability_domains")
    assert check.status is CheckStatus.FAIL
    assert "Uocm:US-ASHBURN-AD-1" in check.remedy


def test_region_with_no_domains_fails(config):
    report = run_doctor(config, FakeOciGateway(scenario_with(availability_domains=[])))
    assert result_for(report, "oci.availability_domains").status is CheckStatus.FAIL


# ---------------------------------------------------------------------------
# Allowance
# ---------------------------------------------------------------------------


def test_exhausted_allowance_fails(config):
    gateway = FakeOciGateway(
        scenario_with(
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
            ]
        )
    )
    report = run_doctor(config, gateway)
    projection = [r for r in report.results if r.name == "allowance.projection"]
    assert any(r.status is CheckStatus.FAIL for r in projection)
    assert not report.ok


def test_unmeasurable_usage_fails_closed(config):
    gateway = FakeOciGateway(scenario_with())

    def boom(*_args, **_kwargs):
        raise RuntimeError("permission denied")

    gateway.list_instances = boom  # type: ignore[method-assign]
    report = run_doctor(config, gateway)
    assert result_for(report, "allowance.measurement").status is CheckStatus.FAIL
    assert not report.ok


def test_existing_same_named_instance_fails_without_identity_proof(config):
    """Name/specification alone cannot identify a safe no-op."""
    gateway = FakeOciGateway(
        scenario_with(
            instances=[
                {
                    "id": "ocid1.instance.oc1.iad.aaaaaaaamine",
                    "display_name": config.instance.display_name,
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": "VM.Standard.A1.Flex",
                    "ocpus": 2,
                    "memory_in_gbs": 12,
                }
            ]
        )
    )
    report = run_doctor(config, gateway)
    assert result_for(report, "duplicate.instance").status is CheckStatus.FAIL
    # Even matching names/specification cannot bypass the additional-launch projection.
    assert result_for(report, "allowance.projection").status is CheckStatus.FAIL
    assert not report.ok


# ---------------------------------------------------------------------------
# Local runtime state
# ---------------------------------------------------------------------------


def test_free_lock_passes(config):
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    assert result_for(report, "runtime.lock").status is CheckStatus.PASS


def test_our_own_lock_is_not_a_conflict(config, tmp_path, monkeypatch):
    """`launch` takes the lock before diagnosing, so seeing it is expected."""
    from oci_capacity_provisioner.locking import RunLock

    monkeypatch.setenv("OCI_CAPACITY_STATE_DIR", str(tmp_path / "lockdir"))
    lock = RunLock(display_name=config.instance.display_name)
    lock.acquire()
    try:
        report = run_doctor(config, FakeOciGateway(scenario_with()))
        assert result_for(report, "runtime.lock").status is CheckStatus.PASS
        assert report.ok
    finally:
        lock.release()


def test_a_lock_held_by_another_live_process_fails(config, tmp_path, monkeypatch):
    """A different PID running its recorded command means a real conflict."""
    import json
    import os
    import platform

    from oci_capacity_provisioner.locking import RunLock, process_command
    from oci_capacity_provisioner.state import utc_now

    monkeypatch.setenv("OCI_CAPACITY_STATE_DIR", str(tmp_path / "lockdir"))
    lock = RunLock(display_name=config.instance.display_name)
    lock.directory.mkdir(parents=True, exist_ok=True)
    # Point at the parent process: alive, real command line, not us.
    other_pid = os.getppid()
    lock.meta_path.write_text(
        json.dumps(
            {
                "pid": other_pid,
                "hostname": platform.node(),
                "started_at": utc_now().isoformat(),
                "command": process_command(other_pid) or "other-process",
                "display_name": config.instance.display_name,
            }
        ),
        encoding="utf-8",
    )
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    assert result_for(report, "runtime.lock").status is CheckStatus.FAIL
    assert not report.ok


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario_kwargs",
    [
        {"subnet_prohibits_public_ip": True},
        {"availability_domains": []},
        {"has_internet_route": False},
    ],
)
def test_every_problem_carries_a_remedy(config, scenario_kwargs: dict):
    report = run_doctor(config, FakeOciGateway(scenario_with(**scenario_kwargs)))
    for result in report.results:
        if result.status is CheckStatus.FAIL:
            assert result.remedy, f"{result.name} failed with no remedy"


def test_ocids_are_masked_in_output(config):
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    rendered = " ".join(f"{r.detail} {r.remedy or ''}" for r in report.results)
    assert EXAMPLE_SUBNET not in rendered
    assert EXAMPLE_COMPARTMENT not in rendered


def test_internet_gateway_in_another_compartment_is_not_a_false_alarm(config):
    """A VCN in a shared network compartment is a very common OCI layout.

    ListInternetGateways is compartment-scoped, so searching only the instance
    compartment reported a correctly-routed subnet as having no gateway.
    """
    gateway = FakeOciGateway(scenario_with())
    seen: list[str] = []
    original = gateway.check_internet_route

    def spy(subnet, compartment_id):
        seen.append(subnet.compartment_id)
        return original(subnet, compartment_id)

    gateway.check_internet_route = spy  # type: ignore[method-assign]
    run_doctor(config, gateway)
    assert seen, "the route check never ran"
    assert seen[0], "the subnet's own compartment must be available to the check"


def test_unlistable_gateways_are_reported_as_unconfirmed_not_absent(config):
    """'Cannot tell' must never be rendered as 'definitely broken'."""
    from oci_capacity_provisioner.models import InternetRouteStatus

    gateway = FakeOciGateway(scenario_with())
    gateway.check_internet_route = lambda subnet, compartment_id: InternetRouteStatus(  # type: ignore[method-assign]
        None, "No enabled internet gateway was visible in the compartments checked."
    )
    report = run_doctor(config, gateway)
    check = result_for(report, "network.internet_route")
    assert check.status is CheckStatus.WARN
    assert report.ok, "an unconfirmable route must not block the launch"


@pytest.mark.parametrize("field", ["expected_tenancy_id", "config_file"])
def test_missing_identity_fields_deny_online_before_gateway_reads(config, field, monkeypatch):
    gateway = FakeOciGateway(scenario_with())
    setattr(config.oci, field, "")

    def forbidden():
        raise AssertionError("identity gate must fail before the gateway read")

    monkeypatch.setattr(gateway, "get_home_region", forbidden)
    report = run_doctor(config, gateway)
    assert not report.ok
    assert result_for(report, "oci.task_identity").status is CheckStatus.FAIL
    assert result_for(report, "oci.online").status is CheckStatus.SKIP
    assert result_for(report, "network.subnet") is None


@pytest.mark.parametrize("field", ["expected_tenancy_id", "config_file"])
def test_missing_online_identity_fields_do_not_reject_offline(config, field):
    setattr(config.oci, field, "")
    report = run_doctor(config, None)
    assert report.ok
    assert result_for(report, "oci.online").status is CheckStatus.SKIP


@pytest.mark.parametrize("home", [None, "", "eu-frankfurt-1", "UNKNOWN_ENUM_VALUE"])
def test_home_region_unknown_or_mismatch_is_failure(config, home, monkeypatch):
    gateway = FakeOciGateway(scenario_with())
    monkeypatch.setattr(gateway, "get_home_region", lambda: home)
    report = run_doctor(config, gateway)
    assert not report.ok
    assert result_for(report, "oci.home_region").status is CheckStatus.FAIL
    assert result_for(report, "network.subnet") is None


def test_failed_home_lookup_is_not_warning(config, monkeypatch):
    gateway = FakeOciGateway(scenario_with())

    def denied():
        raise RuntimeError("synthetic-sensitive-message")

    monkeypatch.setattr(gateway, "get_home_region", denied)
    report = run_doctor(config, gateway)
    assert result_for(report, "oci.home_region").status is CheckStatus.FAIL
    assert "synthetic-sensitive-message" not in result_for(report, "oci.home_region").detail


def test_compartment_enumeration_failure_is_not_green(config, monkeypatch):
    gateway = FakeOciGateway(scenario_with())

    def denied(*_args, **_kwargs):
        raise RuntimeError("fixture permission denied")

    monkeypatch.setattr(gateway, "list_compartments", denied)
    report = run_doctor(config, gateway)
    assert not report.ok
    assert result_for(report, "allowance.scope").status is CheckStatus.FAIL
    assert result_for(report, "allowance.projection") is None


def test_child_resource_read_failure_is_not_green(config, monkeypatch):
    gateway = FakeOciGateway(scenario_with())
    original = gateway.list_instances

    def denied(target, **kwargs):
        if target == EXAMPLE_COMPARTMENT:
            raise RuntimeError("fixture child permission denied")
        return original(target, **kwargs)

    monkeypatch.setattr(gateway, "list_instances", denied)
    report = run_doctor(config, gateway)
    assert not report.ok
    assert result_for(report, "allowance.measurement").status is CheckStatus.FAIL


def test_unenumerated_selected_child_is_not_green(config):
    config.oci.compartment_id = "ocid1.compartment.oc1..aaaaaaaamissingfixture"
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    assert not report.ok
    assert result_for(report, "allowance.scope").status is CheckStatus.FAIL


def test_doctor_uses_all_region_ads_with_launch_subset(config, monkeypatch):
    config.retry.availability_domains = [AD1]
    gateway = FakeOciGateway(scenario_with())
    seen = []

    def volumes(target, domains):
        seen.append((target, tuple(domains)))
        return []

    monkeypatch.setattr(gateway, "list_volumes", volumes)
    report = run_doctor(config, gateway)
    assert report.ok
    assert report.availability_domains == [AD1]
    assert report.region_availability_domains == [AD1, AD2, AD3]
    assert (EXAMPLE_COMPARTMENT, (AD1, AD2, AD3)) in seen
    assert (FAKE_TENANCY, (AD1, AD2, AD3)) in seen


def test_unknown_image_provenance_is_failure(config, monkeypatch):
    gateway = FakeOciGateway(scenario_with())
    original = gateway.get_image
    monkeypatch.setattr(
        gateway, "get_image", lambda image_id: replace(original(image_id), is_platform_image=None)
    )
    report = run_doctor(config, gateway)
    assert not report.ok
    assert result_for(report, "image.resolution").status is CheckStatus.FAIL
    assert report.resolved_image is None


def test_future_image_limitations_are_visible(config):
    report = run_doctor(config, FakeOciGateway(scenario_with()))
    assert result_for(report, "image.future_validation").status is CheckStatus.WARN
    assert "fixed OCID" in result_for(report, "image.future_validation").remedy
