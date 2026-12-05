"""Capacity report handling and tenancy usage measurement."""

from __future__ import annotations

import pytest

from oci_capacity_provisioner.capacity import order_domains, survey_capacity
from oci_capacity_provisioner.constants import A1_FLEX_SHAPE
from oci_capacity_provisioner.models import (
    CapacityObservation,
    CapacityStatus,
    InstanceInfo,
)
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario
from oci_capacity_provisioner.usage import find_duplicates, lookup_duplicates, measure_usage
from tests.conftest import AD1, AD2, AD3, EXAMPLE_COMPARTMENT


def survey(gateway: FakeOciGateway, domains: list[str]):
    return survey_capacity(
        gateway,
        compartment_id=EXAMPLE_COMPARTMENT,
        availability_domains=domains,
        shape=A1_FLEX_SHAPE,
        ocpus=2.0,
        memory_gb=12.0,
    )


# ---------------------------------------------------------------------------
# Capacity report
# ---------------------------------------------------------------------------


def test_survey_reports_available_domains():
    gateway = FakeOciGateway(Scenario(capacity_available_in=[AD2]))
    result = survey(gateway, [AD1, AD2, AD3])
    assert result.supported
    assert result.available_domains == [AD2]
    assert set(result.unavailable_domains) == {AD1, AD3}


def test_missing_permission_downgrades_to_a_warning():
    """The report needs its own IAM permission; lacking it must not be fatal."""
    gateway = FakeOciGateway(Scenario(capacity_report_supported=False))
    result = survey(gateway, [AD1, AD2])
    assert not result.supported
    assert result.warning
    assert "Continuing without it" in result.warning


def test_unknown_availability_status_becomes_unknown():
    """The SDK maps unrecognised enum values to 'UNKNOWN_ENUM_VALUE'."""
    gateway = FakeOciGateway(Scenario())

    def odd_report(**_kwargs):
        return CapacityObservation(
            availability_domain=AD1, status=CapacityStatus.UNKNOWN, detail="UNKNOWN_ENUM_VALUE"
        )

    gateway.get_capacity_report = odd_report  # type: ignore[method-assign]
    result = survey(gateway, [AD1])
    assert result.observations[0].status is CapacityStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_available_domains_are_tried_first():
    gateway = FakeOciGateway(Scenario(capacity_available_in=[AD3]))
    ordered = order_domains([AD1, AD2, AD3], survey(gateway, [AD1, AD2, AD3]))
    assert ordered[0] == AD3


def test_ordering_never_drops_a_domain():
    """The report reorders work; it must never let the tool skip an attempt."""
    gateway = FakeOciGateway(Scenario(capacity_available_in=[]))
    ordered = order_domains([AD1, AD2, AD3], survey(gateway, [AD1, AD2, AD3]))
    assert sorted(ordered) == sorted([AD1, AD2, AD3])


def test_ordering_is_a_noop_without_a_survey():
    assert order_domains([AD1, AD2], None) == [AD1, AD2]


def test_ordering_is_a_noop_when_the_report_is_unsupported():
    gateway = FakeOciGateway(Scenario(capacity_report_supported=False))
    assert order_domains([AD1, AD2], survey(gateway, [AD1, AD2])) == [AD1, AD2]


# ---------------------------------------------------------------------------
# Usage measurement
# ---------------------------------------------------------------------------


def test_measure_totals_instances_and_volumes():
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            instances=[
                {
                    "id": "ocid1.instance.oc1.iad.a",
                    "display_name": "one",
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": A1_FLEX_SHAPE,
                    "ocpus": 1,
                    "memory_in_gbs": 6,
                }
            ],
            volumes=[{"id": "ocid1.bootvolume.oc1.iad.a", "size_in_gbs": 50, "kind": "boot"}],
        )
    )
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert snapshot.measured
    assert snapshot.usage.ocpus == 1
    assert snapshot.usage.storage_gb == 50


def test_no_availability_domains_fails_closed():
    """Boot volumes are listed per AD, so an empty list means an undercount."""
    gateway = FakeOciGateway(Scenario())
    snapshot = measure_usage(gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[])
    assert not snapshot.measured
    assert snapshot.usage.unmeasured_reason is not None
    assert "availability domains" in snapshot.usage.unmeasured_reason


def test_instance_listing_failure_fails_closed():
    gateway = FakeOciGateway(Scenario())

    def boom(*_args, **_kwargs):
        raise RuntimeError("NotAuthorizedOrNotFound")

    gateway.list_instances = boom  # type: ignore[method-assign]
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert not snapshot.measured
    assert snapshot.usage.unmeasured_reason is not None
    assert "list instances" in snapshot.usage.unmeasured_reason


def test_volume_listing_failure_fails_closed():
    gateway = FakeOciGateway(Scenario())

    def boom(*_args, **_kwargs):
        raise RuntimeError("NotAuthorizedOrNotFound")

    gateway.list_volumes = boom  # type: ignore[method-assign]
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert not snapshot.measured
    assert snapshot.usage.unmeasured_reason is not None
    assert "list volumes" in snapshot.usage.unmeasured_reason


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------


def instance(name: str, state: str) -> InstanceInfo:
    return InstanceInfo(
        id=f"ocid1.instance.oc1.iad.{name}",
        display_name=name,
        lifecycle_state=state,
        availability_domain=AD1,
        shape=A1_FLEX_SHAPE,
        ocpus=1,
        memory_in_gbs=6,
    )


@pytest.mark.parametrize("state", ["RUNNING", "PROVISIONING", "STOPPED", "TERMINATING"])
def test_live_instances_are_duplicates(state: str):
    assert find_duplicates([instance("demo", state)], "demo")


def test_terminated_instances_are_not_duplicates():
    assert find_duplicates([instance("demo", "TERMINATED")], "demo") == []


def test_other_names_are_not_duplicates():
    assert find_duplicates([instance("other", "RUNNING")], "demo") == []


def test_lookup_uses_the_server_side_name_filter():
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            instances=[
                {
                    "id": "ocid1.instance.oc1.iad.a",
                    "display_name": "demo",
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": A1_FLEX_SHAPE,
                    "ocpus": 1,
                    "memory_in_gbs": 6,
                },
                {
                    "id": "ocid1.instance.oc1.iad.b",
                    "display_name": "unrelated",
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": A1_FLEX_SHAPE,
                    "ocpus": 1,
                    "memory_in_gbs": 6,
                },
            ],
        )
    )
    found = lookup_duplicates(gateway, compartment_id=EXAMPLE_COMPARTMENT, display_name="demo")
    assert [item.display_name for item in found] == ["demo"]


# ---------------------------------------------------------------------------
# Measurement scope: the allowance is tenancy-wide, not per-compartment
# ---------------------------------------------------------------------------


def scenario_with_instance_in(compartment_id: str, tenancy_id: str) -> Scenario:
    return Scenario(
        tenancy_id=tenancy_id,
        compartment_id=compartment_id,
        instances=[
            {
                "id": "ocid1.instance.oc1.iad.aaaaaaaaelsewhere",
                "display_name": "somebody-elses-a1",
                "lifecycle_state": "RUNNING",
                "availability_domain": AD1,
                "shape": A1_FLEX_SHAPE,
                "ocpus": 2,
                "memory_in_gbs": 12,
            }
        ],
    )


def test_usage_sweeps_every_enumerated_compartment():
    """An A1 instance in another compartment still consumes the allowance.

    Measuring only the configured compartment would report zero usage and let a
    launch through that takes the tenancy over the Always Free ceiling.
    """
    tenancy = "ocid1.tenancy.oc1..aaaaaaaaexampletenancy"
    other = "ocid1.compartment.oc1..aaaaaaaaexamplecompartment"
    gateway = FakeOciGateway(scenario_with_instance_in(other, tenancy))

    # Select the empty root while the instance is in the enumerated child.
    # A child missing from enumeration must not be silently appended as trusted.
    empty = tenancy
    snapshot = measure_usage(gateway, compartment_id=empty, availability_domains=[AD1])

    assert snapshot.measured
    assert snapshot.complete
    assert snapshot.usage.ocpus == 2, "usage from another compartment was not counted"
    assert other in snapshot.compartment_ids


def test_usage_is_deduplicated_across_compartments():
    """The root and a child compartment can both return the same resource."""
    tenancy = "ocid1.tenancy.oc1..aaaaaaaaexampletenancy"
    gateway = FakeOciGateway(scenario_with_instance_in(EXAMPLE_COMPARTMENT, tenancy))
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    # The fake reports the instance for both the root and the child.
    assert snapshot.usage.instance_count == 1
    assert snapshot.usage.ocpus == 2


def test_scope_is_reported_incomplete_when_compartments_cannot_be_listed():
    """A restricted user must be told the totals may undercount, not misled."""
    gateway = FakeOciGateway(Scenario(compartment_id=EXAMPLE_COMPARTMENT))

    def boom(_tenancy_id, **_kwargs):
        raise RuntimeError("NotAuthorizedOrNotFound")

    gateway.list_compartments = boom  # type: ignore[method-assign]
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert not snapshot.measured, "a restricted sweep cannot authorize a tenancy-wide projection"
    assert not snapshot.complete
    assert snapshot.incomplete_reason is not None
    assert "not counted" in snapshot.incomplete_reason
    assert snapshot.compartment_ids == [EXAMPLE_COMPARTMENT]


def test_failure_in_the_configured_compartment_still_fails_closed():
    """Degrading on other compartments must not weaken the primary guarantee."""
    gateway = FakeOciGateway(Scenario(compartment_id=EXAMPLE_COMPARTMENT))
    original = gateway.list_instances

    def selective(compartment_id, *, display_name=None):
        if compartment_id == EXAMPLE_COMPARTMENT:
            raise RuntimeError("NotAuthorizedOrNotFound")
        return original(compartment_id, display_name=display_name)

    gateway.list_instances = selective  # type: ignore[method-assign]
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert not snapshot.measured
    assert snapshot.usage.unmeasured_reason is not None
    assert "list instances" in snapshot.usage.unmeasured_reason


def test_failure_in_another_compartment_fails_closed():
    gateway = FakeOciGateway(Scenario(compartment_id=EXAMPLE_COMPARTMENT))
    original = gateway.list_instances

    def selective(compartment_id, *, display_name=None):
        if compartment_id != EXAMPLE_COMPARTMENT:
            raise RuntimeError("NotAuthorizedOrNotFound")
        return original(compartment_id, display_name=display_name)

    gateway.list_instances = selective  # type: ignore[method-assign]
    snapshot = measure_usage(
        gateway, compartment_id=EXAMPLE_COMPARTMENT, availability_domains=[AD1]
    )
    assert not snapshot.measured
    assert not snapshot.complete
    assert snapshot.incomplete_reason is not None
    assert "instances in" in snapshot.incomplete_reason


def test_duplicate_lookup_stays_scoped_to_the_configured_compartment():
    """Duplicate detection is about this tool's own instance, created here."""
    gateway = FakeOciGateway(
        Scenario(
            compartment_id=EXAMPLE_COMPARTMENT,
            instances=[
                {
                    "id": "ocid1.instance.oc1.iad.aaaaaaaamine",
                    "display_name": "demo",
                    "lifecycle_state": "RUNNING",
                    "availability_domain": AD1,
                    "shape": A1_FLEX_SHAPE,
                    "ocpus": 1,
                    "memory_in_gbs": 6,
                }
            ],
        )
    )
    assert lookup_duplicates(gateway, compartment_id=EXAMPLE_COMPARTMENT, display_name="demo")
    assert not lookup_duplicates(
        gateway, compartment_id="ocid1.compartment.oc1..aaaaaaaaexampleother", display_name="demo"
    )
