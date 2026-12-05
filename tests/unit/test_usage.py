"""Fail-closed usage scope and SDK unknown projections; no SDK is imported."""

from __future__ import annotations

from dataclasses import replace
from math import inf, nan

import pytest

from oci_capacity_provisioner.models import CompartmentInfo
from oci_capacity_provisioner.usage import known_compute_shape, measure_usage
from tests.unit.test_task_guardrails import (
    AD1,
    AD2,
    CHILD,
    ROOT,
    InventoryGateway,
    as_gateway,
    instance,
    volume,
)


@pytest.fixture
def inventory() -> InventoryGateway:
    return InventoryGateway()


def measure(inventory: InventoryGateway, target: str = CHILD):
    return measure_usage(
        as_gateway(inventory),
        compartment_id=target,
        availability_domains=[AD1, AD2, AD1],
    )


def test_selected_child_does_not_narrow_the_tenancy_sweep(inventory):
    inventory.instances[ROOT] = [replace(instance("other"), ocpus=1, memory_in_gbs=6)]
    snapshot = measure(inventory)
    assert snapshot.measured and snapshot.complete
    assert snapshot.usage.ocpus == 1
    assert snapshot.compartment_ids == [ROOT, CHILD]
    assert ("volumes", ROOT, (AD1, AD2)) in inventory.events
    assert ("volumes", CHILD, (AD1, AD2)) in inventory.events


def test_compartment_and_ad_scope_are_deduplicated(inventory):
    inventory.compartments = [
        CompartmentInfo(ROOT, "root", "ACTIVE"),
        CompartmentInfo(CHILD, "child", "INACTIVE"),
        CompartmentInfo(CHILD, "child", "INACTIVE"),
    ]
    snapshot = measure(inventory)
    assert snapshot.compartment_ids == [ROOT, CHILD]
    assert snapshot.availability_domains == [AD1, AD2]
    assert inventory.events.count(("instances", CHILD, None)) == 1


def test_unenumerated_selected_target_cannot_be_trusted(inventory):
    target = "ocid1.compartment.oc1..aaaaaaaamissingchild"
    snapshot = measure(inventory, target)
    assert not snapshot.complete and not snapshot.measured
    assert target not in snapshot.compartment_ids
    assert "absent" in snapshot.incomplete_reason


@pytest.mark.parametrize(
    "failure",
    [
        "compartments", f"instances:{ROOT}", f"instances:{CHILD}",
        f"volumes:{ROOT}", f"volumes:{CHILD}",
    ],
)
def test_permission_failure_anywhere_invalidates_the_total(inventory, failure):
    inventory.fail = failure
    snapshot = measure(inventory)
    assert not snapshot.complete and not snapshot.measured
    assert snapshot.incomplete_reason
    summary = snapshot.redacted_summary()
    assert summary["a1_ocpus"] is None
    assert summary["storage_gb"] is None
    assert inventory.error_message not in summary["incomplete_reason"]


@pytest.mark.parametrize(
    "shape", [None, "", "UNKNOWN_ENUM_VALUE", "VM.UNKNOWN_ENUM_VALUE", "UNKNOWN", "other"]
)
def test_unknown_sdk_shape_is_not_known_non_a1(inventory, shape):
    inventory.instances[CHILD] = [replace(instance("unknown"), shape=shape)]
    assert not measure(inventory).measured
    assert not known_compute_shape(shape)


@pytest.mark.parametrize("size", [None, 0, -1, nan, inf, -inf, True, "2"])
def test_unknown_or_invalid_a1_allocation_is_not_zero(inventory, size):
    inventory.instances[CHILD] = [replace(instance("unknown"), ocpus=size)]
    snapshot = measure(inventory)
    assert not snapshot.measured
    assert snapshot.usage.unmeasured_reason


@pytest.mark.parametrize("size", [None, 0, -1, nan, inf, True])
def test_unknown_boot_volume_size_is_not_zero(inventory, size):
    inventory.volumes[(CHILD, AD2)] = [replace(volume(50), size_in_gbs=size)]
    assert not measure(inventory).measured


def test_non_a1_allocation_does_not_count_but_its_storage_does(inventory):
    inventory.instances[CHILD] = [
        replace(instance("e2"), shape="VM.Standard.E2.1.Micro", ocpus=0.125, memory_in_gbs=1)
    ]
    inventory.volumes[(CHILD, AD2)] = [volume(50)]
    snapshot = measure(inventory)
    assert snapshot.measured
    assert snapshot.usage.ocpus == 0 and snapshot.usage.instance_count == 0
    assert snapshot.usage.storage_gb == 50


def test_only_terminated_resources_release_allocations(inventory):
    inventory.instances[CHILD] = [
        replace(instance("unknown-state"), lifecycle_state="UNKNOWN_ENUM_VALUE"),
    ]
    inventory.volumes[(CHILD, AD2)] = [
        replace(volume(50), lifecycle_state="UNKNOWN_ENUM_VALUE"),
    ]
    snapshot = measure(inventory)
    assert snapshot.measured
    assert snapshot.usage.ocpus == 2 and snapshot.usage.storage_gb == 50
    inventory.instances[CHILD] = [
        replace(instance("gone"), lifecycle_state="TERMINATED", ocpus=nan),
    ]
    inventory.volumes[(CHILD, AD2)] = [
        replace(volume(50), lifecycle_state="TERMINATED", size_in_gbs=nan),
    ]
    snapshot = measure(inventory)
    assert snapshot.measured and snapshot.usage.ocpus == 0 and snapshot.usage.storage_gb == 0


def test_finite_inputs_with_overflowing_total_are_unmeasured(inventory):
    inventory.instances[CHILD] = [
        replace(instance("huge"), ocpus=1e308),
        replace(instance("huge2", identifier="aaaaaaaasecondhuge"), ocpus=1e308),
    ]
    snapshot = measure(inventory)
    assert not snapshot.measured and not snapshot.complete
    assert "non-finite" in snapshot.incomplete_reason


def test_unknown_compartment_identity_is_not_an_empty_inventory(inventory):
    inventory.compartments = [
        CompartmentInfo("UNKNOWN_ENUM_VALUE", "unknown", "UNKNOWN_ENUM_VALUE")
    ]
    snapshot = measure(inventory)
    assert not snapshot.measured and not snapshot.complete


def test_other_tenancy_root_in_enumeration_is_not_trusted(inventory):
    inventory.compartments = [
        CompartmentInfo("ocid1.tenancy.oc1..aaaaaaaawrongtenancy", "wrong-root", "ACTIVE")
    ]
    snapshot = measure(inventory)
    assert not snapshot.measured and not snapshot.complete


@pytest.mark.parametrize("domains", [[], [""], ["UNKNOWN_ENUM_VALUE"], [" "], [" padded "]])
def test_invalid_ad_scope_fails_before_resource_queries(inventory, domains):
    snapshot = measure_usage(
        as_gateway(inventory), compartment_id=CHILD, availability_domains=domains
    )
    assert not snapshot.measured and not snapshot.complete
    assert inventory.events == []
