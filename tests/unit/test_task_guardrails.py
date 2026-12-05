"""Task-specific guards with a standalone, credential-free in-memory gateway."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from oci_capacity_provisioner import doctor, task_guardrails
from oci_capacity_provisioner.constants import A1_FLEX_SHAPE
from oci_capacity_provisioner.errors import PrecheckError
from oci_capacity_provisioner.models import (
    AvailabilityDomain,
    CheckStatus,
    CompartmentInfo,
    InstanceInfo,
    OciSection,
    ProvisionerConfig,
    ResolvedImage,
    VolumeUsage,
)
from oci_capacity_provisioner.oci_gateway import OciGateway
from oci_capacity_provisioner.policies import ResourceUsage
from oci_capacity_provisioner.task_guardrails import (
    enforce_task_identity,
    enforce_task_image,
    prelaunch_guard,
    resolve_region_domains,
    validate_same_name_instances,
    validate_task_config,
    validate_task_image,
    validate_usage_snapshot,
)
from oci_capacity_provisioner.usage import UsageSnapshot, measure_usage

ROOT = "ocid1.tenancy.oc1..aaaaaaaaguardrootfixture"
CHILD = "ocid1.compartment.oc1..aaaaaaaaguardchildfixture"
IMAGE = "ocid1.image.oc1.fixture.aaaaaaaaguardimagefixture"
AD1 = "fixture:REGION-AD-1"
AD2 = "fixture:REGION-AD-2"


class InventoryGateway:
    """Only implements safe reads; no SDK, config loading or launch method."""

    tenancy_id = ROOT
    region = "fixture-home-1"

    def __init__(self) -> None:
        self.home: str | None = self.region
        self.domains = [AD1, AD2, AD1]
        self.compartments = [CompartmentInfo(CHILD, "inactive-child", "INACTIVE")]
        self.instances: dict[str, list[InstanceInfo]] = {}
        self.volumes: dict[tuple[str, str], list[VolumeUsage]] = {}
        self.fail: str | None = None
        self.events: list[tuple] = []
        self.latest: list[InstanceInfo] | None = None
        self.error_message = "synthetic-credential-never-echo"
        self.image = ResolvedImage(
            id=IMAGE,
            display_name="Canonical-Ubuntu-24.04-aarch64-2026.01.01-0",
            operating_system="Canonical Ubuntu",
            operating_system_version="24.04",
            lifecycle_state="AVAILABLE",
            # Synthetic evidence only. No real platform catalog is contacted.
            is_platform_image=True,
        )
        self.compatible: bool | None = True

    def get_home_region(self) -> str | None:
        self.events.append(("home",))
        if self.fail == "home":
            raise RuntimeError(self.error_message)
        return self.home

    def get_tenancy_name(self) -> str:
        return "fixture-tenancy"

    def get_image(self, image_id: str) -> ResolvedImage:
        self.events.append(("image", image_id))
        if self.fail == "image":
            raise RuntimeError(self.error_message)
        return self.image

    def list_images(self, compartment_id: str, **kwargs) -> list[ResolvedImage]:
        self.events.append(("images", compartment_id))
        if self.fail == "image":
            raise RuntimeError(self.error_message)
        return [self.image]

    def image_supports_shape(self, image_id: str, shape: str) -> bool:
        self.events.append(("compatible", image_id, shape))
        if self.fail == "compatible":
            raise RuntimeError(self.error_message)
        return self.compatible  # type: ignore[return-value] - deliberate unknown API value

    def list_availability_domains(self, compartment_id: str) -> list[AvailabilityDomain]:
        self.events.append(("ads", compartment_id))
        if self.fail == "ads":
            raise RuntimeError(self.error_message)
        return [AvailabilityDomain(name, name, ROOT) for name in self.domains]

    def list_compartments(
        self,
        tenancy_id: str,
        *,
        access_level: str,
        compartment_id_in_subtree: bool,
    ) -> list[CompartmentInfo]:
        assert tenancy_id == ROOT
        assert access_level == "ANY"
        assert compartment_id_in_subtree is True
        self.events.append(("compartments", access_level, compartment_id_in_subtree))
        if self.fail == "compartments":
            raise RuntimeError(self.error_message)
        return self.compartments

    def list_instances(
        self, compartment_id: str, *, display_name: str | None = None
    ) -> list[InstanceInfo]:
        self.events.append(("instances", compartment_id, display_name))
        if self.fail == f"instances:{compartment_id}" or (
            display_name is not None and self.fail == "duplicates"
        ):
            raise RuntimeError(self.error_message)
        values = self.instances.get(compartment_id, [])
        if display_name is not None:
            values = self.latest if self.latest is not None else values
            return [item for item in values if item.display_name == display_name]
        return values

    def list_volumes(
        self, compartment_id: str, availability_domains: list[str]
    ) -> list[VolumeUsage]:
        self.events.append(("volumes", compartment_id, tuple(availability_domains)))
        if self.fail == f"volumes:{compartment_id}":
            raise RuntimeError(self.error_message)
        return [
            item
            for ad in availability_domains
            for item in self.volumes.get((compartment_id, ad), [])
        ]


@pytest.fixture
def task_config() -> ProvisionerConfig:
    # These paths are intentionally nonexistent; the guard must never open them.
    return ProvisionerConfig.model_validate(
        {
            "oci": {
                "expected_tenancy_id": ROOT,
                "compartment_id": ROOT,
                "region": "fixture-home-1",
                "config_file": "/nonexistent/dedicated-oci-fixture",
            },
            "instance": {
                "display_name": "fixture-task",
                "ocpus": 2,
                "memory_gb": 12,
                "boot_volume_gb": 50,
            },
            "image": {"image_id": IMAGE},
        }
    )


@pytest.fixture
def inventory() -> InventoryGateway:
    return InventoryGateway()


def as_gateway(inventory: InventoryGateway) -> OciGateway:
    return cast("OciGateway", inventory)


def run_guard(inventory: InventoryGateway, config: ProvisionerConfig) -> UsageSnapshot:
    return prelaunch_guard(as_gateway(inventory), config, [AD1, AD2])


def instance(
    name: str = "fixture-task", *, identifier: str = "aaaaaaaafixtureinstance"
) -> InstanceInfo:
    return InstanceInfo(
        id=f"ocid1.instance.oc1.fixture.{identifier}",
        display_name=name,
        lifecycle_state="RUNNING",
        availability_domain=AD1,
        shape=A1_FLEX_SHAPE,
        ocpus=2,
        memory_in_gbs=12,
    )


def volume(size: float, *, identifier: str = "aaaaaaaafixturevolume") -> VolumeUsage:
    return VolumeUsage(
        id=f"ocid1.bootvolume.oc1.fixture.{identifier}",
        display_name="fixture-e2-boot",
        size_in_gbs=size,
        lifecycle_state="AVAILABLE",
        kind="boot",
    )


def test_legacy_model_parses_but_online_identity_refuses(inventory):
    assert OciSection().expected_tenancy_id == ""
    assert OciSection().config_file == ""
    with pytest.raises(PrecheckError, match="expected_tenancy_id"):
        enforce_task_identity(as_gateway(inventory), ProvisionerConfig())
    assert inventory.events == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("expected_tenancy_id", "", "expected_tenancy_id"),
        ("expected_tenancy_id", "not-a-tenancy", "expected_tenancy_id"),
        ("config_file", "", "config_file"),
        ("compartment_id", "", "selected compartment"),
        ("compartment_id", "ocid1.tenancy.oc1..aaaaaaaawrongfixture", "selected compartment"),
        ("region", "", "explicit region"),
    ],
)
def test_config_errors_precede_all_gateway_calls(
    inventory, task_config, field, value, message
):
    setattr(task_config.oci, field, value)
    with pytest.raises(PrecheckError, match=message):
        run_guard(inventory, task_config)
    assert inventory.events == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("shape", "VM.Standard.E2.1.Micro"), ("ocpus", 1), ("memory_gb", 6), ("boot_volume_gb", 51)],
)
def test_exact_task_spec_is_online_only(inventory, task_config, field, value):
    setattr(task_config.instance, field, value)
    with pytest.raises(PrecheckError, match="2 OCPUs"):
        run_guard(inventory, task_config)
    assert inventory.events == []


def test_guard_reads_no_credential_files(inventory, task_config, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("guard must not read a credential file")

    monkeypatch.setattr(Path, "open", forbidden)
    summary = enforce_task_identity(as_gateway(inventory), task_config)
    assert summary["home_region_verified"]
    assert ROOT not in json.dumps(summary)
    assert task_config.oci.config_file not in json.dumps(summary)


@pytest.mark.parametrize("actual", ["", "ocid1.tenancy.oc1..aaaaaaaawrongfixture"])
def test_actual_tenancy_mismatch_has_no_home_query(inventory, task_config, actual):
    inventory.tenancy_id = actual
    with pytest.raises(PrecheckError, match="does not match"):
        run_guard(inventory, task_config)
    assert inventory.events == []


@pytest.mark.parametrize("home", [None, "", "fixture-not-home-1"])
def test_missing_or_mismatched_home_is_fatal(inventory, task_config, home):
    inventory.home = home
    with pytest.raises(PrecheckError, match="home region"):
        run_guard(inventory, task_config)
    results = doctor.check_identity(as_gateway(inventory), task_config)
    assert any(r.name == "oci.home_region" and r.status is CheckStatus.FAIL for r in results)


def test_home_lookup_failure_is_sanitized(inventory, task_config):
    inventory.fail = "home"
    with pytest.raises(PrecheckError) as caught:
        run_guard(inventory, task_config)
    assert inventory.error_message not in str(caught.value)
    assert caught.value.__cause__ is None
    assert doctor.check_identity(as_gateway(inventory), task_config)[0].status is CheckStatus.FAIL


def test_gateway_region_mismatch_blocks_before_home(inventory, task_config):
    inventory.region = "fixture-other-1"
    with pytest.raises(PrecheckError, match="gateway region"):
        run_guard(inventory, task_config)
    assert inventory.events == []


def test_root_inactive_child_and_all_ads_are_measured_once(inventory, task_config):
    snapshot = run_guard(inventory, task_config)
    assert snapshot.measured and snapshot.complete
    assert snapshot.compartment_ids == [ROOT, CHILD]
    assert snapshot.availability_domains == [AD1, AD2]
    assert ("ads", ROOT) in inventory.events
    assert ("compartments", "ANY", True) in inventory.events
    assert ("volumes", CHILD, (AD1, AD2)) in inventory.events
    rendered = json.dumps(snapshot.redacted_summary())
    assert ROOT not in rendered and CHILD not in rendered


@pytest.mark.parametrize("domains", [[], [AD1], [AD1, AD2, "fixture-unknown"]])
def test_partial_region_domain_input_is_refused(inventory, task_config, domains):
    with pytest.raises(PrecheckError, match="full current"):
        prelaunch_guard(as_gateway(inventory), task_config, domains)


def test_duplicate_domain_input_is_deduplicated(inventory, task_config):
    snapshot = prelaunch_guard(as_gateway(inventory), task_config, [AD1, AD2, AD1])
    assert snapshot.availability_domains == [AD1, AD2]


@pytest.mark.parametrize("domains", [[], [""], ["UNKNOWN_ENUM_VALUE"]])
def test_invalid_discovery_never_measures_storage(inventory, task_config, domains):
    inventory.domains = domains
    with pytest.raises(PrecheckError, match="no valid"):
        run_guard(inventory, task_config)
    assert not any(event[0] == "volumes" for event in inventory.events)


@pytest.mark.parametrize(
    "failure",
    ["compartments", f"instances:{ROOT}", f"instances:{CHILD}", f"volumes:{CHILD}", "ads"],
)
def test_any_scope_or_resource_read_failure_blocks(inventory, task_config, failure):
    inventory.fail = failure
    with pytest.raises(PrecheckError) as caught:
        run_guard(inventory, task_config)
    assert inventory.error_message not in str(caught.value)
    if failure != "ads":
        snapshot = measure_usage(
            as_gateway(inventory), compartment_id=ROOT, availability_domains=[AD1, AD2]
        )
        assert not snapshot.measured and not snapshot.complete
        assert snapshot.redacted_summary()["a1_ocpus"] is None


def test_legacy_accessible_gateway_is_not_silently_accepted(inventory, task_config, monkeypatch):
    monkeypatch.setattr(inventory, "list_compartments", lambda tenancy_id: [])
    with pytest.raises(PrecheckError, match="incomplete"):
        run_guard(inventory, task_config)


def test_complete_false_is_refused_even_if_totals_are_measured(
    inventory, task_config, monkeypatch
):
    snapshot = UsageSnapshot(
        ResourceUsage(0, 0, 0, 0, 0),
        [],
        [],
        [ROOT],
        complete=False,
        availability_domains=[AD1, AD2],
    )
    monkeypatch.setattr(task_guardrails, "measure_usage", lambda *_args, **_kwargs: snapshot)
    with pytest.raises(PrecheckError, match="incomplete"):
        run_guard(inventory, task_config)


def test_each_call_refreshes_usage_and_detects_new_other_a1(inventory, task_config):
    run_guard(inventory, task_config)
    inventory.instances[CHILD] = [instance("someone-else")]
    with pytest.raises(PrecheckError, match="Projected"):
        run_guard(inventory, task_config)
    assert inventory.events.count(("compartments", "ANY", True)) == 2


def test_e2_compute_is_ignored_but_e2_boot_volume_counts(inventory, task_config):
    inventory.instances[CHILD] = [
        replace(instance("e2"), shape="VM.Standard.E2.1.Micro", ocpus=1, memory_in_gbs=1)
    ]
    inventory.volumes[(CHILD, AD2)] = [volume(150)]
    snapshot = run_guard(inventory, task_config)
    assert snapshot.usage.ocpus == 0 and snapshot.usage.storage_gb == 150
    inventory.volumes[(CHILD, AD2)] = [volume(151)]
    with pytest.raises(PrecheckError, match="storage"):
        run_guard(inventory, task_config)


def test_identical_root_child_resources_are_deduplicated(inventory, task_config):
    item = volume(100)
    inventory.volumes[(ROOT, AD1)] = [item]
    inventory.volumes[(CHILD, AD2)] = [item]
    assert run_guard(inventory, task_config).usage.storage_gb == 100


@pytest.mark.parametrize("size", [0, -1, float("nan"), float("inf")])
def test_unknown_live_volume_size_is_not_zero(inventory, task_config, size):
    inventory.volumes[(CHILD, AD1)] = [volume(size)]
    with pytest.raises(PrecheckError, match="unmeasured"):
        run_guard(inventory, task_config)


@pytest.mark.parametrize(
    ("field", "value"),
    [("ocpus", 0), ("memory_in_gbs", 0), ("ocpus", float("nan")), ("memory_in_gbs", -1)],
)
def test_unknown_live_a1_size_is_not_zero(inventory, task_config, field, value):
    inventory.instances[CHILD] = [replace(instance("other"), **{field: value})]
    with pytest.raises(PrecheckError, match="unmeasured"):
        run_guard(inventory, task_config)


def test_changed_resource_during_sweep_is_not_last_write_wins(inventory, task_config):
    inventory.volumes[(ROOT, AD1)] = [volume(100)]
    inventory.volumes[(CHILD, AD1)] = [volume(101)]
    with pytest.raises(PrecheckError, match="unmeasured"):
        run_guard(inventory, task_config)


@pytest.mark.parametrize("state", ["RUNNING", "STOPPED", "PROVISIONING", "UNRECOGNIZED"])
def test_same_name_matching_spec_is_not_ownership(inventory, task_config, state):
    inventory.instances[ROOT] = [replace(instance(), lifecycle_state=state)]
    with pytest.raises(PrecheckError, match="do not prove task identity"):
        run_guard(inventory, task_config)


@pytest.mark.parametrize(
    ("field", "value"),
    [("shape", "VM.Standard.E2.1.Micro"), ("ocpus", 0), ("memory_in_gbs", 0), ("memory_in_gbs", 6)],
)
def test_same_name_wrong_or_missing_spec_refused(task_config, field, value):
    with pytest.raises(PrecheckError, match="CPU/RAM"):
        validate_same_name_instances([replace(instance(), **{field: value})], task_config)


def test_multiple_same_names_never_select_first(inventory, task_config):
    inventory.instances[ROOT] = [
        instance(),
        instance(identifier="aaaaaaaafixturesecond"),
    ]
    with pytest.raises(PrecheckError, match="Multiple"):
        run_guard(inventory, task_config)


def test_new_duplicate_from_final_lookup_blocks(inventory, task_config):
    inventory.latest = [instance()]
    with pytest.raises(PrecheckError, match="do not prove"):
        run_guard(inventory, task_config)


def test_failed_final_duplicate_lookup_is_not_empty(inventory, task_config):
    inventory.fail = "duplicates"
    with pytest.raises(PrecheckError, match="same-name instance lookup"):
        run_guard(inventory, task_config)


def test_same_id_changed_at_final_lookup_blocks(inventory, task_config):
    inventory.instances[ROOT] = [instance()]
    inventory.latest = [replace(instance(), lifecycle_state="STOPPED")]
    with pytest.raises(PrecheckError, match="changed during"):
        run_guard(inventory, task_config)


def test_terminated_same_name_does_not_block(inventory, task_config):
    inventory.instances[ROOT] = [replace(instance(), lifecycle_state="TERMINATED")]
    assert run_guard(inventory, task_config).usage.instance_count == 0


def test_doctor_launch_subset_still_counts_ad2_storage(inventory, task_config):
    task_config.retry.availability_domains = [AD1]
    inventory.volumes[(CHILD, AD2)] = [volume(151)]
    ad_results, launch_domains = doctor.check_availability_domains(
        as_gateway(inventory), task_config
    )
    assert launch_domains == [AD1] and ad_results[0].status is CheckStatus.PASS
    results = doctor.check_allowance(as_gateway(inventory), task_config, launch_domains)
    assert any(r.name == "allowance.projection" and r.status is CheckStatus.FAIL for r in results)
    assert ("volumes", CHILD, (AD1, AD2)) in inventory.events


def test_doctor_same_name_does_not_skip_projection(inventory, task_config):
    inventory.instances[ROOT] = [instance()]
    results = doctor.check_allowance(as_gateway(inventory), task_config, [AD1, AD2])
    assert any(r.name == "duplicate.instance" and r.status is CheckStatus.FAIL for r in results)
    assert any(r.name == "allowance.projection" and r.status is CheckStatus.FAIL for r in results)
    assert not any(
        r.name == "allowance.projection" and r.status is CheckStatus.SKIP for r in results
    )


def test_offline_doctor_does_not_require_task_identity(monkeypatch):
    monkeypatch.setattr(doctor, "check_runtime", lambda: [])
    monkeypatch.setattr(doctor, "validate_static", lambda config: [])
    report = doctor.run_doctor(ProvisionerConfig(), None)
    assert report.ok
    assert report.results[0].status is CheckStatus.SKIP


def test_validate_task_config_summary_does_not_expose_paths(task_config):
    rendered = json.dumps(validate_task_config(task_config))
    assert ROOT not in rendered
    assert task_config.oci.config_file not in rendered


def test_resolve_domains_always_queries_root(inventory):
    assert resolve_region_domains(as_gateway(inventory)) == [AD1, AD2]
    assert inventory.events == [("ads", ROOT)]


def test_empty_compartment_children_still_measures_root(inventory, task_config):
    inventory.compartments = []
    snapshot = run_guard(inventory, task_config)
    assert snapshot.compartment_ids == [ROOT]
    assert snapshot.measured and snapshot.complete


def test_accessible_mode_cannot_produce_a_trusted_total(inventory, monkeypatch):
    monkeypatch.setattr(inventory, "list_compartments", lambda tenancy_id: [])
    snapshot = measure_usage(
        as_gateway(inventory),
        compartment_id=ROOT,
        availability_domains=[AD1, AD2],
        require_full_scope=False,
    )
    assert not snapshot.measured and not snapshot.complete


@pytest.mark.parametrize(
    ("compartments", "domains"),
    [([CHILD], [AD1, AD2]), ([ROOT], [])],
)
def test_guard_checks_scope_evidence_even_when_marked_complete(
    inventory, task_config, monkeypatch, compartments, domains
):
    snapshot = UsageSnapshot(
        ResourceUsage(0, 0, 0, 0, 0),
        [],
        [],
        compartments,
        availability_domains=domains,
    )
    monkeypatch.setattr(task_guardrails, "measure_usage", lambda *_args, **_kwargs: snapshot)
    with pytest.raises(PrecheckError, match=r"omitted|regional AD scope"):
        run_guard(inventory, task_config)


def test_malformed_inventory_is_a_sanitized_precheck_error(inventory, task_config):
    inventory.compartments = [object()]  # type: ignore[list-item] - malformed gateway response
    with pytest.raises(PrecheckError, match=r"incomplete|unmeasured"):
        run_guard(inventory, task_config)


def test_doctor_missing_online_fields_stops_before_any_gateway_read(inventory, monkeypatch):
    monkeypatch.setattr(doctor, "check_runtime", lambda: [])
    monkeypatch.setattr(doctor, "validate_static", lambda config: [])
    report = doctor.run_doctor(ProvisionerConfig(), as_gateway(inventory))
    assert not report.ok
    assert inventory.events == []


def test_selected_child_is_allowed_with_whole_tenancy_inventory(inventory, task_config):
    task_config.oci.compartment_id = CHILD
    snapshot = run_guard(inventory, task_config)
    assert snapshot.compartment_ids == [ROOT, CHILD]
    assert ("instances", CHILD, task_config.instance.display_name) in inventory.events
    assert ("volumes", ROOT, (AD1, AD2)) in inventory.events


def test_selected_child_not_enumerated_is_not_appended(inventory, task_config):
    task_config.oci.compartment_id = "ocid1.compartment.oc1..aaaaaaaamissingfixture"
    with pytest.raises(PrecheckError, match="incomplete"):
        run_guard(inventory, task_config)
    snapshot = measure_usage(
        as_gateway(inventory),
        compartment_id=task_config.oci.compartment_id,
        availability_domains=[AD1, AD2],
    )
    assert task_config.oci.compartment_id not in snapshot.compartment_ids
    assert not snapshot.measured and not snapshot.complete


def test_selected_target_cannot_be_hidden_by_complete_flag(task_config):
    task_config.oci.compartment_id = CHILD
    snapshot = UsageSnapshot(
        ResourceUsage(0, 0, 0, 0, 0),
        [],
        [],
        [ROOT],
        availability_domains=[AD1, AD2],
    )
    with pytest.raises(PrecheckError, match="selected target"):
        validate_usage_snapshot(snapshot, task_config)


@pytest.mark.parametrize("shape", ["", "UNKNOWN_ENUM_VALUE", "UNKNOWN", "None"])
def test_unknown_sdk_shape_never_means_zero_a1(inventory, task_config, shape):
    inventory.instances[CHILD] = [replace(instance("other"), shape=shape)]
    with pytest.raises(PrecheckError, match="unmeasured"):
        run_guard(inventory, task_config)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_non_a1_invalid_specs_are_not_trusted(inventory, task_config, value):
    inventory.instances[CHILD] = [
        replace(instance("e2"), shape="VM.Standard.E2.1.Micro", ocpus=value)
    ]
    with pytest.raises(PrecheckError, match="unmeasured"):
        run_guard(inventory, task_config)


def test_prelaunch_requires_fixed_image_not_discovery(inventory, task_config):
    task_config.image.image_id = ""
    with pytest.raises(PrecheckError, match="fixed resolved"):
        run_guard(inventory, task_config)
    assert not any(event[0] == "images" for event in inventory.events)


def test_discovery_returns_id_for_caller_to_bind(inventory, task_config):
    task_config.image.image_id = ""
    selected = enforce_task_image(as_gateway(inventory), task_config)
    assert selected.id == IMAGE
    assert task_config.image.image_id == "", "guard must not mutate the configuration"
    snapshot = prelaunch_guard(
        as_gateway(inventory), task_config, [AD1, AD2], expected_image_id=selected.id
    )
    assert snapshot.measured


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("display_name", "Canonical-Ubuntu-24.04-Minimal-aarch64-2026.01.01-0"),
        ("display_name", "Custom-Ubuntu-24.04-aarch64-2026.01.01-0"),
        ("display_name", "Canonical-Ubuntu-24.04-2026.01.01-0"),
        ("display_name", "Canonical-Ubuntu-24.04-x86_64-2026.01.01-0"),
        ("operating_system_version", "22.04"),
        ("operating_system", "Oracle Linux"),
        ("lifecycle_state", None),
        ("lifecycle_state", "UNKNOWN_ENUM_VALUE"),
        ("is_platform_image", None),
        ("is_platform_image", False),
    ],
)
def test_task_image_unknown_or_nonstandard_evidence_fails(inventory, task_config, field, value):
    inventory.image = replace(inventory.image, **{field: value})
    with pytest.raises(PrecheckError):
        run_guard(inventory, task_config)
    checks, image = doctor.check_image(as_gateway(inventory), task_config)
    assert image is None and checks[0].status is CheckStatus.FAIL


def test_official_looking_name_is_not_provenance(inventory, task_config):
    inventory.image = replace(inventory.image, is_platform_image=None, compartment_id=None)
    with pytest.raises(PrecheckError, match="provenance"):
        validate_task_image(inventory.image, task_config)


def test_fixed_image_id_mismatch_fails(inventory, task_config):
    inventory.image = replace(inventory.image, id="ocid1.image.oc1.fixture.aaaaaaaachanged")
    with pytest.raises(PrecheckError, match="fixed task image"):
        run_guard(inventory, task_config)


def test_config_and_durable_image_pin_must_agree(inventory, task_config):
    with pytest.raises(PrecheckError, match="Configured image differs"):
        enforce_task_image(
            as_gateway(inventory),
            task_config,
            expected_image_id="ocid1.image.oc1.fixture.aaaaaaaadifferent",
        )
    assert inventory.events == []


@pytest.mark.parametrize("failure", ["image", "compatible"])
def test_image_read_failure_is_sanitized(inventory, task_config, failure):
    inventory.fail = failure
    with pytest.raises(PrecheckError) as caught:
        run_guard(inventory, task_config)
    assert inventory.error_message not in str(caught.value)


@pytest.mark.parametrize("compatible", [False, None])
def test_unknown_image_compatibility_is_not_success(inventory, task_config, compatible):
    inventory.compatible = compatible
    with pytest.raises(PrecheckError):
        run_guard(inventory, task_config)


def test_image_summary_masks_fixed_id(inventory, task_config):
    summary = validate_task_image(inventory.image, task_config)
    assert summary["platform_provenance_verified"]
    assert not summary["a1_compatibility_verified"], "pure validator does not perform API reads"
    assert IMAGE not in json.dumps(summary)


def test_instance_provenance_defaults_are_unknown():
    value = instance()
    assert all(
        getattr(value, field) is None
        for field in (
            "image_id", "compartment_id", "subnet_id", "boot_volume_gb",
            "assign_public_ip", "ssh_public_key_sha256",
        )
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True, "0"])
def test_invalid_usage_totals_are_not_a_valid_projection(task_config, value):
    snapshot = UsageSnapshot(
        ResourceUsage(value, 0, 0, 0, 0),
        [],
        [],
        [ROOT],
        availability_domains=[AD1, AD2],
    )
    with pytest.raises(PrecheckError, match="invalid resource totals"):
        validate_usage_snapshot(snapshot, task_config)


def test_synthetic_arm64_alias_name_is_accepted(inventory, task_config):
    inventory.image = replace(
        inventory.image, display_name="Canonical-Ubuntu-24.04-arm64-2026.01.01-0"
    )
    assert run_guard(inventory, task_config).measured


def test_unknown_sdk_image_name_is_rejected_as_precheck(inventory, task_config):
    inventory.image = replace(inventory.image, display_name=None)
    with pytest.raises(PrecheckError):
        run_guard(inventory, task_config)
