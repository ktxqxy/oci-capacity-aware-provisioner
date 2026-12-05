"""Offline-only gateway boundary, pagination and provenance contracts."""

from __future__ import annotations

import ast
import builtins
import hashlib
import math
import sys
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from oci_capacity_provisioner import cli, oci_gateway
from oci_capacity_provisioner.constants import A1_FLEX_SHAPE, ENV_FAKE_SCENARIO
from oci_capacity_provisioner.errors import OciCallError, PrecheckError
from oci_capacity_provisioner.models import InstanceInfo, LaunchRequest
from oci_capacity_provisioner.oci_gateway import OciGateway, OciSdkGateway, _as_float, build_gateway
from oci_capacity_provisioner.testing import FakeOciGateway, Scenario, fake_gateway
from oci_capacity_provisioner.testing.fake_gateway import FakeServiceError, ScenarioAttempt
from tests.conftest import EXAMPLE_COMPARTMENT, EXAMPLE_IMAGE, EXAMPLE_SUBNET, EXAMPLE_TENANCY


@pytest.fixture
def sdk_tripwires(monkeypatch):
    """Trap imports/config reads with a synthetic SDK, never import real OCI."""
    from_file = Mock(side_effect=AssertionError("credential config read is forbidden"))
    validate_config = Mock(side_effect=AssertionError("SDK config validation is forbidden"))
    monkeypatch.setitem(
        sys.modules,
        "oci",
        SimpleNamespace(
            config=SimpleNamespace(from_file=from_file, validate_config=validate_config)
        ),
    )
    original_import = builtins.__import__
    imports: list[str] = []

    def guarded_import(name, *args, **kwargs):
        if name == "oci" or name.startswith("oci."):
            imports.append(name)
            raise AssertionError("OCI SDK import is forbidden")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    return imports, from_file, validate_config


@pytest.mark.parametrize("entrypoint", [OciSdkGateway, build_gateway])
@pytest.mark.parametrize("config_file", [None, "", "/offline-only/private/oci/fake-config"])
def test_phase_ab_denies_before_sdk_import_or_config_reads(
    entrypoint, config_file, sdk_tripwires, monkeypatch
):
    read_text = Mock(side_effect=AssertionError("file reads are forbidden"))
    open_file = Mock(side_effect=AssertionError("file opens are forbidden"))
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(builtins, "open", open_file)
    # None of these legacy/test-looking switches is an online authorization.
    for name in (
        "OCI_CAPACITY_ALLOW_ONLINE", "OCI_ALLOW_ONLINE",
        "OCI_CAPACITY_RUN_INTEGRATION", "OCI_CAPACITY_RUN_MUTATION",
    ):
        monkeypatch.setenv(name, "1")
    with pytest.raises(PrecheckError, match="Phase A\\+B"):
        entrypoint(profile="DEFAULT", region="us-ashburn-1", config_file=config_file)
    imports, from_file, validate_config = sdk_tripwires
    assert imports == []
    from_file.assert_not_called()
    validate_config.assert_not_called()
    read_text.assert_not_called()
    open_file.assert_not_called()


def test_cli_denies_before_real_builder_with_explicit_config(config, sdk_tripwires, monkeypatch):
    builder = Mock(side_effect=AssertionError("real builder must not be invoked"))
    monkeypatch.setattr(cli, "build_gateway", builder)
    with pytest.raises(PrecheckError, match="Phase A\\+B"):
        cli._make_gateway(config)
    builder.assert_not_called()
    imports, from_file, validate_config = sdk_tripwires
    assert imports == []
    from_file.assert_not_called()
    validate_config.assert_not_called()


def test_fake_seam_and_errors_work_with_sdk_import_forbidden(config, sdk_tripwires, monkeypatch):
    from oci_capacity_provisioner import testing

    scenario = Scenario()
    monkeypatch.setenv(ENV_FAKE_SCENARIO, "/offline-only/fake-scenario.json")
    monkeypatch.setattr(testing, "load_scenario", lambda _path: scenario)
    gateway = cli._make_gateway(config)
    assert isinstance(gateway, FakeOciGateway)
    assert isinstance(gateway, OciGateway)
    error = fake_gateway.make_service_error(404, "NotFound", "synthetic error")
    assert isinstance(error, FakeServiceError)
    assert error.status == 404
    imports, from_file, validate_config = sdk_tripwires
    assert imports == []
    from_file.assert_not_called()
    validate_config.assert_not_called()


def test_constructor_and_cli_call_the_unconditional_deny_helper():
    gateway_tree = ast.parse(Path(oci_gateway.__file__).read_text(encoding="utf-8"))
    helper = next(
        node for node in gateway_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "deny_online"
    )
    assert isinstance(helper.returns, ast.Constant)
    assert helper.returns.value is None
    assert not helper.args.posonlyargs and not helper.args.args and not helper.args.kwonlyargs
    assert helper.args.vararg is None and helper.args.kwarg is None
    # Only a docstring and an unconditional raise: no branch or allow-online
    # switch can hide behind a type-checkable helper call.
    assert len(helper.body) == 2
    assert isinstance(helper.body[0], ast.Expr)
    assert isinstance(helper.body[0].value, ast.Constant)
    assert isinstance(helper.body[0].value.value, str)
    denial = helper.body[1]
    assert isinstance(denial, ast.Raise)
    assert isinstance(denial.exc, ast.Call)
    assert isinstance(denial.exc.func, ast.Name)
    assert denial.exc.func.id == "PrecheckError"

    sdk_class = next(
        node for node in gateway_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OciSdkGateway"
    )
    constructor = next(
        node for node in sdk_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    cli_tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    maker = next(
        node for node in cli_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_make_gateway"
    )
    for statement in (constructor.body[0], maker.body[-2]):
        assert isinstance(statement, ast.Expr)
        assert isinstance(statement.value, ast.Call)
        assert isinstance(statement.value.func, ast.Name)
        assert statement.value.func.id == "deny_online"
        assert not statement.value.args and not statement.value.keywords
    assert isinstance(constructor.body[1], ast.Import)
    assert [alias.name for alias in constructor.body[1].names] == ["oci"]
    assert isinstance(maker.body[-1], ast.Return)
    assert isinstance(maker.body[-1].value, ast.Call)
    assert isinstance(maker.body[-1].value.func, ast.Name)
    assert maker.body[-1].value.func.id == "build_gateway"
    assert cli.deny_online is oci_gateway.deny_online


def test_explicit_config_path_is_plumbed_at_every_cli_real_build():
    # The real branch is deliberately unreachable in A+B. Check its plumbing
    # structurally rather than weakening either deny gate to exercise it.
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_gateway"
    ]
    assert len(calls) == 2
    for call in calls:
        value = next(keyword.value for keyword in call.keywords if keyword.arg == "config_file")
        assert ast.unparse(value) == "config.oci.config_file"
    source = Path(oci_gateway.__file__).read_text(encoding="utf-8")
    assert "DEFAULT_LOCATION" not in source


def test_fixture_keeps_child_compartment_and_dedicated_fake_path(config, tmp_path):
    assert config.oci.expected_tenancy_id == EXAMPLE_TENANCY
    assert config.oci.compartment_id == EXAMPLE_COMPARTMENT
    assert config.oci.compartment_id != config.oci.expected_tenancy_id
    assert Path(config.oci.config_file) == tmp_path / "private" / "oci" / "fake-config"
    assert not Path(config.oci.config_file).exists()


def test_compartments_paginate_any_subtree_without_active_filter():
    # Bypass construction ONLY for a completely mocked translation test. No
    # credential or SDK object is available, and no authorization gate changes.
    gateway = object.__new__(OciSdkGateway)
    compartments = [
        SimpleNamespace(id="child-active", name="active", lifecycle_state="ACTIVE", description=""),
        SimpleNamespace(
            id="child-deleted", name="deleted", lifecycle_state="DELETED", description=""
        ),
    ]
    paginate = Mock(return_value=SimpleNamespace(data=compartments))
    list_compartments = Mock()
    gateway._oci = SimpleNamespace(pagination=SimpleNamespace(list_call_get_all_results=paginate))
    gateway._identity = SimpleNamespace(
        list_compartments=list_compartments,
        get_tenancy=Mock(return_value=SimpleNamespace(data=SimpleNamespace(
            id=EXAMPLE_TENANCY, name="fake", description="",
        ))),
    )
    result = gateway.list_compartments(EXAMPLE_TENANCY)
    paginate.assert_called_once_with(
        list_compartments, EXAMPLE_TENANCY,
        access_level="ANY", compartment_id_in_subtree=True,
    )
    assert [item.lifecycle_state for item in result] == ["ACTIVE", "ACTIVE", "DELETED"]
    assert result[0].id == EXAMPLE_TENANCY
    assert "lifecycle_state" not in paginate.call_args.kwargs
    gateway.list_compartments(
        EXAMPLE_TENANCY, access_level="ACCESSIBLE", compartment_id_in_subtree=False
    )
    assert paginate.call_args.kwargs == {
        "access_level": "ACCESSIBLE", "compartment_id_in_subtree": False,
    }


def test_fake_accepts_and_records_compartment_scope_keywords(gateway):
    result = gateway.list_compartments(
        EXAMPLE_TENANCY, access_level="ANY", compartment_id_in_subtree=True
    )
    assert {item.id for item in result} == {EXAMPLE_TENANCY, EXAMPLE_COMPARTMENT}
    assert gateway.compartment_calls == [(EXAMPLE_TENANCY, "ANY", True)]


@pytest.mark.parametrize("value", [None, "", "unknown", object(), False, True])
def test_unknown_numeric_fields_do_not_become_zero(value):
    assert math.isnan(_as_float(value))


def test_known_numeric_fields_are_not_replaced():
    assert _as_float(0) == 0.0
    assert _as_float("2.5") == 2.5


def test_sdk_missing_shape_and_volume_sizes_stay_unknown():
    gateway = object.__new__(OciSdkGateway)
    instance = SimpleNamespace(
        id="fake-instance", display_name="fake", lifecycle_state="RUNNING",
        availability_domain="fake-ad", shape=A1_FLEX_SHAPE,
    )
    projected = gateway._instance_from_sdk(instance)
    assert math.isnan(projected.ocpus)
    assert math.isnan(projected.memory_in_gbs)
    volume = SimpleNamespace(id="fake-volume", display_name="fake", lifecycle_state="AVAILABLE")
    gateway._blockstorage = SimpleNamespace(list_boot_volumes=Mock(), list_volumes=Mock())
    gateway._oci = SimpleNamespace(pagination=SimpleNamespace(
        list_call_get_all_results=Mock(return_value=SimpleNamespace(data=[volume]))
    ))
    volumes = gateway.list_volumes(EXAMPLE_COMPARTMENT, ["fake-ad"])
    assert {item.kind for item in volumes} == {"boot", "block"}
    assert all(math.isnan(item.size_in_gbs) for item in volumes)


def test_sdk_projects_observed_provenance_not_request_defaults():
    keys = "ssh-ed25519 synthetic-public-key comment"
    instance = SimpleNamespace(
        id="fake-instance", display_name="fake", lifecycle_state="RUNNING",
        availability_domain="fake-ad", shape=A1_FLEX_SHAPE,
        compartment_id=EXAMPLE_COMPARTMENT,
        shape_config=SimpleNamespace(ocpus=2, memory_in_gbs=12),
        # Requested source size is deliberately different from observed storage.
        source_details=SimpleNamespace(image_id=EXAMPLE_IMAGE, boot_volume_size_in_gbs=200),
        metadata={"ssh_authorized_keys": keys},
    )
    gateway = object.__new__(OciSdkGateway)
    gateway._compute = SimpleNamespace(
        get_instance=Mock(return_value=SimpleNamespace(data=instance)),
        list_boot_volume_attachments=Mock(),
        list_instances=Mock(),
    )
    attachment = SimpleNamespace(lifecycle_state="ATTACHED", boot_volume_id="fake-boot-id")
    boot = SimpleNamespace(size_in_gbs=50, image_id=EXAMPLE_IMAGE)
    gateway._blockstorage = SimpleNamespace(
        get_boot_volume=Mock(return_value=SimpleNamespace(data=boot))
    )

    def paginate(call, *args, **kwargs):
        data = [attachment] if call is gateway._compute.list_boot_volume_attachments else [instance]
        return SimpleNamespace(data=data)

    gateway._oci = SimpleNamespace(pagination=SimpleNamespace(
        list_call_get_all_results=Mock(side_effect=paginate)
    ))
    gateway.get_primary_vnic = Mock(return_value=SimpleNamespace(
        subnet_id=EXAMPLE_SUBNET, public_ip="203.0.113.42",
    ))
    result = gateway.get_instance(instance.id)
    assert gateway._instance_from_sdk(instance).boot_volume_gb is None
    assert isinstance(result, InstanceInfo)
    assert result.compartment_id == EXAMPLE_COMPARTMENT
    assert result.image_id == EXAMPLE_IMAGE
    assert result.boot_volume_gb == 50
    assert result.subnet_id == EXAMPLE_SUBNET
    assert result.assign_public_ip is True
    assert result.ssh_public_key_sha256 == hashlib.sha256(
        keys.encode("utf-8", errors="strict")
    ).hexdigest()
    gateway._blockstorage.get_boot_volume.assert_called_once_with("fake-boot-id")
    assert gateway.list_instances(EXAMPLE_COMPARTMENT) == [result]
    assert gateway.list_instances(EXAMPLE_COMPARTMENT, display_name="fake") == [result]
    boot.size_in_gbs = None
    assert math.isnan(gateway.get_instance(instance.id).boot_volume_gb)
    boot.image_id = "ocid1.image.oc1.iad.synthetic-contradiction"
    with pytest.raises(OciCallError, match="image identities disagree"):
        gateway.get_instance(instance.id)
    instance.source_details = None
    instance.metadata = {}
    gateway._oci.pagination.list_call_get_all_results.side_effect = None
    gateway._oci.pagination.list_call_get_all_results.return_value = SimpleNamespace(data=[])
    gateway.get_primary_vnic.return_value = None
    unknown = gateway.get_instance(instance.id)
    for name in (
        "image_id", "boot_volume_gb", "subnet_id", "assign_public_ip", "ssh_public_key_sha256",
    ):
        assert getattr(unknown, name) is None


def test_fake_launch_wait_and_reload_preserve_full_identity(scenario, tmp_path):
    scenario.persist_path = str(tmp_path / "fake-scenario.json")
    scenario.attempts = [ScenarioAttempt(result="success")]
    gateway = FakeOciGateway(scenario)
    request = LaunchRequest(
        display_name="test-a1", availability_domain=scenario.availability_domains[0],
        compartment_id=EXAMPLE_COMPARTMENT, subnet_id=EXAMPLE_SUBNET, image_id=EXAMPLE_IMAGE,
        shape=A1_FLEX_SHAPE, ocpus=2, memory_gb=12, boot_volume_gb=50,
        assign_public_ip=False, ssh_authorized_keys="synthetic-public-key",
        idempotency_token="fake-token",
    )
    launched = gateway.launch_instance(request)
    running = gateway.wait_for_running(launched.id)
    reloaded = FakeOciGateway(fake_gateway.load_scenario(scenario.persist_path))
    restored = reloaded.get_instance(launched.id)
    assert isinstance(restored, InstanceInfo)
    assert restored == running
    for item in fields(launched):
        if item.name != "lifecycle_state":
            assert getattr(launched, item.name) == getattr(restored, item.name)
    assert restored.compartment_id == request.compartment_id
    assert restored.image_id == request.image_id
    assert restored.subnet_id == request.subnet_id
    assert restored.boot_volume_gb == request.boot_volume_gb
    assert restored.assign_public_ip is False
    assert restored.ssh_public_key_sha256 == hashlib.sha256(
        request.ssh_authorized_keys.encode("utf-8", errors="strict")
    ).hexdigest()
    assert reloaded.get_primary_vnic(EXAMPLE_COMPARTMENT, restored.id).public_ip is None


def test_fake_legacy_payload_does_not_invent_identity_or_creation_time():
    instance = FakeOciGateway._instance_from_payload({"id": "fake-id", "display_name": "name-only"})
    assert instance.time_created is None
    assert math.isnan(instance.ocpus)
    assert math.isnan(instance.memory_in_gbs)
    for name in (
        "compartment_id", "image_id", "subnet_id", "boot_volume_gb",
        "assign_public_ip", "ssh_public_key_sha256",
    ):
        assert getattr(instance, name) is None


def test_fake_preserves_scripted_creation_time():
    created_at = datetime(2026, 12, 5, tzinfo=UTC)
    instance = FakeOciGateway._instance_from_payload({
        "id": "fake-id", "display_name": "old",
        "time_created": created_at.isoformat(), "ocpus": 2, "memory_in_gbs": 12,
    })
    assert instance.time_created == created_at


def test_real_image_projection_cannot_infer_platform_provenance():
    image = SimpleNamespace(
        id=EXAMPLE_IMAGE, display_name="Canonical-Ubuntu-24.04-aarch64-2025.01.20-0",
        operating_system="Canonical Ubuntu", operating_system_version="24.04",
        compartment_id=None, lifecycle_state="AVAILABLE",
        is_platform_image=True,  # Not an authoritative OCI Image SDK field.
    )
    projected = OciSdkGateway._image_from_sdk(image)
    assert projected.lifecycle_state == "AVAILABLE"
    assert projected.compartment_id is None
    assert projected.is_platform_image is None


def test_fake_image_catalog_evidence_is_explicit_and_not_name_derived(gateway):
    image = gateway.get_image(EXAMPLE_IMAGE)
    assert image.is_platform_image is True
    assert image.lifecycle_state == "AVAILABLE"
    gateway.scenario.image_is_platform_image = None
    unverified = gateway.get_image(EXAMPLE_IMAGE)
    assert unverified.display_name == image.display_name
    assert unverified.is_platform_image is None
    with pytest.raises(FakeServiceError):
        gateway.get_image("ocid1.image.oc1.iad.unknown-synthetic-image")
