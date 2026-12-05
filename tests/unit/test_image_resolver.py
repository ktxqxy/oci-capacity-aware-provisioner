"""Boot image selection and verification."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from oci_capacity_provisioner.constants import A1_FLEX_SHAPE
from oci_capacity_provisioner.errors import PrecheckError
from oci_capacity_provisioner.image_resolver import (
    is_windows,
    looks_aarch64,
    resolve_image,
    select_latest,
    verify_pinned_image,
)
from oci_capacity_provisioner.models import ImageSection, ResolvedImage
from oci_capacity_provisioner.testing import FakeOciGateway
from oci_capacity_provisioner.testing.fake_gateway import make_service_error
from tests.conftest import EXAMPLE_COMPARTMENT

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def image(name: str, *, age_days: int = 0, os_name: str = "Canonical Ubuntu") -> ResolvedImage:
    return ResolvedImage(
        id=f"ocid1.image.oc1.iad.aaaaaaaa{abs(hash(name)) % 10**8}",
        display_name=name,
        operating_system=os_name,
        operating_system_version="24.04",
        time_created=NOW - timedelta(days=age_days),
    )


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["Canonical-Ubuntu-24.04-aarch64-2025.01.20-0", "Something-arm64-build", "IMAGE-AARCH64-1"],
)
def test_arm_names_are_recognised(name: str):
    assert looks_aarch64(image(name))


def test_x86_names_are_not_recognised_as_arm():
    assert not looks_aarch64(image("Canonical-Ubuntu-24.04-2025.01.20-0"))


def test_windows_images_are_identified_by_os_and_by_name():
    assert is_windows(image("Windows-Server-2022", os_name="Windows"))
    assert is_windows(image("Windows-Server-2022-aarch64", os_name="Canonical Ubuntu"))
    assert not is_windows(image("Canonical-Ubuntu-24.04-aarch64"))


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_newest_arm_image_wins():
    selected = select_latest(
        [
            image("Canonical-Ubuntu-24.04-aarch64-2024.01.01-0", age_days=400),
            image("Canonical-Ubuntu-24.04-aarch64-2025.06.01-0", age_days=10),
            image("Canonical-Ubuntu-24.04-aarch64-2025.01.01-0", age_days=200),
        ]
    )
    assert selected is not None
    assert "2025.06.01" in selected.display_name


def test_standard_image_is_preferred_over_minimal():
    selected = select_latest(
        [
            image("Canonical-Ubuntu-24.04-Minimal-aarch64-2025.06.10-0", age_days=1),
            image("Canonical-Ubuntu-24.04-aarch64-2025.06.01-0", age_days=10),
        ]
    )
    assert selected is not None
    assert "Minimal" not in selected.display_name


def test_windows_images_are_never_selected():
    selected = select_latest(
        [
            image("Windows-Server-2022-aarch64", age_days=0, os_name="Windows"),
            image("Canonical-Ubuntu-24.04-aarch64-2025.01.01-0", age_days=100),
        ]
    )
    assert selected is not None
    assert not is_windows(selected)


def test_api_shape_filter_is_trusted_when_the_name_heuristic_finds_nothing():
    """The Compute API already filtered by shape; a name is only a hint."""
    selected = select_latest([image("Some-Custom-Ubuntu-Build-2025")])
    assert selected is not None


def test_empty_candidate_list_selects_nothing():
    assert select_latest([]) is None


# ---------------------------------------------------------------------------
# Resolution against the gateway
# ---------------------------------------------------------------------------


def test_discovery_resolves_the_latest_image(gateway: FakeOciGateway):
    resolved = resolve_image(
        gateway,
        ImageSection(),
        compartment_id=EXAMPLE_COMPARTMENT,
        shape=A1_FLEX_SHAPE,
    )
    assert resolved.id == gateway.scenario.image_id


def test_no_matching_image_explains_the_os_fields(gateway: FakeOciGateway, monkeypatch):
    monkeypatch.setattr(gateway, "list_images", lambda *a, **k: [])
    with pytest.raises(PrecheckError, match="No Canonical Ubuntu") as excinfo:
        resolve_image(
            gateway, ImageSection(), compartment_id=EXAMPLE_COMPARTMENT, shape=A1_FLEX_SHAPE
        )
    assert excinfo.value.remedy is not None
    assert "operating_system" in excinfo.value.remedy


def test_pinned_image_is_verified_against_the_shape(gateway: FakeOciGateway):
    resolved = verify_pinned_image(gateway, gateway.scenario.image_id, shape=A1_FLEX_SHAPE)
    assert resolved.id == gateway.scenario.image_id


def test_pinned_image_incompatible_with_the_shape_is_rejected(gateway: FakeOciGateway, monkeypatch):
    monkeypatch.setattr(gateway, "image_supports_shape", lambda *a, **k: False)
    with pytest.raises(PrecheckError, match="not compatible"):
        verify_pinned_image(gateway, gateway.scenario.image_id, shape=A1_FLEX_SHAPE)


def test_pinned_image_from_another_region_explains_itself(gateway: FakeOciGateway, monkeypatch):
    def boom(_image_id):
        raise make_service_error(404, "NotAuthorizedOrNotFound", "not found")

    monkeypatch.setattr(gateway, "get_image", boom)
    with pytest.raises(PrecheckError, match="could not be read") as excinfo:
        verify_pinned_image(gateway, "ocid1.image.oc1.phx.aaaaaaaaotherregion", shape=A1_FLEX_SHAPE)
    assert excinfo.value.remedy is not None
    assert "region-specific" in excinfo.value.remedy


def test_pinned_windows_image_is_rejected(gateway: FakeOciGateway, monkeypatch):
    monkeypatch.setattr(
        gateway,
        "get_image",
        lambda image_id: ResolvedImage(
            id=image_id,
            display_name="Windows-Server-2022",
            operating_system="Windows",
            operating_system_version="2022",
        ),
    )
    with pytest.raises(PrecheckError, match="Windows"):
        verify_pinned_image(gateway, "ocid1.image.oc1.iad.aaaaaaaawindows", shape=A1_FLEX_SHAPE)


def test_pinned_image_takes_precedence_over_discovery(gateway: FakeOciGateway):
    pinned = "ocid1.image.oc1.iad.aaaaaaaapinnedimage"
    gateway.scenario.image_id = pinned
    resolved = resolve_image(
        gateway,
        ImageSection(image_id=pinned),
        compartment_id=EXAMPLE_COMPARTMENT,
        shape=A1_FLEX_SHAPE,
    )
    assert resolved.id == pinned
