"""Read-only, fail-closed guards for the approved single A1 task.

No credential loading, SDK construction, launch or state mutation occurs here.
The caller supplies a gateway (a fake is sufficient). A successful guard is a
fresh regional inventory, not cloud authorization or atomic reservation.

Gateway integration MUST paginate ListCompartments with access_level="ANY",
compartment_id_in_subtree=True and no ACTIVE-only filter, then read instances
and all boot/block volumes in every compartment. ANY does not grant those read
permissions. IAM scope must additionally be verified with an authorized,
independent resource inventory; a successful API list cannot prove that no
hidden resources exist. Concurrent cloud writers must be excluded operationally.
"""

from __future__ import annotations

import re
from math import isfinite
from typing import Any

from oci_capacity_provisioner.constants import A1_FLEX_SHAPE
from oci_capacity_provisioner.errors import PrecheckError
from oci_capacity_provisioner.image_resolver import resolve_image
from oci_capacity_provisioner.models import InstanceInfo, ProvisionerConfig, ResolvedImage
from oci_capacity_provisioner.oci_gateway import OciGateway
from oci_capacity_provisioner.policies import GuardrailDecision, evaluate_guardrails
from oci_capacity_provisioner.redaction import mask_ocid
from oci_capacity_provisioner.usage import (
    UsageSnapshot,
    find_duplicates,
    lookup_duplicates,
    measure_usage,
)

_STANDARD_UBUNTU_ARM_RE = re.compile(
    r"Canonical-Ubuntu-24\.04-(?:aarch64|arm64)-\d{4}\.\d{2}\.\d{2}-\d+"
)


def validate_task_config(config: ProvisionerConfig) -> dict[str, Any]:
    """Validate online-only task settings without reading any local file."""
    expected = config.oci.expected_tenancy_id
    if not expected or not expected.startswith("ocid1.tenancy.") or expected != expected.strip():
        raise PrecheckError(
            "Online task requires a non-empty expected_tenancy_id tenancy OCID.",
            remedy="Set [oci].expected_tenancy_id to the explicitly approved tenancy.",
        )
    if not config.oci.config_file or not config.oci.config_file.strip():
        raise PrecheckError(
            "Online task requires an explicit dedicated [oci].config_file.",
            remedy="Configure the approved dedicated OCI file; never use the SDK default.",
        )
    target = config.oci.compartment_id
    if (
        not target
        or not (target == expected or target.startswith("ocid1.compartment."))
        or target != target.strip()
    ):
        raise PrecheckError(
            "Task requires a selected compartment or the expected tenancy root.",
            remedy="Select a target in the approved tenancy; full inventory must include it.",
        )
    if not config.oci.region or not config.oci.region.strip():
        raise PrecheckError(
            "Online task requires an explicit region.",
            remedy="Set [oci].region to the tenancy home region.",
        )
    instance = config.instance
    if (
        instance.shape != A1_FLEX_SHAPE
        or instance.ocpus != 2
        or instance.memory_gb != 12
        or instance.boot_volume_gb != 50
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (instance.ocpus, instance.memory_gb, instance.boot_volume_gb)
        )
    ):
        raise PrecheckError(
            "Approved task requires VM.Standard.A1.Flex, 2 OCPUs, 12 GB RAM and 50 GB boot.",
            remedy="Restore the approved 2/12/50 task specification.",
        )
    if (
        config.image.operating_system != "Canonical Ubuntu"
        or config.image.operating_system_version != "24.04"
        or config.image.architecture not in {"aarch64", "arm64"}
    ):
        raise PrecheckError(
            "Approved task requires official standard Canonical Ubuntu 24.04 ARM64.",
            remedy="Restore [image] Canonical Ubuntu, 24.04 and aarch64/arm64.",
        )
    return {
        "expected_tenancy_id": mask_ocid(expected),
        "compartment_id": mask_ocid(config.oci.compartment_id),
        # Selection is explicit; the CLI must bind the actual gateway file to
        # this setting. This function never opens or attests the credential file.
        "explicit_config_file_selected": True,
        "shape": A1_FLEX_SHAPE,
        "ocpus": 2,
        "memory_gb": 12,
        "boot_volume_gb": 50,
        "image_id": mask_ocid(config.image.image_id),
        "image_provenance_verified": False,
    }


def enforce_task_identity(gateway: OciGateway, config: ProvisionerConfig) -> dict[str, Any]:
    """Require approved tenancy and verified home region; return masked facts.

    Child membership is verified by the full usage sweep, not inferred from an
    OCID prefix or an empty resource list in the selected compartment.
    """
    summary = validate_task_config(config)
    try:
        actual = gateway.tenancy_id
        region = gateway.region
    except Exception:  # noqa: BLE001 - gateway identity failure is never assumed safe
        raise PrecheckError(
            "Could not read the active gateway identity.",
            remedy="Verify the approved gateway identity before online operation.",
        ) from None
    if not actual or actual != config.oci.expected_tenancy_id:
        raise PrecheckError(
            "Active tenancy does not match expected_tenancy_id.",
            remedy="Stop; select the explicitly approved dedicated OCI identity.",
        )
    if not region or region != config.oci.region:
        raise PrecheckError(
            "Active gateway region does not match the configured task region.",
            remedy="Bind the gateway to the approved configured home region.",
        )
    try:
        home = gateway.get_home_region()
    except Exception:  # noqa: BLE001 - never downgrade home lookup failure to warning
        raise PrecheckError(
            "Could not determine the tenancy home region.",
            remedy="Grant and verify region-subscription read permission; do not guess.",
        ) from None
    if not home or home != region:
        raise PrecheckError(
            "Task region must equal the verified tenancy home region.",
            remedy="Use the verified home region; a subscribed non-home region is insufficient.",
        )
    summary.update({"actual_tenancy_id": mask_ocid(actual), "home_region_verified": True})
    return summary


def resolve_region_domains(gateway: OciGateway) -> list[str]:
    """Fetch and deduplicate every regional AD using the tenancy root."""
    try:
        discovered = gateway.list_availability_domains(gateway.tenancy_id)
        names = list(dict.fromkeys(ad.name for ad in discovered))
    except Exception:  # noqa: BLE001 - all ADs are required for storage accounting
        raise PrecheckError(
            "Could not enumerate all regional availability domains.",
            remedy="Verify root-level availability-domain read permission.",
        ) from None
    if not names or any(
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or name.upper() == "UNKNOWN_ENUM_VALUE"
        for name in names
    ):
        raise PrecheckError(
            "Region reported no valid availability domains.",
            remedy="Verify the configured home region and its full AD inventory.",
        )
    return names


def validate_task_image(
    image: ResolvedImage,
    config: ProvisionerConfig,
    *,
    expected_image_id: str | None = None,
) -> dict[str, Any]:
    """Validate task image facts and an optional durable pin without SDK I/O.

    ``is_platform_image=True`` must be authoritative gateway evidence, not
    user-controlled naming or absence of a compartment owner. No real catalog
    has been verified in A+B. Unknown provenance/lifecycle rejects the image.
    Shape compatibility is a separate read in enforce_task_image.
    """
    validate_task_config(config)
    pin = expected_image_id or config.image.image_id
    if (
        not image.id
        or not image.id.startswith("ocid1.image.")
        or (pin and image.id != pin)
        or (
            expected_image_id
            and config.image.image_id
            and expected_image_id != config.image.image_id
        )
    ):
        raise PrecheckError(
            "Resolved image ID does not match the fixed task image identity.",
            remedy="Retain the approved resolved image OCID; never rediscover during retries.",
        )
    if (
        image.operating_system != "Canonical Ubuntu"
        or image.operating_system_version != "24.04"
        or not isinstance(image.display_name, str)
        or _STANDARD_UBUNTU_ARM_RE.fullmatch(image.display_name) is None
        or image.lifecycle_state != "AVAILABLE"
    ):
        raise PrecheckError(
            "Image is not a verified AVAILABLE standard Ubuntu 24.04 ARM64 build.",
            remedy="Use the official standard ARM64 image, not minimal, custom or unknown builds.",
        )
    if image.is_platform_image is not True:
        raise PrecheckError(
            "Official platform image provenance is unverified.",
            remedy=(
                "Gateway must verify the fixed OCID against authoritative platform evidence. "
                "An Ubuntu display name, empty owner or A1 compatibility is not provenance."
            ),
        )
    return {
        "image_id": mask_ocid(image.id),
        "operating_system": "Canonical Ubuntu",
        "operating_system_version": "24.04",
        "architecture": "ARM64",
        "standard_build_name_verified": True,
        "platform_provenance_verified": True,
        "a1_compatibility_verified": False,
    }


def enforce_task_image(
    gateway: OciGateway,
    config: ProvisionerConfig,
    *,
    expected_image_id: str | None = None,
) -> ResolvedImage:
    """Resolve once or re-read a durable image pin, then validate task provenance.

    Creation callers must persist/bind the first returned ID to the authorized
    request and pass it as expected_image_id on subsequent checks. This function
    cannot attest a future regional catalog or enforce state persistence itself.
    """
    validate_task_config(config)
    if expected_image_id and config.image.image_id and expected_image_id != config.image.image_id:
        raise PrecheckError(
            "Configured image differs from the fixed task image identity.",
            remedy="Stop on image/configuration changes; preserve the original request identity.",
        )
    image_config = config.image
    if expected_image_id:
        image_config = image_config.model_copy(update={"image_id": expected_image_id})
    try:
        image = resolve_image(
            gateway,
            image_config,
            compartment_id=config.oci.compartment_id,
            shape=A1_FLEX_SHAPE,
        )
    except Exception:  # noqa: BLE001 - image read/selection errors are fail-closed and sanitized
        raise PrecheckError(
            "Could not resolve or read the fixed task image.",
            remedy="Restore authoritative image read access; do not fall back to another image.",
        ) from None
    validate_task_image(image, config, expected_image_id=expected_image_id)
    try:
        compatible = gateway.image_supports_shape(image.id, A1_FLEX_SHAPE)
    except Exception:  # noqa: BLE001 - failed compatibility lookup is not positive evidence
        raise PrecheckError(
            "Could not verify fixed image compatibility with A1.",
            remedy="Verify image-shape compatibility read permission before any creation.",
        ) from None
    if compatible is not True:
        raise PrecheckError(
            "Fixed task image is not confirmed compatible with A1.",
            remedy="Use the verified official Ubuntu 24.04 ARM64 image; never infer compatibility.",
        )
    return image


def validate_usage_snapshot(
    snapshot: UsageSnapshot, config: ProvisionerConfig
) -> GuardrailDecision:
    """Shared doctor/engine validation; incomplete or unknown usage is not zero."""
    validate_task_config(config)
    if not snapshot.complete or not snapshot.measured:
        raise PrecheckError(
            "Full tenancy resource usage is incomplete or unmeasured.",
            remedy="Require ANY subtree enumeration and resource reads in every compartment.",
        )
    if config.oci.expected_tenancy_id not in snapshot.compartment_ids:
        raise PrecheckError(
            "Usage inventory omitted the expected tenancy root.",
            remedy="Measure root and all child compartments before any creation.",
        )
    if config.oci.compartment_id not in snapshot.compartment_ids:
        raise PrecheckError(
            "Usage inventory omitted the selected target compartment.",
            remedy="Require the selected target in the full tenancy subtree enumeration.",
        )
    if not snapshot.availability_domains:
        raise PrecheckError(
            "Usage inventory omitted the full regional AD scope.",
            remedy="Measure all regional availability domains, not a launch subset.",
        )
    usage = snapshot.usage
    totals = (usage.ocpus, usage.memory_gb, usage.storage_gb)
    if any(
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not isfinite(value)
        or value < 0
        for value in totals
    ) or any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in (usage.instance_count, usage.volume_count)
    ):
        raise PrecheckError(
            "Usage inventory contains invalid resource totals.",
            remedy="Resolve unknown or invalid resource sizes; never substitute zero.",
        )
    return evaluate_guardrails(
        requested_shape=config.instance.shape,
        requested_ocpus=config.instance.ocpus,
        requested_memory_gb=config.instance.memory_gb,
        requested_boot_volume_gb=config.instance.boot_volume_gb,
        usage=usage,
    )


def validate_same_name_instances(
    instances: list[InstanceInfo], config: ProvisionerConfig
) -> InstanceInfo | None:
    """Check name cardinality/specification, never infer ownership from a name."""
    matches: dict[str, InstanceInfo] = {}
    for item in find_duplicates(instances, config.instance.display_name):
        if item.id in matches and matches[item.id] != item:
            raise PrecheckError(
                "Same-named instance changed during the resource/duplicate refresh.",
                remedy="Stop and obtain a consistent authoritative inventory before creation.",
            )
        matches[item.id] = item
    if len(matches) > 1:
        raise PrecheckError(
            "Multiple live instances share the task display name.",
            remedy="Stop and reconcile authoritative instance identities; do not choose the first.",
        )
    if not matches:
        return None
    existing = next(iter(matches.values()))
    if (
        not existing.id
        or existing.shape != A1_FLEX_SHAPE
        or existing.ocpus != config.instance.ocpus
        or existing.memory_in_gbs != config.instance.memory_gb
        or existing.ocpus <= 0
        or existing.memory_in_gbs <= 0
        or not isfinite(existing.ocpus)
        or not isfinite(existing.memory_in_gbs)
    ):
        raise PrecheckError(
            "Same-named instance has an unexpected shape or unknown/mismatched CPU/RAM.",
            remedy="Stop and reconcile the instance; matching a display name is not success.",
        )
    return existing


def prelaunch_guard(
    gateway: OciGateway,
    config: ProvisionerConfig,
    region_domains: list[str],
    *,
    expected_image_id: str | None = None,
) -> UsageSnapshot:
    """Refresh identity, full usage and projected limits before each creation.

    Raises PrecheckError on failure or any same-name live resource. A validated
    same-name resource may only be adopted by the caller's separate, durable
    state/authoritative-identity reconciliation, never by this name-only guard.
    The image must already be fixed in config.image.image_id or the caller's
    durable expected_image_id; discovery belongs to preflight, not this guard.
    Return values contain internal OCIDs: log only snapshot.redacted_summary().
    """
    enforce_task_identity(gateway, config)
    domains = resolve_region_domains(gateway)
    if set(region_domains) != set(domains):
        raise PrecheckError(
            "Supplied region_domains is not the full current regional AD inventory.",
            remedy="Pass all region ADs, not the configured launch subset; refresh after changes.",
        )
    try:
        snapshot = measure_usage(
            gateway,
            compartment_id=config.oci.compartment_id,
            availability_domains=domains,
            require_full_scope=True,
        )
    except Exception:  # noqa: BLE001 - malformed inventories must also fail closed
        raise PrecheckError(
            "Could not complete the full tenancy resource inventory.",
            remedy="Resolve inventory/permission failures before any creation attempt.",
        ) from None
    decision = validate_usage_snapshot(snapshot, config)
    if set(snapshot.availability_domains) != set(domains):
        raise PrecheckError(
            "Usage inventory did not measure the full current regional AD scope.",
            remedy="Measure every regional AD and reject stale or narrowed inventories.",
        )
    # Refresh selected-target lookup after the complete sweep to catch a newly visible
    # duplicate. Query errors cannot turn into an empty list.
    try:
        latest = lookup_duplicates(
            gateway,
            compartment_id=config.oci.compartment_id,
            display_name=config.instance.display_name,
        )
    except Exception:  # noqa: BLE001 - failed duplicate lookup must block creation
        raise PrecheckError(
            "Could not refresh same-name instance lookup.",
            remedy="Restore authoritative instance read access before attempting creation.",
        ) from None
    existing = validate_same_name_instances([*snapshot.instances, *latest], config)
    if existing is not None:
        raise PrecheckError(
            "A live same-named instance exists; name/specification do not prove task identity.",
            remedy="Stop creation and reconcile with the durable instance/request identity.",
        )
    if not decision.allowed:
        raise PrecheckError(
            "Projected task resources exceed the fixed free constraints: "
            + " | ".join(decision.violations),
            remedy="Resolve existing resource usage; do not relax policy or task specifications.",
        )
    if not expected_image_id and not config.image.image_id:
        raise PrecheckError(
            "Prelaunch requires a fixed resolved task image ID.",
            remedy="Resolve/verify once, bind its OCID to the durable request, then pass that pin.",
        )
    enforce_task_image(gateway, config, expected_image_id=expected_image_id)
    return snapshot
