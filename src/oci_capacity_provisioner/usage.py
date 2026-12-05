"""Measuring what a tenancy is already consuming.

The guardrails in :mod:`oci_capacity_provisioner.policies` are pure functions
over a :class:`~oci_capacity_provisioner.policies.ResourceUsage`. This module is
the impure half: it asks OCI what exists right now.

Two properties matter as much as the arithmetic:

**Scope.** The Always Free allowance is *tenancy-wide*, so measuring a single
compartment undercounts. Measurement must enumerate the full tenancy subtree
with access_level=ANY, including inactive compartments, and read resources in
every returned compartment. ANY is not a grant to read those resources: a
child's denied resource read makes the entire total unmeasured.

**Failing closed.** If the configured compartment cannot be measured — no
availability domains to enumerate boot volumes in, a permission error listing
instances — the returned usage is marked unmeasured and every guardrail refuses
the launch. Guessing here would mean guessing about someone's bill.

The sweep costs one ``ListCompartments``, one ``ListInstances`` and one
``ListVolumes`` per compartment, and one ``ListBootVolumes`` per compartment and
availability domain. Task prelaunch guards repeat the sweep before every
creation attempt; a previous snapshot is not authorization for a later launch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from oci_capacity_provisioner.errors import classify_exception
from oci_capacity_provisioner.models import InstanceInfo, VolumeUsage
from oci_capacity_provisioner.oci_gateway import OciGateway
from oci_capacity_provisioner.policies import (
    DEFAULT_POLICY,
    FreeTierPolicy,
    ResourceUsage,
    is_consuming_volume,
    is_live_instance,
    summarise_usage,
)
from oci_capacity_provisioner.redaction import mask_ocid, redact_text

# SDK unknown enum sentinels and absent shapes must not be treated as non-A1.
# Recognise ordinary Compute shape identifiers without maintaining a release-
# specific allowlist of every paid/fixed shape.
_COMPUTE_SHAPE_RE = re.compile(r"(?:VM|BM)\.[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    """Measured usage, the records it came from, and how complete the sweep was."""

    usage: ResourceUsage
    instances: list[InstanceInfo]
    volumes: list[VolumeUsage]
    compartment_ids: list[str] = field(default_factory=list)
    complete: bool = True
    incomplete_reason: str | None = None
    availability_domains: list[str] = field(default_factory=list)

    @property
    def measured(self) -> bool:
        return self.usage.measured

    def redacted_summary(self) -> dict[str, Any]:
        """Log-safe facts only; raw resource records belong in protected runtime."""
        return {
            "measured": self.measured,
            "complete": self.complete,
            "incomplete_reason": redact_text(self.incomplete_reason or ""),
            "compartment_ids": [mask_ocid(item) for item in self.compartment_ids],
            "availability_domain_count": len(self.availability_domains),
            "a1_ocpus": self.usage.ocpus if self.measured else None,
            "a1_memory_gb": self.usage.memory_gb if self.measured else None,
            "storage_gb": self.usage.storage_gb if self.measured else None,
            "a1_instance_count": self.usage.instance_count if self.measured else None,
            "volume_count": self.usage.volume_count if self.measured else None,
        }


def _describe(exc: Exception) -> str:
    classified = classify_exception(exc)
    # Do not echo arbitrary SDK messages, codes, request IDs or credential paths.
    return str(classified.category)


def resolve_measurement_scope(
    gateway: OciGateway, configured_compartment_id: str, *, require_full_scope: bool = True
) -> tuple[list[str], str | None]:
    """Return the compartments to measure, and why the list may be incomplete.

    Task callers require explicit ANY/subtree arguments. Implementations must
    paginate without an ACTIVE-only filter. Failure yields a diagnostic-only
    narrower scope, never a measured total. An API list is not an atomic
    inventory or proof against concurrent changes or IAM-hidden resources.
    """
    try:
        if require_full_scope:
            # Integration contract: the gateway must accept and enforce these
            # arguments. No TypeError fallback to ACCESSIBLE is allowed.
            compartments = gateway.list_compartments(
                gateway.tenancy_id, access_level="ANY", compartment_id_in_subtree=True
            )
        else:
            compartments = gateway.list_compartments(gateway.tenancy_id)
        # Validate inside the try: malformed SDK projections are also incomplete
        # scope, not uncaught errors or implicit empty compartments.
        enumerated_ids = [item.id for item in compartments]
        if not gateway.tenancy_id.startswith("ocid1.tenancy.") or any(
            not isinstance(item, str)
            or not item.startswith(("ocid1.compartment.", "ocid1.tenancy."))
            or (item.startswith("ocid1.tenancy.") and item != gateway.tenancy_id)
            for item in enumerated_ids
        ):
            raise ValueError("invalid compartment identity")
    except Exception as exc:  # noqa: BLE001 - degrades to a narrower, declared scope
        return [configured_compartment_id], (
            f"compartments could not be enumerated ({_describe(exc)}), so only the "
            "configured compartment was measured; A1 resources elsewhere in the "
            "tenancy are not counted"
        )

    # OCI's ListCompartments does not itself return the tenancy root.
    ids = list(dict.fromkeys([gateway.tenancy_id, *enumerated_ids]))
    reason = (
        None if require_full_scope else "non-ANY enumeration cannot prove full tenancy scope"
    )
    if not configured_compartment_id or configured_compartment_id not in ids:
        # Do not append an unenumerated child then claim it belongs to this
        # tenancy. The selected target must be present in the trusted inventory.
        reason = "configured compartment was absent from the tenancy subtree enumeration"
    return ids, reason


def measure_usage(
    gateway: OciGateway,
    *,
    compartment_id: str,
    availability_domains: list[str],
    policy: FreeTierPolicy = DEFAULT_POLICY,
    require_full_scope: bool = True,
) -> UsageSnapshot:
    """Total the tenancy's live A1 compute and block storage.

    ``availability_domains`` must be the complete list for the region: boot
    volumes are listed per availability domain, so an incomplete list would
    undercount storage and let a launch through that should not be.

    Results are deduplicated by OCID, because a compartment listing and a
    tenancy-root listing can legitimately return the same resource.
    """
    domains = list(dict.fromkeys(availability_domains))
    if not domains or any(
        not isinstance(ad, str)
        or not ad.strip()
        or ad != ad.strip()
        or ad.upper() == "UNKNOWN_ENUM_VALUE"
        for ad in domains
    ):
        scope_error = (
            "no valid availability domains were resolved, so boot volumes cannot be enumerated"
        )
        return UsageSnapshot(
            usage=ResourceUsage.unmeasurable(scope_error),
            instances=[],
            volumes=[],
            complete=False,
            incomplete_reason=scope_error,
        )

    compartment_ids, scope_reason = resolve_measurement_scope(
        gateway, compartment_id, require_full_scope=require_full_scope
    )
    partial: list[str] = []
    if scope_reason:
        partial.append(scope_reason)

    instances: dict[str, InstanceInfo] = {}
    for target in compartment_ids:
        try:
            for instance in gateway.list_instances(target):
                if not instance.id:
                    raise ValueError("instance identity missing")
                previous = instances.get(instance.id)
                if previous is not None and previous != instance:
                    raise ValueError("instance changed during measurement")
                instances[instance.id] = instance
        except Exception as exc:  # noqa: BLE001 - any failed read invalidates the total
            partial.append(f"could not list instances in {mask_ocid(target)} ({_describe(exc)})")

    volumes: dict[str, VolumeUsage] = {}
    for target in compartment_ids:
        try:
            for volume in gateway.list_volumes(target, domains):
                if not volume.id:
                    raise ValueError("volume identity missing")
                previous_volume = volumes.get(volume.id)
                if previous_volume is not None and previous_volume != volume:
                    raise ValueError("volume changed during measurement")
                volumes[volume.id] = volume
        except Exception as exc:  # noqa: BLE001 - any failed read invalidates the total
            partial.append(f"could not list volumes in {mask_ocid(target)} ({_describe(exc)})")

    instance_list = list(instances.values())
    volume_list = list(volumes.values())
    for instance in instance_list:
        if not is_live_instance(instance.lifecycle_state):
            continue
        if (
            not known_compute_shape(instance.shape)
            or (
                instance.shape == policy.shape
                and not (
                    _positive_number(instance.ocpus) and _positive_number(instance.memory_in_gbs)
                )
            )
            or (
                instance.shape != policy.shape
                and not (
                    _nonnegative_number(instance.ocpus)
                    and _nonnegative_number(instance.memory_in_gbs)
                )
            )
        ):
            partial.append(f"live instance {mask_ocid(instance.id)} has unmeasurable shape/size")
    for volume in volume_list:
        if is_consuming_volume(volume.lifecycle_state) and not _positive_number(volume.size_in_gbs):
            partial.append(f"live volume {mask_ocid(volume.id)} has unmeasurable size")
    reason = "; ".join(partial) if partial else None
    usage = (
        ResourceUsage.unmeasurable(reason)
        if reason
        else summarise_usage(instance_list, volume_list, policy=policy)
    )
    if usage.measured and not all(
        _nonnegative_number(value) for value in (usage.ocpus, usage.memory_gb, usage.storage_gb)
    ):
        reason = "resource totals are non-finite or negative"
        usage = ResourceUsage.unmeasurable(reason)
    return UsageSnapshot(
        usage=usage,
        instances=instance_list,
        volumes=volume_list,
        compartment_ids=compartment_ids,
        complete=reason is None,
        incomplete_reason=reason,
        availability_domains=domains,
    )


def _positive_number(value: object) -> bool:
    return _nonnegative_number(value) and value != 0


def _nonnegative_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and isfinite(value)
        and value >= 0
    )


def known_compute_shape(value: object) -> bool:
    """False for SDK unknown sentinels/absent shapes, not silently non-A1."""
    return (
        isinstance(value, str)
        and "UNKNOWN_ENUM_VALUE" not in value.upper()
        and _COMPUTE_SHAPE_RE.fullmatch(value) is not None
    )


def find_duplicates(instances: list[InstanceInfo], display_name: str) -> list[InstanceInfo]:
    """Return non-terminated instances that already carry ``display_name``.

    Display name is not unique in OCI — that is precisely why this check exists.
    Anything not yet ``TERMINATED`` counts, including ``STOPPED``: a stopped
    instance still holds its OCPU and memory allocation.
    """
    return [
        instance
        for instance in instances
        if instance.display_name == display_name and is_live_instance(instance.lifecycle_state)
    ]


def lookup_duplicates(
    gateway: OciGateway, *, compartment_id: str, display_name: str
) -> list[InstanceInfo]:
    """Ask OCI directly whether a live instance with this name exists.

    Scoped to the configured compartment on purpose: duplicate detection is
    about *this* tool's own instance, which it would always create here. The
    tenancy-wide sweep in :func:`measure_usage` covers the allowance question.
    """
    instances = gateway.list_instances(compartment_id, display_name=display_name)
    return find_duplicates(instances, display_name)
