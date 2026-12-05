"""Environment diagnosis.

``doctor`` exists so that the failure modes of a first run — a private subnet, an
x86 image, a missing IAM policy, an exhausted allowance — are discovered in five
seconds with an explanation, instead of forty minutes into a retry loop with an
``InvalidParameter``.

Every check returns a :class:`~oci_capacity_provisioner.models.CheckResult`.
A single ``FAIL`` blocks ``launch``; ``WARN`` never does.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from oci_capacity_provisioner.constants import A1_FLEX_SHAPE, default_state_dir
from oci_capacity_provisioner.errors import PrecheckError, classify_exception, describe_category
from oci_capacity_provisioner.locking import RunLock, lock_looks_stale
from oci_capacity_provisioner.models import (
    CheckResult,
    CheckStatus,
    ProvisionerConfig,
    ResolvedImage,
)
from oci_capacity_provisioner.oci_gateway import OciGateway
from oci_capacity_provisioner.redaction import mask_ocid
from oci_capacity_provisioner.state import StateStore, request_fingerprint
from oci_capacity_provisioner.task_guardrails import (
    enforce_task_identity,
    enforce_task_image,
    resolve_region_domains,
    validate_same_name_instances,
    validate_usage_snapshot,
)
from oci_capacity_provisioner.usage import measure_usage
from oci_capacity_provisioner.validators import validate_static

MINIMUM_PYTHON = (3, 12)


def _ok(name: str, detail: str) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.PASS, detail=detail)


def _warn(name: str, detail: str, remedy: str | None = None) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.WARN, detail=detail, remedy=remedy)


def _fail(name: str, detail: str, remedy: str | None = None) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.FAIL, detail=detail, remedy=remedy)


def _skip(name: str, detail: str) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.SKIP, detail=detail)


def _describe_failure(exc: Exception) -> tuple[str, str]:
    classified = classify_exception(exc)
    detail = f"{classified.category}"
    if classified.code:
        detail += f" / {classified.code}"
    if classified.status:
        detail += f" (HTTP {classified.status})"
    return detail, describe_category(classified.category)


@dataclass(slots=True)
class DoctorReport:
    """The full result set, plus the derived go/no-go decision."""

    results: list[CheckResult]
    resolved_image: ResolvedImage | None = None
    availability_domains: list[str] | None = None
    # Keep launch rotation separate from the full regional storage scope.
    region_availability_domains: list[str] | None = None

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if r.status is CheckStatus.FAIL]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.status is CheckStatus.WARN]

    @property
    def ok(self) -> bool:
        return not self.failures

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def extend(self, results: list[CheckResult]) -> None:
        self.results.extend(results)


def check_runtime() -> list[CheckResult]:
    """Interpreter and SDK availability. Runs before anything can fail usefully."""
    results: list[CheckResult] = []
    version = sys.version_info
    rendered = f"{version.major}.{version.minor}.{version.micro}"
    if (version.major, version.minor) >= MINIMUM_PYTHON:
        results.append(_ok("python.version", rendered))
    else:  # pragma: no cover - the package requires >=3.12 to install at all
        results.append(
            _fail(
                "python.version",
                f"{rendered} is older than the required {MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]}.",
                remedy=(
                    "Install with a Python 3.12+ interpreter, for example "
                    "`pipx install --python python3.12 .`"
                ),
            )
        )

    try:
        import oci  # noqa: PLC0415 - probing availability is the point

        results.append(_ok("oci.sdk", f"oci {oci.__version__}"))
    except ImportError:  # pragma: no cover - declared dependency
        results.append(
            _fail(
                "oci.sdk",
                "The Oracle OCI Python SDK is not importable.",
                remedy="Reinstall the tool so its dependencies are present.",
            )
        )
    return results


def check_identity(gateway: OciGateway, config: ProvisionerConfig) -> list[CheckResult]:
    """Use the same fail-closed task identity checks as every launch guard."""
    results: list[CheckResult] = []
    try:
        identity = enforce_task_identity(gateway, config)
    except PrecheckError as exc:
        results.append(_fail("oci.task_identity", exc.message, exc.remedy))
        if "home region" in exc.message:
            results.append(_fail("oci.home_region", exc.message, exc.remedy))
        return results

    results.append(
        _ok("oci.task_identity", f"approved tenancy {identity['actual_tenancy_id']}")
    )
    try:
        tenancy_name = gateway.get_tenancy_name()
    except Exception as exc:  # noqa: BLE001 - reported as a check failure
        detail, remedy = _describe_failure(exc)
        results.append(
            _fail(
                "oci.authentication",
                f"Could not read the tenancy: {detail}",
                remedy=(
                    f"{remedy} Verify the API key is uploaded in the OCI Console under "
                    "Identity > Users > your user > API Keys, and that the fingerprint "
                    "in the explicitly configured dedicated OCI file matches."
                ),
            )
        )
        return results

    results.append(_ok("oci.authentication", f"signed in to tenancy {tenancy_name!r}"))
    results.append(_ok("oci.region", gateway.region or "(unset)"))

    results.append(_ok("oci.home_region", "verified home region equals the working region"))
    results.append(
        _ok(
            "oci.compartment",
            f"selected target ({identity['compartment_id']}); membership checked by full inventory",
        )
    )
    return results


def check_availability_domains(
    gateway: OciGateway,
    config: ProvisionerConfig,
    *,
    region_domains: list[str] | None = None,
) -> tuple[list[CheckResult], list[str]]:
    """Resolve and validate the availability domains to rotate through."""
    results: list[CheckResult] = []
    try:
        names = resolve_region_domains(gateway) if region_domains is None else region_domains
    except PrecheckError as exc:
        results.append(
            _fail("oci.availability_domains", exc.message, exc.remedy)
        )
        return results, []

    if not names:
        results.append(
            _fail(
                "oci.availability_domains",
                "The region reported no availability domains.",
                remedy="Check that [oci].region names a region your tenancy is subscribed to.",
            )
        )
        return results, []

    configured = config.retry.availability_domains
    if not configured:
        results.append(
            _ok("oci.availability_domains", f"{len(names)} discovered: {', '.join(names)}")
        )
        return results, names

    unknown = [name for name in configured if name not in names]
    if unknown:
        results.append(
            _fail(
                "oci.availability_domains",
                f"Configured domain(s) not present in {gateway.region}: {', '.join(unknown)}",
                remedy=(
                    f"Available here: {', '.join(names)}. "
                    "Leave the list empty to discover them automatically."
                ),
            )
        )
        return results, []

    results.append(
        _ok("oci.availability_domains", f"{len(configured)} configured: {', '.join(configured)}")
    )
    return results, list(configured)


def check_network(gateway: OciGateway, config: ProvisionerConfig) -> list[CheckResult]:
    """Subnet existence, VCN linkage, and public-IP reachability."""
    results: list[CheckResult] = []
    try:
        subnet = gateway.get_subnet(config.oci.subnet_id)
    except Exception as exc:  # noqa: BLE001 - reported as a check failure
        detail, remedy = _describe_failure(exc)
        results.append(
            _fail(
                "network.subnet",
                f"Could not read subnet {mask_ocid(config.oci.subnet_id)}: {detail}",
                remedy=(
                    f"{remedy} Subnet OCIDs are region-specific — confirm the subnet is in "
                    f"{gateway.region}."
                ),
            )
        )
        return results

    results.append(
        _ok("network.subnet", f"{subnet.display_name or '(unnamed)'} {subnet.cidr_block}")
    )
    if subnet.lifecycle_state != "AVAILABLE":
        results.append(
            _warn("network.subnet_state", f"Subnet lifecycle state is {subnet.lifecycle_state}.")
        )

    try:
        vcn = gateway.get_vcn(subnet.vcn_id)
    except Exception as exc:  # noqa: BLE001 - non-fatal diagnostic
        detail, _ = _describe_failure(exc)
        results.append(_warn("network.vcn", f"Could not read the parent VCN: {detail}"))
    else:
        results.append(
            _ok("network.vcn", f"{vcn.display_name or '(unnamed)'} ({vcn.lifecycle_state})")
        )

    if config.instance.assign_public_ip:
        if subnet.prohibit_public_ip_on_vnic:
            results.append(
                _fail(
                    "network.public_ip",
                    "The subnet is private: it prohibits public IPs on VNICs, but "
                    "assign_public_ip is true.",
                    remedy=(
                        "Choose a public subnet, or set instance.assign_public_ip = false "
                        "and reach the instance through a bastion."
                    ),
                )
            )
        else:
            results.append(_ok("network.public_ip", "subnet permits public IPs"))

        route = gateway.check_internet_route(subnet, config.oci.compartment_id)
        if route.reachable is True:
            results.append(_ok("network.internet_route", route.detail))
        elif route.reachable is False:
            results.append(
                _warn(
                    "network.internet_route",
                    route.detail,
                    remedy=(
                        "The launch will still succeed, but SSH from the internet will not "
                        "work until a 0.0.0.0/0 route to an internet gateway exists."
                    ),
                )
            )
        else:
            results.append(_warn("network.internet_route", route.detail))
    else:
        results.append(_skip("network.public_ip", "assign_public_ip is disabled"))

    return results


def check_shape(
    gateway: OciGateway, config: ProvisionerConfig, domains: list[str]
) -> list[CheckResult]:
    """Confirm the one permitted shape is actually offered here."""
    if not domains:
        return [_skip("compute.shape", "no availability domains resolved")]
    try:
        shapes = gateway.list_shapes(config.oci.compartment_id, availability_domain=domains[0])
    except Exception as exc:  # noqa: BLE001 - non-fatal diagnostic
        detail, _ = _describe_failure(exc)
        return [_warn("compute.shape", f"Could not list shapes: {detail}")]

    match = next((s for s in shapes if s.shape == A1_FLEX_SHAPE), None)
    if match is None:
        return [
            _fail(
                "compute.shape",
                f"{A1_FLEX_SHAPE} is not offered in {domains[0]} for this compartment.",
                remedy=(
                    "Ampere A1 is not available in every region. Check Oracle's region "
                    "availability, or pick a different region."
                ),
            )
        ]
    billing = f", billing_type={match.billing_type}" if match.billing_type else ""
    return [_ok("compute.shape", f"{A1_FLEX_SHAPE} available{billing}")]


def check_image(
    gateway: OciGateway, config: ProvisionerConfig
) -> tuple[list[CheckResult], ResolvedImage | None]:
    """Use the shared official standard Ubuntu task image guard.

    A discovered ID is a candidate for durable pinning, not authorization to
    rediscover a different image during a later launch attempt.
    """
    try:
        image = enforce_task_image(gateway, config)
    except PrecheckError as exc:
        return [_fail("image.resolution", exc.message, exc.remedy)], None

    results = [
        _ok("image.resolution", f"fixed candidate {mask_ocid(image.id)}"),
        _ok("image.architecture", "standard Ubuntu 24.04 ARM64; A1 compatibility verified"),
        _ok("image.provenance", "official platform provenance verified by gateway evidence"),
        _warn(
            "image.future_validation",
            "This regional API observation does not attest future image availability or approval.",
            remedy=(
                "Bind this fixed OCID to the authorized durable request and re-read it before "
                "creation. Never infer official provenance from naming or silently select latest."
            ),
        ),
    ]
    return results, image


def check_allowance(
    gateway: OciGateway, config: ProvisionerConfig, domains: list[str]
) -> list[CheckResult]:
    """Measure all region ADs, not merely the configured launch rotation."""
    try:
        enforce_task_identity(gateway, config)
        region_domains = resolve_region_domains(gateway)
    except PrecheckError as exc:
        return [_fail("allowance.measurement", exc.message, exc.remedy)]
    try:
        snapshot = measure_usage(
            gateway,
            compartment_id=config.oci.compartment_id,
            availability_domains=region_domains,
            require_full_scope=True,
        )
    except Exception:  # noqa: BLE001 - malformed gateway inventories are not a green check
        return [
            _fail(
                "allowance.measurement",
                "Could not complete the full tenancy resource inventory.",
                remedy="Resolve inventory/permission failures before any creation attempt.",
            )
        ]
    results: list[CheckResult] = []
    if set(domains) != set(region_domains):
        results.append(
            _ok(
                "allowance.availability_domains",
                f"using all {len(region_domains)} region ADs, not the launch subset",
            )
        )
    try:
        decision = validate_usage_snapshot(snapshot, config)
    except PrecheckError as exc:
        results.append(_fail("allowance.measurement", exc.message, exc.remedy))
        results.append(
            _fail(
                "allowance.scope",
                snapshot.incomplete_reason or "Full measurement scope could not be verified.",
                remedy="Grant full subtree enumeration and instance/volume read access everywhere.",
            )
        )
        return results

    usage = snapshot.usage
    results.append(
        _ok(
            "allowance.scope",
            f"root + {len(snapshot.compartment_ids) - 1} child compartment(s), "
            f"{len(region_domains)} region AD(s) measured using ANY subtree enumeration",
        )
    )
    results.append(
        _warn(
            "allowance.inventory_assurance",
            "API enumeration is not atomic and does not prove absence of IAM-hidden resources.",
            remedy=(
                "Before authorized online creation, independently confirm tenancy-wide IAM "
                "resource visibility/inventory and exclude concurrent cloud resource writers."
            ),
        )
    )
    results.append(
        _ok(
            "allowance.a1_ocpus",
            f"{usage.ocpus:g} in use across {usage.instance_count} A1 instance(s)",
        )
    )
    results.append(_ok("allowance.a1_memory_gb", f"{usage.memory_gb:g} GB in use"))
    results.append(
        _ok(
            "allowance.block_storage_gb",
            f"{usage.storage_gb:g} GB across {usage.volume_count} volume(s)",
        )
    )

    try:
        existing = validate_same_name_instances(snapshot.instances, config)
    except PrecheckError as exc:
        results.append(_fail("duplicate.instance", exc.message, exc.remedy))
    else:
        if existing is not None:
            results.append(
                _fail(
                    "duplicate.instance",
                    "A same-named instance matches CPU/RAM/shape, but ownership is unverified.",
                    remedy=(
                        "Stop creation and reconcile durable instance/request identity. "
                        "Display name and specification alone are not a successful no-op."
                    ),
                )
            )
        else:
            results.append(_ok("duplicate.instance", "no live same-named instance"))

    # Always evaluate the additional launch projection. A display name is not
    # authority to assume that no new request would be sent or to skip limits.
    if decision.allowed:
        results.append(
            _ok(
                "allowance.projection",
                "additional launch: " + " | ".join(decision.summary_lines()),
            )
        )
    else:
        results.extend(
            _fail(
                "allowance.projection",
                violation,
                remedy=(
                    "Resolve existing resource usage; do not relax the fixed free constraints "
                    "or the approved 2/12/50 task specification."
                ),
            )
            for violation in decision.violations
        )
    return results


def check_local_runtime_state(config: ProvisionerConfig, image_id: str | None) -> list[CheckResult]:
    """Report on the machine-wide lock and any previous run's state."""
    results: list[CheckResult] = []
    lock = RunLock(display_name=config.instance.display_name)
    holder = lock.read_holder()
    if holder is None:
        results.append(_ok("runtime.lock", f"free ({lock.lock_path})"))
    elif holder.pid == os.getpid():
        # `launch` takes the lock before running the diagnosis, so seeing our
        # own lock is the expected case, not a conflict.
        results.append(_ok("runtime.lock", "held by this process"))
    else:
        stale, reason = lock_looks_stale(holder)
        if stale:
            results.append(
                _warn(
                    "runtime.lock",
                    f"A lock record from PID {holder.pid} remains. {reason}",
                    remedy=(
                        "Run `status` to check whether an instance already exists, then "
                        f"remove {lock.lock_path} if it is genuinely orphaned."
                    ),
                )
            )
        else:
            results.append(
                _fail(
                    "runtime.lock",
                    f"Held by PID {holder.pid} since {holder.started_at}. {reason}",
                    remedy="Wait for that run to finish, or stop it with SIGTERM.",
                )
            )

    if image_id:
        store = StateStore()
        fingerprint = request_fingerprint(config, image_id)
        state = store.load(fingerprint)
        if state.instance_id:
            results.append(
                _warn(
                    "runtime.state",
                    f"A previous run recorded instance {mask_ocid(state.instance_id)}.",
                    remedy="Run `status` to confirm whether it is still running.",
                )
            )
        elif state.attempts:
            results.append(
                _ok(
                    "runtime.state",
                    f"previous run: {state.attempts} attempt(s), last in "
                    f"{state.last_availability_domain or 'unknown AD'}",
                )
            )
        else:
            results.append(_ok("runtime.state", "no prior run recorded"))
    else:
        results.append(_skip("runtime.state", "image not resolved"))

    results.append(_ok("runtime.state_dir", str(default_state_dir())))
    return results


def run_doctor(config: ProvisionerConfig, gateway: OciGateway | None) -> DoctorReport:
    """Run the full diagnostic suite.

    With ``gateway=None`` only the offline checks run, which is what
    ``validate-config`` without ``--online`` does.
    """
    report = DoctorReport(results=[])
    report.extend(check_runtime())
    report.extend(validate_static(config))

    if gateway is None:
        report.add(_skip("oci.online", "online checks skipped (no --online)"))
        return report

    report.extend(check_identity(gateway, config))

    # Everything below needs a working credential; bail out early rather than
    # emit a cascade of identical authentication failures.
    if any(r.name.startswith("oci.") and r.status is CheckStatus.FAIL for r in report.results):
        report.add(
            _skip("oci.online", "remaining online checks skipped: task identity/auth failed")
        )
        return report

    try:
        region_domains = resolve_region_domains(gateway)
    except PrecheckError as exc:
        report.add(_fail("oci.availability_domains", exc.message, exc.remedy))
        return report
    report.region_availability_domains = region_domains
    ad_results, domains = check_availability_domains(gateway, config, region_domains=region_domains)
    report.extend(ad_results)
    report.availability_domains = domains

    report.extend(check_network(gateway, config))
    report.extend(check_shape(gateway, config, domains))

    image_results, image = check_image(gateway, config)
    report.extend(image_results)
    report.resolved_image = image

    report.extend(check_allowance(gateway, config, region_domains))
    report.extend(check_local_runtime_state(config, image.id if image else None))
    return report
