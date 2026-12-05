"""Validated configuration and domain models.

Configuration is a Pydantic model so that a malformed ``config.toml`` fails at
load time with a precise, human-readable message instead of an ``AttributeError``
three modules later. Domain models are frozen dataclasses: they are produced by
the gateway layer and consumed by the provisioner, and nothing should mutate
them in flight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from oci_capacity_provisioner.constants import (
    A1_FLEX_SHAPE,
    ALLOWED_SHAPES,
    DEFAULT_ARCHITECTURE,
    DEFAULT_BOOT_VOLUME_GB,
    DEFAULT_DISPLAY_NAME,
    DEFAULT_JITTER_SECONDS,
    DEFAULT_LOG_PATH,
    DEFAULT_MAX_RUNTIME_HOURS,
    DEFAULT_MEMORY_GB,
    DEFAULT_OCPUS,
    DEFAULT_OPERATING_SYSTEM,
    DEFAULT_OPERATING_SYSTEM_VERSION,
    DEFAULT_RETRY_INTERVAL_SECONDS,
    MAX_MAX_RUNTIME_HOURS,
    MIN_RETRY_INTERVAL_SECONDS,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class OciSection(BaseModel):
    """Which tenancy, region, compartment, and subnet to work in."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    profile: str = "DEFAULT"
    # Optional at parse time for offline/legacy configurations. Online task
    # guardrails require both explicitly; never fall back to ~/.oci/config.
    expected_tenancy_id: str = ""
    config_file: str = ""
    region: str = ""
    compartment_id: str = ""
    subnet_id: str = ""

    @field_validator("compartment_id")
    @classmethod
    def _check_compartment(cls, value: str) -> str:
        if (
            value
            and not value.startswith("ocid1.compartment.")
            and not value.startswith("ocid1.tenancy.")
        ):
            msg = (
                "compartment_id must be a compartment or tenancy OCID "
                "(starts with 'ocid1.compartment.' or 'ocid1.tenancy.')"
            )
            raise ValueError(msg)
        return value

    @field_validator("subnet_id")
    @classmethod
    def _check_subnet(cls, value: str) -> str:
        if value and not value.startswith("ocid1.subnet."):
            msg = "subnet_id must be a subnet OCID (starts with 'ocid1.subnet.')"
            raise ValueError(msg)
        return value


class ImageSection(BaseModel):
    """How to pick the boot image.

    The general resolver can discover an image when ``image_id`` is empty.
    The task guard additionally requires verified official standard Ubuntu
    24.04 ARM64 provenance and a fixed resolved ID before creation. Discovery
    must never silently change that ID during retries.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    image_id: str = ""
    operating_system: str = DEFAULT_OPERATING_SYSTEM
    operating_system_version: str = DEFAULT_OPERATING_SYSTEM_VERSION
    architecture: str = DEFAULT_ARCHITECTURE
    prefer_latest: bool = True

    @field_validator("image_id")
    @classmethod
    def _check_image(cls, value: str) -> str:
        if value and not value.startswith("ocid1.image."):
            msg = "image_id must be an image OCID (starts with 'ocid1.image.') or be empty"
            raise ValueError(msg)
        return value

    @field_validator("architecture")
    @classmethod
    def _check_arch(cls, value: str) -> str:
        normalised = value.strip().lower()
        if normalised not in {"aarch64", "arm64"}:
            msg = (
                f"architecture must be 'aarch64' (got {value!r}). "
                f"{A1_FLEX_SHAPE} is an Arm shape and never boots an x86 image."
            )
            raise ValueError(msg)
        return "aarch64"


class InstanceSection(BaseModel):
    """The instance to create.

    ``shape`` is present so that a config file is self-describing, but it is
    validated against a one-element allowlist. There is no fallback shape.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    display_name: str = DEFAULT_DISPLAY_NAME
    shape: str = A1_FLEX_SHAPE
    ocpus: Annotated[int, Field(ge=1, le=4)] = DEFAULT_OCPUS
    memory_gb: Annotated[int, Field(ge=1, le=24)] = DEFAULT_MEMORY_GB
    boot_volume_gb: Annotated[int, Field(ge=50, le=200)] = DEFAULT_BOOT_VOLUME_GB
    assign_public_ip: bool = True
    ssh_public_key_path: str = "~/.ssh/id_ed25519.pub"

    @field_validator("display_name")
    @classmethod
    def _check_display_name(cls, value: str) -> str:
        if not value:
            raise ValueError("display_name must not be empty")
        if len(value) > 255:
            raise ValueError("display_name must be at most 255 characters")
        return value

    @field_validator("shape")
    @classmethod
    def _check_shape(cls, value: str) -> str:
        if value not in ALLOWED_SHAPES:
            allowed = ", ".join(sorted(ALLOWED_SHAPES))
            msg = (
                f"shape {value!r} is not permitted. This tool only provisions {allowed} "
                "and never falls back to another shape."
            )
            raise ValueError(msg)
        return value

    @property
    def ssh_public_key_file(self) -> Path:
        return Path(self.ssh_public_key_path).expanduser()


class RetrySection(BaseModel):
    """Pacing for the long-running capacity retry loop."""

    model_config = ConfigDict(extra="forbid")

    interval_seconds: int = DEFAULT_RETRY_INTERVAL_SECONDS
    max_runtime_hours: Annotated[float, Field(gt=0)] = DEFAULT_MAX_RUNTIME_HOURS
    jitter_seconds: Annotated[int, Field(ge=0, le=600)] = DEFAULT_JITTER_SECONDS
    availability_domains: list[str] = Field(default_factory=list)

    @field_validator("interval_seconds")
    @classmethod
    def _check_interval(cls, value: int) -> int:
        if value < MIN_RETRY_INTERVAL_SECONDS:
            msg = (
                f"interval_seconds must be at least {MIN_RETRY_INTERVAL_SECONDS} "
                f"(got {value}). Polling the Compute control plane faster than this "
                "does not make capacity appear sooner and risks throttling the tenancy."
            )
            raise ValueError(msg)
        return value

    @field_validator("max_runtime_hours")
    @classmethod
    def _check_runtime(cls, value: float) -> float:
        if value > MAX_MAX_RUNTIME_HOURS:
            msg = (
                f"max_runtime_hours must be at most {MAX_MAX_RUNTIME_HOURS} "
                f"(got {value}). Unattended runs are deliberately bounded."
            )
            raise ValueError(msg)
        return value

    @field_validator("availability_domains")
    @classmethod
    def _check_ads(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("availability_domains must not contain duplicates")
        return cleaned


class LoggingSection(BaseModel):
    """Console verbosity and the JSONL audit trail location."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_log_path: str = DEFAULT_LOG_PATH

    @field_validator("level", mode="before")
    @classmethod
    def _upper(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @property
    def json_log_file(self) -> Path | None:
        return Path(self.json_log_path).expanduser() if self.json_log_path else None


class NotificationSection(BaseModel):
    """Optional generic JSON webhook.

    The URL is intentionally *not* a config field: it commonly embeds a secret,
    and config files get pasted into issue reports. It is read from
    ``OCI_CAPACITY_WEBHOOK_URL`` only.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    timeout_seconds: Annotated[float, Field(gt=0, le=60)] = 10.0
    notify_on_success: bool = True
    notify_on_fatal: bool = True
    notify_on_timeout: bool = True


class ProvisionerConfig(BaseModel):
    """The fully-resolved configuration for one run."""

    model_config = ConfigDict(extra="forbid")

    oci: OciSection = Field(default_factory=OciSection)
    image: ImageSection = Field(default_factory=ImageSection)
    instance: InstanceSection = Field(default_factory=InstanceSection)
    retry: RetrySection = Field(default_factory=RetrySection)
    logging: LoggingSection = Field(default_factory=LoggingSection)
    notification: NotificationSection = Field(default_factory=NotificationSection)

    # Populated by the loader, never read from the TOML file itself.
    source_path: Path | None = Field(default=None, exclude=True)
    webhook_url: str | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _cross_field_checks(self) -> ProvisionerConfig:
        if self.notification.enabled and not self.webhook_url:
            # Not fatal at parse time — doctor and validate-config report it as a
            # warning so `init` output stays usable before the env var is set.
            pass
        return self


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------


class CheckStatus(StrEnum):
    """Outcome of a single doctor / validation check."""

    PASS = "PASS"  # noqa: S105 - a check verdict, not a credential
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One line of ``doctor`` or ``validate-config`` output."""

    name: str
    status: CheckStatus
    detail: str
    remedy: str | None = None


@dataclass(frozen=True, slots=True)
class AvailabilityDomain:
    """An OCI availability domain within the configured region."""

    name: str
    id: str
    compartment_id: str


@dataclass(frozen=True, slots=True)
class ResolvedImage:
    """Image facts, not an implicit assertion of official platform provenance.

    ``is_platform_image`` is tri-state evidence supplied by the gateway after
    authoritative platform-catalog/ownership verification. A display name,
    empty owner, user config, or A1 compatibility alone must NOT set it to True.
    Missing SDK projection/evidence stays None and the task image guard refuses
    it. OCI Image has no dedicated authoritative architecture field: the task
    combines a strict standard-ARM name with a separate A1 compatibility read.
    """

    id: str
    display_name: str
    operating_system: str
    operating_system_version: str
    time_created: datetime | None = None
    compartment_id: str | None = None
    lifecycle_state: str | None = None
    is_platform_image: bool | None = None


@dataclass(frozen=True, slots=True)
class SubnetInfo:
    """Everything the pre-flight checks need to know about the target subnet."""

    id: str
    display_name: str
    vcn_id: str
    compartment_id: str
    cidr_block: str
    lifecycle_state: str
    prohibit_public_ip_on_vnic: bool
    prohibit_internet_ingress: bool
    availability_domain: str | None
    route_table_id: str | None


@dataclass(frozen=True, slots=True)
class VcnInfo:
    """Minimal VCN facts used to explain routing problems."""

    id: str
    display_name: str
    lifecycle_state: str


@dataclass(frozen=True, slots=True)
class CompartmentInfo:
    """A compartment the caller can see, offered during ``init``."""

    id: str
    name: str
    lifecycle_state: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class InternetRouteStatus:
    """Whether a subnet plausibly has a path to the internet.

    ``reachable`` is ``None`` when the caller lacks permission to read route
    tables or gateways, which is a warning rather than a failure: the launch can
    still succeed, the user just will not be able to reach the instance.
    """

    reachable: bool | None
    detail: str


@dataclass(frozen=True, slots=True)
class InstanceInfo:
    """Compute facts; name/specification alone do not prove task ownership.

    Preserve missing/invalid SDK allocations as a non-finite sentinel (NaN),
    never measured zero. Live A1 allocation must be finite and strictly
    positive before usage arithmetic. Other shapes do not contribute A1 usage.

    Optional provenance fields must come from authoritative instance, boot
    volume, VNIC and metadata reads, never from the requested configuration.
    Defaults deliberately remain None rather than fabricated zero/False.
    """

    id: str
    display_name: str
    lifecycle_state: str
    availability_domain: str
    shape: str
    ocpus: float
    memory_in_gbs: float
    time_created: datetime | None = None
    fault_domain: str | None = None
    image_id: str | None = None
    compartment_id: str | None = None
    subnet_id: str | None = None
    boot_volume_gb: float | None = None
    assign_public_ip: bool | None = None
    ssh_public_key_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class VnicInfo:
    """Addresses attached to a running instance."""

    id: str
    private_ip: str | None
    public_ip: str | None
    subnet_id: str | None


@dataclass(frozen=True, slots=True)
class VolumeUsage:
    """One boot or block volume counted against the storage guardrail."""

    id: str
    display_name: str
    size_in_gbs: float
    lifecycle_state: str
    kind: Literal["boot", "block"]


@dataclass(frozen=True, slots=True)
class ShapeInfo:
    """A shape as offered in a given availability domain."""

    shape: str
    ocpus: float | None = None
    memory_in_gbs: float | None = None
    billing_type: str | None = None
    is_flexible: bool | None = None


class CapacityStatus(StrEnum):
    """Normalised capacity-report verdict for one availability domain.

    Mirrors ``oci.core.models.CapacityReportShapeAvailability`` plus an
    ``UNKNOWN`` value for the case where the report could not be obtained.
    """

    AVAILABLE = "AVAILABLE"
    OUT_OF_HOST_CAPACITY = "OUT_OF_HOST_CAPACITY"
    HARDWARE_NOT_SUPPORTED = "HARDWARE_NOT_SUPPORTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class CapacityObservation:
    """What the capacity report said about one AD at one point in time."""

    availability_domain: str
    status: CapacityStatus
    available_count: int | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class LaunchRequest:
    """The exact instance-creation request, assembled once and reused verbatim.

    Holding this as a value object is what makes ``--dry-run`` honest: the same
    object is rendered for the user and handed to the gateway.
    """

    display_name: str
    availability_domain: str
    compartment_id: str
    subnet_id: str
    image_id: str
    shape: str
    ocpus: int
    memory_gb: int
    boot_volume_gb: int
    assign_public_ip: bool
    ssh_authorized_keys: str
    idempotency_token: str

    def redacted_summary(self) -> dict[str, Any]:
        """Return a log-safe view of the request."""
        from oci_capacity_provisioner.redaction import mask_ocid  # noqa: PLC0415

        return {
            "display_name": self.display_name,
            "availability_domain": self.availability_domain,
            "compartment_id": mask_ocid(self.compartment_id),
            "subnet_id": mask_ocid(self.subnet_id),
            "image_id": mask_ocid(self.image_id),
            "shape": self.shape,
            "ocpus": self.ocpus,
            "memory_gb": self.memory_gb,
            "boot_volume_gb": self.boot_volume_gb,
            "assign_public_ip": self.assign_public_ip,
            "idempotency_token": self.idempotency_token,
        }


@dataclass(frozen=True, slots=True)
class LaunchOutcome:
    """Result of a completed provisioning run."""

    succeeded: bool
    instance: InstanceInfo | None = None
    vnic: VnicInfo | None = None
    reason: str = ""
    attempts: int = 0
    rounds: int = 0
    already_existed: bool = False
    observations: list[CapacityObservation] = field(default_factory=list)

    # Distinguishes "no capacity within the budget" (a normal, retry-later
    # outcome) from "stopped because something is wrong". They must not share an
    # exit code: a systemd unit that treats capacity exhaustion as success would
    # otherwise silently swallow a permission or quota failure too.
    fatal: bool = False
    error_category: str | None = None
