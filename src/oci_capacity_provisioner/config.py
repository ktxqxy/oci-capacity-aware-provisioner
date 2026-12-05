"""Configuration discovery, layering, and serialisation.

Precedence, highest first:

1. CLI flags
2. environment variables
3. ``config.toml``
4. built-in defaults

The layering is applied to the raw mapping *before* validation so that a value
supplied by any layer is validated identically — an OCID passed with ``--subnet-id``
gets the same shape check as one written in the file.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from oci_capacity_provisioner.constants import (
    APP_NAME,
    CLI_NAME,
    DEFAULT_CONFIG_FILENAME,
    ENV_COMPARTMENT_ID,
    ENV_CONFIG_PATH,
    ENV_IMAGE_ID,
    ENV_PROFILE,
    ENV_REGION,
    ENV_SSH_PUBLIC_KEY_PATH,
    ENV_SUBNET_ID,
    ENV_WEBHOOK_URL,
)
from oci_capacity_provisioner.errors import ConfigError
from oci_capacity_provisioner.models import ProvisionerConfig

# Mapping of environment variable -> (section, key) in the config document.
_ENV_TO_FIELD: dict[str, tuple[str, str]] = {
    ENV_PROFILE: ("oci", "profile"),
    ENV_REGION: ("oci", "region"),
    ENV_COMPARTMENT_ID: ("oci", "compartment_id"),
    ENV_SUBNET_ID: ("oci", "subnet_id"),
    ENV_IMAGE_ID: ("image", "image_id"),
    ENV_SSH_PUBLIC_KEY_PATH: ("instance", "ssh_public_key_path"),
}


@dataclass(frozen=True, slots=True)
class CliOverrides:
    """Values supplied on the command line, highest precedence.

    ``None`` means "not supplied" so that an explicit ``--assign-public-ip false``
    is distinguishable from the flag being absent.
    """

    profile: str | None = None
    region: str | None = None
    compartment_id: str | None = None
    subnet_id: str | None = None
    image_id: str | None = None
    display_name: str | None = None
    ssh_public_key_path: str | None = None
    ocpus: int | None = None
    memory_gb: int | None = None
    boot_volume_gb: int | None = None
    assign_public_ip: bool | None = None
    interval_seconds: int | None = None
    max_runtime_hours: float | None = None
    availability_domains: list[str] | None = None
    log_level: str | None = None
    json_log_path: str | None = None

    def as_field_map(self) -> dict[tuple[str, str], Any]:
        """Return only the supplied values, keyed by ``(section, key)``."""
        mapping: dict[tuple[str, str], Any] = {
            ("oci", "profile"): self.profile,
            ("oci", "region"): self.region,
            ("oci", "compartment_id"): self.compartment_id,
            ("oci", "subnet_id"): self.subnet_id,
            ("image", "image_id"): self.image_id,
            ("instance", "display_name"): self.display_name,
            ("instance", "ssh_public_key_path"): self.ssh_public_key_path,
            ("instance", "ocpus"): self.ocpus,
            ("instance", "memory_gb"): self.memory_gb,
            ("instance", "boot_volume_gb"): self.boot_volume_gb,
            ("instance", "assign_public_ip"): self.assign_public_ip,
            ("retry", "interval_seconds"): self.interval_seconds,
            ("retry", "max_runtime_hours"): self.max_runtime_hours,
            ("retry", "availability_domains"): self.availability_domains,
            ("logging", "level"): self.log_level,
            ("logging", "json_log_path"): self.json_log_path,
        }
        return {key: value for key, value in mapping.items() if value is not None}


def candidate_config_paths() -> list[Path]:
    """Return the search order used when no path is given explicitly."""
    paths: list[Path] = []
    env_path = os.environ.get(ENV_CONFIG_PATH)
    if env_path:
        paths.append(Path(env_path).expanduser())
    paths.append(Path.cwd() / DEFAULT_CONFIG_FILENAME)
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config).expanduser() if xdg_config else Path.home() / ".config"
    paths.append(base / APP_NAME / DEFAULT_CONFIG_FILENAME)
    return paths


def resolve_config_path(explicit: Path | None = None) -> Path | None:
    """Find the config file to use, or ``None`` when none exists.

    An explicitly supplied path that does not exist is an error rather than a
    silent fallback: the user asked for a specific file.
    """
    if explicit is not None:
        expanded = explicit.expanduser()
        if not expanded.is_file():
            raise ConfigError(
                f"Config file not found: {expanded}",
                remedy=f"Create it with `{CLI_NAME} init`, or pass a different --config path.",
            )
        return expanded
    for candidate in candidate_config_paths():
        if candidate.is_file():
            return candidate
    return None


def default_config_write_path() -> Path:
    """Where ``init`` writes when the user does not choose a location."""
    env_path = os.environ.get(ENV_CONFIG_PATH)
    if env_path:
        return Path(env_path).expanduser()
    return Path.cwd() / DEFAULT_CONFIG_FILENAME


def read_config_document(path: Path) -> dict[str, Any]:
    """Parse a TOML config file into a plain mapping."""
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"Could not read config file {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"Config file {path} is not valid TOML: {exc}",
            remedy="Check for unquoted strings or a missing closing bracket.",
        ) from exc


def _set_field(document: MutableMapping[str, Any], section: str, key: str, value: Any) -> None:
    bucket = document.setdefault(section, {})
    if not isinstance(bucket, dict):
        raise ConfigError(
            f"Config section [{section}] must be a table, got {type(bucket).__name__}"
        )
    bucket[key] = value


def apply_env_overrides(
    document: MutableMapping[str, Any], environ: Mapping[str, str] | None = None
) -> MutableMapping[str, Any]:
    """Overlay environment variables onto a parsed config document."""
    env = os.environ if environ is None else environ
    for var, (section, key) in _ENV_TO_FIELD.items():
        raw = env.get(var)
        if raw is not None and raw != "":
            _set_field(document, section, key, raw)
    return document


def apply_cli_overrides(
    document: MutableMapping[str, Any], overrides: CliOverrides
) -> MutableMapping[str, Any]:
    """Overlay CLI flags onto a parsed config document."""
    for (section, key), value in overrides.as_field_map().items():
        _set_field(document, section, key, value)
    return document


def _format_validation_error(exc: ValidationError, path: Path | None) -> str:
    where = f" in {path}" if path else ""
    lines = [f"Configuration is invalid{where}:"]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  - {location}: {error['msg']}")
    return "\n".join(lines)


def build_config(
    document: Mapping[str, Any] | None = None,
    *,
    overrides: CliOverrides | None = None,
    environ: Mapping[str, str] | None = None,
    source_path: Path | None = None,
) -> ProvisionerConfig:
    """Layer defaults, file, environment, and CLI values into a validated config."""
    merged: dict[str, Any] = {
        section: dict(values) if isinstance(values, dict) else values
        for section, values in (document or {}).items()
    }
    apply_env_overrides(merged, environ)
    if overrides is not None:
        apply_cli_overrides(merged, overrides)

    env = os.environ if environ is None else environ
    webhook_url = env.get(ENV_WEBHOOK_URL) or None

    try:
        config = ProvisionerConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, source_path)) from exc

    return config.model_copy(update={"source_path": source_path, "webhook_url": webhook_url})


def load_config(
    explicit_path: Path | None = None,
    *,
    overrides: CliOverrides | None = None,
    environ: Mapping[str, str] | None = None,
    require_file: bool = True,
) -> ProvisionerConfig:
    """Locate, parse, layer, and validate the configuration.

    With ``require_file=False`` a missing file is not an error, which lets
    ``doctor`` explain what is wrong instead of refusing to start.
    """
    path = resolve_config_path(explicit_path)
    if path is None:
        if require_file:
            searched = "\n".join(f"  - {candidate}" for candidate in candidate_config_paths())
            raise ConfigError(
                f"No config file found. Searched:\n{searched}",
                remedy="Run `oci-capacity-provisioner init` to create one.",
            )
        document: dict[str, Any] = {}
    else:
        document = read_config_document(path)

    return build_config(document, overrides=overrides, environ=environ, source_path=path)


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def render_config_toml(config: ProvisionerConfig) -> str:
    """Render a config back to annotated TOML.

    Written by hand rather than via a TOML serialiser so the generated file
    keeps its explanatory comments — the file is meant to be read and edited.
    """
    inst = config.instance
    retry = config.retry
    lines = [
        "# Configuration for oci-capacity-provisioner.",
        "# Values here are overridden by environment variables, which are in turn",
        "# overridden by CLI flags. See README.md for the full precedence table.",
        "#",
        "# This file may contain OCIDs. OCIDs are identifiers, not secrets, but they",
        "# identify your tenancy: keep the file out of version control.",
        "",
        "[oci]",
        f"profile = {_toml_value(config.oci.profile)}",
        f"expected_tenancy_id = {_toml_value(config.oci.expected_tenancy_id)}",
        f"config_file = {_toml_value(config.oci.config_file)}",
        f"region = {_toml_value(config.oci.region)}",
        f"compartment_id = {_toml_value(config.oci.compartment_id)}",
        f"subnet_id = {_toml_value(config.oci.subnet_id)}",
        "",
        "[image]",
        "# Leave image_id empty to resolve the newest matching Arm platform image",
        "# at launch time. That keeps this file portable across regions.",
        f"image_id = {_toml_value(config.image.image_id)}",
        f"operating_system = {_toml_value(config.image.operating_system)}",
        f"operating_system_version = {_toml_value(config.image.operating_system_version)}",
        f"architecture = {_toml_value(config.image.architecture)}",
        f"prefer_latest = {_toml_value(config.image.prefer_latest)}",
        "",
        "[instance]",
        f"display_name = {_toml_value(inst.display_name)}",
        "# The shape allowlist has exactly one entry. There is no fallback shape.",
        f"shape = {_toml_value(inst.shape)}",
        f"ocpus = {_toml_value(inst.ocpus)}",
        f"memory_gb = {_toml_value(inst.memory_gb)}",
        f"boot_volume_gb = {_toml_value(inst.boot_volume_gb)}",
        f"assign_public_ip = {_toml_value(inst.assign_public_ip)}",
        f"ssh_public_key_path = {_toml_value(inst.ssh_public_key_path)}",
        "",
        "[retry]",
        "# interval_seconds has a hard floor of 300. Polling faster does not make",
        "# capacity appear sooner and risks throttling the whole tenancy.",
        f"interval_seconds = {_toml_value(retry.interval_seconds)}",
        f"max_runtime_hours = {_toml_value(retry.max_runtime_hours)}",
        f"jitter_seconds = {_toml_value(retry.jitter_seconds)}",
        "# Empty list means: discover the region's availability domains at runtime.",
        f"availability_domains = {_toml_value(retry.availability_domains)}",
        "",
        "[logging]",
        f"level = {_toml_value(config.logging.level)}",
        f"json_log_path = {_toml_value(config.logging.json_log_path)}",
        "",
        "[notification]",
        "# The webhook URL is read from OCI_CAPACITY_WEBHOOK_URL, never from this",
        "# file, because it often embeds a secret.",
        f"enabled = {_toml_value(config.notification.enabled)}",
        f"timeout_seconds = {_toml_value(config.notification.timeout_seconds)}",
        f"notify_on_success = {_toml_value(config.notification.notify_on_success)}",
        f"notify_on_fatal = {_toml_value(config.notification.notify_on_fatal)}",
        f"notify_on_timeout = {_toml_value(config.notification.notify_on_timeout)}",
        "",
    ]
    return "\n".join(lines)


def write_config(config: ProvisionerConfig, path: Path) -> None:
    """Write the config to ``path`` with owner-only permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_config_toml(config), encoding="utf-8")
    path.chmod(0o600)
