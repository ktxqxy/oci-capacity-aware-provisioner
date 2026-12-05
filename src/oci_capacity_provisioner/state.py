"""Durable run state and idempotency-token derivation.

State exists for one reason: a launch that times out may still have created an
instance. Local state alone is never trusted to answer that — the Compute API
is — but state records *what to ask about*: which display name, which token,
which availability domain was in flight.

Full request identity and tokens belong only in this owner-restricted journal.
SSH public key material is represented by SHA256, never persisted verbatim.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from oci_capacity_provisioner.constants import (
    STATE_SCHEMA_VERSION as STATE_SCHEMA_VERSION,  # noqa: PLC0414 - typed public re-export
)
from oci_capacity_provisioner.constants import default_state_dir
from oci_capacity_provisioner.errors import RequestOutcomeUnknown, StateIntegrityError
from oci_capacity_provisioner.identity_encoding import sha256_utf8
from oci_capacity_provisioner.models import LaunchRequest, ProvisionerConfig
from oci_capacity_provisioner.redaction import mask_request_id
from oci_capacity_provisioner.validators import read_ssh_public_key

# Version 1 omitted the pre-send journal and SSH identity. It cannot establish
# absence of an unresolved request and must be explicitly reviewed, not reset.
_UNRESOLVED: Final = frozenset({"PREPARED", "UNKNOWN", "ACCEPTED"})
_PENDING_STATUSES: Final = _UNRESOLVED | {"NOT_ACCEPTED", "SUCCEEDED"}

# OCI accepts up to 64 characters for opc-retry-token. Staying well under that
# keeps room for the prefix and avoids any server-side truncation surprises.
_TOKEN_LENGTH: Final = 40
_TOKEN_PREFIX: Final = "ocap-"  # noqa: S105 - a token *prefix*, not a secret

# Rotate aged tokens only after explicit non-acceptance. An unresolved request
# keeps its original token forever locally, regardless of OCI's token lifetime.
TOKEN_MAX_AGE_SECONDS: Final = 20 * 3600


def utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment else None


def canonical_request_identity(
    config: ProvisionerConfig, image_id: str, ssh_authorized_keys: str
) -> dict[str, Any]:
    """Canonical request body identity, excluding the per-attempt AD and token."""
    return {
        "region": config.oci.region,
        "compartment_id": config.oci.compartment_id,
        "subnet_id": config.oci.subnet_id,
        "display_name": config.instance.display_name,
        "shape": config.instance.shape,
        "ocpus": config.instance.ocpus,
        "memory_gb": config.instance.memory_gb,
        "boot_volume_gb": config.instance.boot_volume_gb,
        "assign_public_ip": config.instance.assign_public_ip,
        "image_id": image_id,
        "ssh_public_key_sha256": sha256_utf8(ssh_authorized_keys),
    }


def _identity_digest(identity: dict[str, Any]) -> str:
    return sha256_utf8(json.dumps(identity, sort_keys=True, separators=(",", ":")))


def request_fingerprint(
    config: ProvisionerConfig, image_id: str, ssh_authorized_keys: str | None = None
) -> str:
    """Stable hash of everything that makes a launch request *this* request.

    Two runs with the same fingerprint are the same logical request, so they may
    share an idempotency token; anything that changes the resulting instance
    changes the fingerprint and therefore the token.
    """
    # The optional argument preserves the old two-argument API for preflight
    # callers. This reads only the configured validated PUBLIC key, never OCI
    # credentials. The engine passes its already validated key explicitly.
    key = ssh_authorized_keys
    if key is None:
        key = read_ssh_public_key(config.instance.ssh_public_key_file)
    return _identity_digest(canonical_request_identity(config, image_id, key))


def build_idempotency_token(fingerprint: str, availability_domain: str, epoch: int) -> str:
    """Derive the ``opc-retry-token`` for one (request, AD, epoch) triple.

    The availability domain is part of the input because OCI invalidates a retry
    token when it is presented with a materially different request body; reusing
    one token across domains would earn an ``InvalidatedRetryToken``.

    ``epoch`` may be bumped only when there is no unresolved/created task.
    A timeout is never permission to rotate or even repeat a launch.
    """
    material = f"{fingerprint}|{availability_domain}|{epoch}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"{_TOKEN_PREFIX}{digest[: _TOKEN_LENGTH - len(_TOKEN_PREFIX)]}"


@dataclass(slots=True)
class RunState:
    """Everything worth remembering between attempts and between runs."""

    schema_version: int = STATE_SCHEMA_VERSION
    fingerprint: str = ""
    display_name: str = ""
    region: str = ""
    compartment_id: str = ""
    resolved_image_id: str = ""
    pid: int = field(default_factory=os.getpid)
    hostname: str = ""
    started_at: str | None = None
    updated_at: str | None = None
    last_attempt_at: str | None = None
    last_availability_domain: str | None = None
    last_error_category: str | None = None
    last_request_id: str | None = None
    token_epoch: int = 0
    token_issued_at: str | None = None
    attempts: int = 0
    rounds: int = 0
    instance_id: str | None = None
    terminal_reason: str | None = None
    request_identity: dict[str, Any] = field(default_factory=dict, repr=False)
    pending: dict[str, Any] | None = field(default=None, repr=False)
    pending_history: list[dict[str, Any]] = field(default_factory=list, repr=False)

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RunState:
        """Validate strictly. Unknown/missing fields may hide a pending launch."""
        if not isinstance(payload, dict) or payload.get("schema_version") != STATE_SCHEMA_VERSION:
            raise StateIntegrityError("Incompatible state schema; manual review required.")
        known = set(cls.__dataclass_fields__)
        if set(payload) != known:
            raise StateIntegrityError("Incomplete or unrecognised state fields; refusing reset.")
        for name in ("schema_version", "pid", "token_epoch", "attempts", "rounds"):
            if type(payload[name]) is not int or payload[name] < 0:
                raise StateIntegrityError("Invalid state counter.")
        for name in (
            "fingerprint", "display_name", "region", "compartment_id",
            "resolved_image_id", "hostname",
        ):
            if not isinstance(payload[name], str):
                raise StateIntegrityError("Invalid state identity field.")
        for name in (
            "started_at", "updated_at", "last_attempt_at", "token_issued_at",
            "last_availability_domain", "last_error_category", "last_request_id",
            "instance_id", "terminal_reason",
        ):
            value = payload[name]
            if value is not None and (not isinstance(value, str) or not value):
                raise StateIntegrityError("Invalid optional state field.")
        for name in ("started_at", "updated_at", "last_attempt_at", "token_issued_at"):
            if payload[name] is not None:
                _validate_timestamp(payload[name])
        if not isinstance(payload["request_identity"], dict):
            raise StateIntegrityError("Invalid canonical request identity.")
        state = cls(**payload)
        if state.request_identity:
            if set(state.request_identity) != {
                "region", "compartment_id", "subnet_id", "display_name", "shape",
                "ocpus", "memory_gb", "boot_volume_gb", "assign_public_ip",
                "image_id", "ssh_public_key_sha256",
            } or _identity_digest(state.request_identity) != state.fingerprint:
                raise StateIntegrityError("Canonical request fingerprint mismatch.")
            identity = state.request_identity
            if any(
                not isinstance(identity[name], str) or not identity[name]
                for name in (
                    "region", "compartment_id", "subnet_id", "display_name", "shape",
                    "image_id", "ssh_public_key_sha256",
                )
            ) or any(
                type(identity[name]) is not int or identity[name] <= 0
                for name in ("ocpus", "memory_gb", "boot_volume_gb")
            ) or type(identity["assign_public_ip"]) is not bool:
                raise StateIntegrityError("Invalid canonical request field types.")
            if (
                identity["region"] != state.region
                or identity["compartment_id"] != state.compartment_id
                or identity["display_name"] != state.display_name
                or identity["image_id"] != state.resolved_image_id
            ):
                raise StateIntegrityError("State summary and canonical identity disagree.")
        if not isinstance(state.pending_history, list):
            raise StateIntegrityError("Invalid pending history.")
        journals = list(state.pending_history)
        if state.pending is not None:
            journals.append(state.pending)
        for pending in journals:
            state._validate_pending(pending)
        if any(pending["status"] != "NOT_ACCEPTED" for pending in state.pending_history):
            raise StateIntegrityError("Unresolved journal cannot be hidden in history.")
        if state.attempts and not state.pending:
            raise StateIntegrityError("Attempt history without a launch journal.")
        if state.instance_id and (
            not state.pending or state.pending["status"] not in {"ACCEPTED", "SUCCEEDED"}
        ):
            raise StateIntegrityError("Recorded instance without an accepted launch journal.")
        if (
            state.pending
            and state.pending["status"] in {"ACCEPTED", "SUCCEEDED"}
            and not state.instance_id
        ):
            raise StateIntegrityError("Accepted or successful journal has no instance identity.")
        return state

    def _validate_pending(self, pending: Any) -> None:
        if not isinstance(pending, dict) or set(pending) != {
            "identity", "availability_domain", "token", "issued_at", "status",
        }:
            raise StateIntegrityError("Invalid pending journal fields.")
        if (
            not isinstance(pending["status"], str)
            or pending["status"] not in _PENDING_STATUSES
            or pending["identity"] != self.request_identity
            or not self.request_identity
            or not isinstance(pending["availability_domain"], str)
            or not pending["availability_domain"]
            or not isinstance(pending["token"], str)
            or not pending["token"]
        ):
            raise StateIntegrityError("Invalid pending journal identity.")
        _validate_timestamp(pending["issued_at"])

    @property
    def unresolved(self) -> bool:
        return self.pending is not None and self.pending["status"] in _UNRESOLVED

    @property
    def blocks_new_task(self) -> bool:
        """Whether unresolved or created identity forbids another logical task."""
        return (
            self.unresolved
            or (self.pending is not None and self.pending["status"] == "SUCCEEDED")
            or self.instance_id is not None
            or self.terminal_reason in {"identity_unconfirmed", "unknown_outcome"}
        )

    def prepare_launch(self, request: LaunchRequest, now: datetime | None = None) -> None:
        """Record an in-flight request BEFORE sending; a crash means UNKNOWN."""
        if self.blocks_new_task:
            raise RequestOutcomeUnknown()
        body = asdict(request)
        body.pop("idempotency_token")
        body.pop("availability_domain")
        body["region"] = self.region
        key = body.pop("ssh_authorized_keys")
        body["ssh_public_key_sha256"] = sha256_utf8(key)
        if body != self.request_identity or _identity_digest(body) != self.fingerprint:
            raise StateIntegrityError("Launch body differs from the canonical request identity.")
        if self.pending:
            self.pending_history.append(dict(self.pending))
        self.pending = {
            "identity": dict(body),
            "availability_domain": request.availability_domain,
            "token": request.idempotency_token,
            "issued_at": _iso(now or utc_now()),
            "status": "PREPARED",
        }
        self.record_attempt(request.availability_domain, now=now)

    def mark_pending(self, status: str) -> None:
        """Apply only conservative journal transitions, retaining unknown results."""
        if self.pending is None or status not in _PENDING_STATUSES:
            raise StateIntegrityError("Missing journal or invalid launch transition.")
        allowed = {
            "PREPARED": {"UNKNOWN", "NOT_ACCEPTED", "ACCEPTED"},
            "UNKNOWN": {"UNKNOWN", "ACCEPTED"},
            "ACCEPTED": {"ACCEPTED", "SUCCEEDED"},
            "NOT_ACCEPTED": {"NOT_ACCEPTED"},
            "SUCCEEDED": {"SUCCEEDED"},
        }
        if status not in allowed[self.pending["status"]]:
            raise RequestOutcomeUnknown("Cannot discard an unresolved or accepted launch journal.")
        self.pending["status"] = status
        self.updated_at = _iso(utc_now())

    # -- token management -------------------------------------------------

    def token_expired(self, now: datetime | None = None) -> bool:
        if not self.token_issued_at:
            return True
        try:
            issued = datetime.fromisoformat(self.token_issued_at)
        except (ValueError, TypeError):
            return True
        if issued.tzinfo is None:
            # A hand-edited or foreign-written state file can carry a naive
            # timestamp; subtracting it from an aware one raises TypeError.
            # Assume UTC rather than crashing a run over a bookkeeping field.
            issued = issued.replace(tzinfo=UTC)
        moment = now or utc_now()
        try:
            return (moment - issued).total_seconds() >= TOKEN_MAX_AGE_SECONDS
        except (TypeError, OverflowError):
            return True

    def rotate_token(self, now: datetime | None = None) -> None:
        """Abandon the current token generation and start a new one."""
        if self.blocks_new_task:
            raise RequestOutcomeUnknown("Cannot rotate a token for an unresolved or created task.")
        self.token_epoch += 1
        self.token_issued_at = _iso(now or utc_now())

    def ensure_token_epoch(self, now: datetime | None = None) -> None:
        """Refresh the token generation if it has aged out."""
        if not self.blocks_new_task and self.token_expired(now):
            self.rotate_token(now)

    def token_for(self, availability_domain: str) -> str:
        if self.unresolved:
            pending = self.pending
            if pending is None:
                raise StateIntegrityError("Unresolved task has no pending journal.")
            if availability_domain != pending["availability_domain"]:
                raise RequestOutcomeUnknown("Cannot change AD for an unresolved launch.")
            return str(pending["token"])
        return build_idempotency_token(self.fingerprint, availability_domain, self.token_epoch)

    # -- bookkeeping ------------------------------------------------------

    def record_attempt(
        self,
        availability_domain: str,
        *,
        error_category: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> None:
        moment = now or utc_now()
        self.attempts += 1
        self.last_attempt_at = _iso(moment)
        self.last_availability_domain = availability_domain
        self.last_error_category = error_category
        self.last_request_id = mask_request_id(request_id) if request_id else None
        self.updated_at = _iso(moment)

    def record_success(self, instance_id: str, now: datetime | None = None) -> None:
        moment = now or utc_now()
        self.instance_id = instance_id
        self.terminal_reason = "succeeded"
        if self.pending:
            self.mark_pending("SUCCEEDED")
        self.updated_at = _iso(moment)

    def record_terminal(self, reason: str, now: datetime | None = None) -> None:
        self.terminal_reason = reason
        self.updated_at = _iso(now or utc_now())


def _validate_timestamp(value: Any) -> None:
    try:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            raise ValueError("timezone required")
    except (ValueError, TypeError) as exc:
        raise StateIntegrityError("Invalid journal timestamp; manual review required.") from exc


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _durable_mkdir(directory: Path) -> None:
    """Create each missing level and persist its entry in the containing parent."""
    missing: list[Path] = []
    ancestor = directory
    while not ancestor.exists():
        if ancestor.is_symlink():
            raise StateIntegrityError("Refusing a symlink directory.")
        missing.append(ancestor)
        ancestor = ancestor.parent
    if ancestor.is_symlink() or not ancestor.is_dir():
        raise StateIntegrityError("Invalid state directory ancestor.")
    for level in reversed(missing):
        level.mkdir(mode=0o700)
        _fsync_directory(level.parent)


def _strict_json(text: str) -> Any:
    """Decode journal JSON without accepting duplicate object fields."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Build one JSON object, rejecting any duplicate key instead of overwriting."""
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StateIntegrityError("Duplicate JSON field in state journal.")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_object)


class StateStore:
    """Reads and writes :class:`RunState` atomically.

    One file per logical request, so two different display names on the same
    machine keep independent histories.
    """

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or default_state_dir()

    def path_for(self, fingerprint: str) -> Path:
        if not isinstance(fingerprint, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,64}", fingerprint
        ):
            raise StateIntegrityError("Unsafe or missing journal fingerprint.")
        return self.directory / "runs" / f"{fingerprint[:16]}.json"

    def load(self, fingerprint: str) -> RunState:
        path = self.path_for(fingerprint)
        if not path.exists() and not path.is_symlink():
            return RunState(fingerprint=fingerprint)
        return self._read(path, fingerprint)

    def _read(self, path: Path, fingerprint: str | None = None) -> RunState:
        if path.is_symlink() or not path.is_file():
            raise StateIntegrityError("State path is not a regular journal file.")
        try:
            payload = _strict_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StateIntegrityError("Cannot read state journal; refusing reset.") from exc
        state = RunState.from_dict(payload)
        if fingerprint is not None and state.fingerprint != fingerprint:
            raise StateIntegrityError("State file fingerprint mismatch.")
        if self.path_for(state.fingerprint) != path:
            raise StateIntegrityError("State filename does not match its identity.")
        return state

    @property
    def pending_path(self) -> Path:
        return self.directory / "pending.json"

    def states(self) -> list[RunState]:
        """Global fail-closed scan: config changes cannot select a fresh file."""
        runs = self.directory / "runs"
        if runs.is_symlink() or self.directory.is_symlink():
            raise StateIntegrityError("State directory must not be a symlink.")
        if runs.exists() and not runs.is_dir():
            raise StateIntegrityError("State runs path must be a directory.")
        try:
            paths = sorted(runs.iterdir()) if runs.exists() else []
            states = [self._read(path) for path in paths if path.suffix == ".json"]
            temporary = [path for path in paths if path.suffix == ".tmp"]
            if self.directory.exists():
                temporary.extend(
                    path for path in self.directory.iterdir() if path.suffix == ".tmp"
                )
        except OSError as exc:
            raise StateIntegrityError("Cannot enumerate state journals.") from exc
        if temporary:
            raise StateIntegrityError("Incomplete journal write; manual review required.")
        if self.pending_path.exists() or self.pending_path.is_symlink():
            try:
                if self.pending_path.is_symlink():
                    raise ValueError("symlink")
                marker = _strict_json(self.pending_path.read_text(encoding="utf-8"))
                if not isinstance(marker, dict) or set(marker) != {"schema_version", "fingerprint"}:
                    raise ValueError("marker")
                if marker["schema_version"] != STATE_SCHEMA_VERSION or not any(
                    state.fingerprint == marker["fingerprint"] and state.blocks_new_task
                    for state in states
                ):
                    raise ValueError("missing pending state")
            except (OSError, ValueError) as exc:
                raise StateIntegrityError("Global pending marker cannot be reconciled.") from exc
        return states

    def assert_task_identity(self, fingerprint: str) -> None:
        """Reject configuration changes while any other task blocks creation."""
        if any(
            state.blocks_new_task and state.fingerprint != fingerprint for state in self.states()
        ):
            raise RequestOutcomeUnknown(
                "Another pending or created task blocks this configuration."
            )

    def _atomic_write(self, path: Path, payload: dict[str, Any]) -> None:
        if self.directory.is_symlink() or path.parent.is_symlink() or path.is_symlink():
            raise StateIntegrityError("Refusing a symlink journal path.")
        _durable_mkdir(self.directory)
        self.directory.chmod(0o700)
        _durable_mkdir(path.parent)
        path.parent.chmod(0o700)
        # Persist newly created directory entries as well as the final rename.
        _fsync_directory(self.directory.parent)
        _fsync_directory(self.directory)
        fd, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            _fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, state: RunState) -> Path:
        """Durably persist marker, file contents and rename before LaunchInstance."""
        path = self.path_for(state.fingerprint)
        state.updated_at = _iso(utc_now())
        try:
            # All CLI writers hold RunLock. This monotonic check additionally
            # refuses a previously loaded object overwriting newer journal facts.
            if path.exists():
                current = self._read(path, state.fingerprint)
                if state.attempts < current.attempts or (
                    current.instance_id is not None and state.instance_id != current.instance_id
                ):
                    raise StateIntegrityError("Stale state write would erase request history.")
                if current.blocks_new_task:
                    if current.pending is None:
                        if (
                            state.pending is not None
                            or not state.blocks_new_task
                            or state.request_identity != current.request_identity
                        ):
                            raise StateIntegrityError("State write would clear a blocked identity.")
                    elif state.pending is None:
                        raise StateIntegrityError("Stale state write would erase pending identity.")
                    else:
                        old = {
                            key: value for key, value in current.pending.items() if key != "status"
                        }
                        new = {
                            key: value for key, value in state.pending.items() if key != "status"
                        }
                        if old != new:
                            raise StateIntegrityError(
                                "State write would replace an unresolved request."
                            )
                        if current.pending["status"] != state.pending["status"]:
                            current.mark_pending(state.pending["status"])
            if self.pending_path.is_symlink():
                raise StateIntegrityError("Refusing a symlink global pending marker.")
            if self.pending_path.exists():
                marker = _strict_json(self.pending_path.read_text(encoding="utf-8"))
                if not isinstance(marker, dict) or marker.get("fingerprint") != state.fingerprint:
                    raise RequestOutcomeUnknown(
                        "A different global pending task blocks this write."
                    )
            # Marker first: losing the per-request file cannot silently erase pending.
            if state.blocks_new_task:
                self._atomic_write(self.pending_path, {
                    "schema_version": STATE_SCHEMA_VERSION, "fingerprint": state.fingerprint,
                })
            self._atomic_write(path, state.to_dict())
            if not state.blocks_new_task and self.pending_path.exists():
                self.pending_path.unlink()
                _fsync_directory(self.directory)
        except (OSError, ValueError) as exc:
            raise StateIntegrityError(
                "Durable journal write failed; no further launch is safe."
            ) from exc
        return path

    def clear(self, fingerprint: str) -> None:
        if self.load(fingerprint).blocks_new_task:
            raise RequestOutcomeUnknown("Cannot clear a pending or created task.")
        self.path_for(fingerprint).unlink(missing_ok=True)


def initialise_state(
    store: StateStore,
    config: ProvisionerConfig,
    image_id: str,
    *,
    hostname: str = "",
    ssh_authorized_keys: str | None = None,
) -> RunState:
    """Load or create the state for this logical request and stamp the run."""
    key = ssh_authorized_keys
    if key is None:
        key = read_ssh_public_key(config.instance.ssh_public_key_file)
    fingerprint = request_fingerprint(config, image_id, key)
    store.assert_task_identity(fingerprint)
    state = store.load(fingerprint)
    state.fingerprint = fingerprint
    state.display_name = config.instance.display_name
    state.region = config.oci.region
    state.compartment_id = config.oci.compartment_id
    state.resolved_image_id = image_id
    state.request_identity = canonical_request_identity(config, image_id, key)
    state.pid = os.getpid()
    state.hostname = hostname
    state.started_at = _iso(utc_now())
    if not state.blocks_new_task:
        state.terminal_reason = None
    state.rounds = 0
    state.ensure_token_epoch()
    return state


def launch_request_from(
    config: ProvisionerConfig,
    *,
    availability_domain: str,
    image_id: str,
    ssh_authorized_keys: str,
    state: RunState,
) -> LaunchRequest:
    """Assemble the exact request that will be sent for this attempt."""
    return LaunchRequest(
        display_name=config.instance.display_name,
        availability_domain=availability_domain,
        compartment_id=config.oci.compartment_id,
        subnet_id=config.oci.subnet_id,
        image_id=image_id,
        shape=config.instance.shape,
        ocpus=config.instance.ocpus,
        memory_gb=config.instance.memory_gb,
        boot_volume_gb=config.instance.boot_volume_gb,
        assign_public_ip=config.instance.assign_public_ip,
        ssh_authorized_keys=ssh_authorized_keys,
        idempotency_token=state.token_for(availability_domain),
    )
