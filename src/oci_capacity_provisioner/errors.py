"""Application exceptions and OCI error classification.

Classification is the safety-critical part of this project. Treating a fatal
error (bad permissions, exhausted service limits, billing problems) as
retryable would turn the tool into exactly the kind of hammering loop it exists
to avoid; treating a capacity shortage as fatal would make it useless.

Decisions are therefore made on the *combination* of exception type, HTTP
status, and the OCI service error ``code`` — never on a message substring
alone. Message text is consulted only to disambiguate codes that OCI reuses for
several conditions (notably HTTP 500 / ``InternalError``, which is what a
temporary Ampere host-capacity shortage surfaces as). Anything unrecognised is
fatal by default.
"""

from __future__ import annotations

import re
import socket
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final

from oci_capacity_provisioner.constants import ExitCode
from oci_capacity_provisioner.redaction import mask_request_id, redact_text

# ---------------------------------------------------------------------------
# Application exceptions
# ---------------------------------------------------------------------------


class ProvisionerError(Exception):
    """Base class for errors this tool raises deliberately.

    Carries an exit code and an optional remedy so the CLI can print something
    actionable instead of a traceback.
    """

    exit_code: ExitCode = ExitCode.FATAL

    def __init__(self, message: str, *, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy


class ConfigError(ProvisionerError):
    """The configuration is missing, unparseable, or fails static validation."""

    exit_code = ExitCode.CONFIG_ERROR


class PrecheckError(ProvisionerError):
    """A doctor check or guardrail refused to let the run proceed."""

    exit_code = ExitCode.PRECHECK_FAILED


class GuardrailViolation(PrecheckError):
    """The requested resources would exceed a non-negotiable policy ceiling."""


class LockHeldError(ProvisionerError):
    """Another provisioner process on this machine holds the lock."""

    exit_code = ExitCode.ALREADY_LOCKED


class OciCallError(ProvisionerError):
    """An OCI API call failed in a way the caller must handle explicitly."""


class RequestOutcomeUnknown(ProvisionerError):
    """A launch may have been accepted; its durable journal must not be retried."""

    def __init__(
        self, message: str = "Launch outcome is UNKNOWN; pending journal retained."
    ) -> None:
        super().__init__(
            message,
            remedy=(
                "Stop automatic launches. Obtain authorized, authoritative confirmation "
                "of the original request before changing its AD, configuration or token."
            ),
        )


class StateIntegrityError(PrecheckError):
    """State is missing, incompatible or corrupt; never reset it to bypass a gate."""


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


class ErrorCategory(StrEnum):
    """Why a call failed, in terms the retry loop understands."""

    CAPACITY = "CAPACITY"
    """Temporary host-capacity shortage. Rotate AD, then wait the long interval."""

    THROTTLE = "THROTTLE"
    """HTTP 429. Back off briefly and retry the same attempt."""

    TRANSIENT = "TRANSIENT"
    """Network blip or 5xx that is not a capacity shortage. Brief backoff."""

    TIMEOUT = "TIMEOUT"
    """The request did not complete. The instance may or may not exist: reconcile."""

    AUTH = "AUTH"
    """Signing, key, or credential failure."""

    PERMISSION = "PERMISSION"
    """IAM policy denies the call, or the resource is invisible to this principal."""

    NOT_FOUND = "NOT_FOUND"
    """A referenced compartment, subnet, or image does not exist."""

    QUOTA = "QUOTA"
    """Service limit or compartment quota exhausted. Waiting will not help."""

    BILLING = "BILLING"
    """Subscription, trial, or payment problem."""

    INVALID_REQUEST = "INVALID_REQUEST"
    """Malformed or rejected parameters, including invalid shape configuration."""

    CONFLICT = "CONFLICT"
    """Resource is in an incompatible state for the operation."""

    CONFIG = "CONFIG"
    """Local OCI SDK configuration or private key problem."""

    RETRY_TOKEN_INVALID = "RETRY_TOKEN_INVALID"  # noqa: S105 - an error category
    """An earlier request may exist. Reconcile; never rotate an unresolved token."""

    UNKNOWN = "UNKNOWN"
    """Unrecognised. Treated as fatal on purpose."""


_RETRYABLE_CATEGORIES: Final[frozenset[ErrorCategory]] = frozenset(
    {
        ErrorCategory.CAPACITY,
        ErrorCategory.THROTTLE,
        ErrorCategory.TRANSIENT,
    }
)

# Categories that mean "back off for a few seconds and try the same call again",
# as opposed to CAPACITY which means "rotate AD and wait the long interval".
_TRANSIENT_CATEGORIES: Final[frozenset[ErrorCategory]] = frozenset(
    {ErrorCategory.THROTTLE, ErrorCategory.TRANSIENT}
)


@dataclass(frozen=True, slots=True)
class ClassifiedError:
    """A failed API call, reduced to a retry decision plus safe log fields."""

    category: ErrorCategory
    retryable: bool
    status: int | None
    code: str | None
    message: str
    request_id: str | None
    exception_type: str

    @property
    def is_capacity(self) -> bool:
        return self.category is ErrorCategory.CAPACITY

    @property
    def is_transient(self) -> bool:
        return self.category in _TRANSIENT_CATEGORIES

    @property
    def needs_reconciliation(self) -> bool:
        """True when the launch may have succeeded despite the error.

        A timeout or a dropped connection after the request left the client is
        exactly the case where an instance can exist without the caller knowing.
        An invalidated retry token means an earlier request *did* reach the
        service, so it belongs here too.
        """
        return self.category in {
            ErrorCategory.TIMEOUT,
            ErrorCategory.TRANSIENT,
            ErrorCategory.RETRY_TOKEN_INVALID,
            ErrorCategory.UNKNOWN,
            ErrorCategory.AUTH,
        }

    @property
    def needs_token_rotation(self) -> bool:
        """Service token is invalid; NOT permission to rotate an unresolved launch."""
        return self.category is ErrorCategory.RETRY_TOKEN_INVALID

    def as_log_fields(self) -> dict[str, Any]:
        return {
            "error_category": str(self.category),
            "retryable": self.retryable,
            "status_code": self.status,
            "oci_error_code": self.code,
            "request_id": mask_request_id(self.request_id),
            "exception_type": self.exception_type,
            "error_message": redact_text(self.message),
        }


# Oracle's "Known Issues for Compute" page states that a launch blocked by a
# temporary shortage "fails with the error code InternalError and a message
# similar to Out of host capacity". Three things follow, and all three are
# encoded below:
#
#   * the service code is `InternalError`, which is *not* the documented
#     `InternalServerError` and does not appear in the common-errors table at
#     all, so a classifier keyed only on documented codes misses every capacity
#     failure;
#   * Oracle says "similar to", so the message is matched case-insensitively as
#     a substring rather than compared for equality;
#   * the accompanying HTTP status is not documented anywhere official (500 is
#     what real transcripts show), so status is used as corroboration and never
#     as the sole signal.
#
# Matching on the message only ever *narrows* an otherwise ambiguous code; it
# never widens a fatal error into a retryable one.
_CAPACITY_MESSAGE_RE: Final = re.compile(
    r"out of (host )?capacity"
    r"|insufficient (host )?capacity"
    r"|no (available )?capacity"
    r"|capacity (is )?(not available|unavailable)",
    re.IGNORECASE,
)

_BILLING_MESSAGE_RE: Final = re.compile(
    r"subscription|billing|payment|upgrade (is )?in progress|trial (has )?expired"
    r"|account is (not active|suspended)",
    re.IGNORECASE,
)

# HTTP status + service code pairs from the OCI API Errors reference.
_FATAL_CODE_CATEGORIES: Final[dict[str, ErrorCategory]] = {
    "NotAuthenticated": ErrorCategory.AUTH,
    "SignUpRequired": ErrorCategory.BILLING,
    "NotAuthorized": ErrorCategory.PERMISSION,
    "NotAuthorizedOrNotFound": ErrorCategory.PERMISSION,
    "NotAuthorizedOrResourceAlreadyExists": ErrorCategory.CONFLICT,
    "NotFound": ErrorCategory.NOT_FOUND,
    "InvalidParameter": ErrorCategory.INVALID_REQUEST,
    "CannotParseRequest": ErrorCategory.INVALID_REQUEST,
    "MissingParameter": ErrorCategory.INVALID_REQUEST,
    "InvalidatedRetryToken": ErrorCategory.RETRY_TOKEN_INVALID,
    "MethodNotAllowed": ErrorCategory.INVALID_REQUEST,
    "NotAllowed": ErrorCategory.PERMISSION,
    "ResourceLocked": ErrorCategory.CONFLICT,
    "ExternalServerIncorrectState": ErrorCategory.CONFLICT,
    "LimitExceeded": ErrorCategory.QUOTA,
    "QuotaExceeded": ErrorCategory.QUOTA,
    "ServiceLimitExceeded": ErrorCategory.QUOTA,
    "IncorrectState": ErrorCategory.CONFLICT,
    "Conflict": ErrorCategory.CONFLICT,
    "LockConflict": ErrorCategory.CONFLICT,
    "RelatedResourceNotAuthorizedOrNotFound": ErrorCategory.PERMISSION,
}

_THROTTLE_CODES: Final[frozenset[str]] = frozenset({"TooManyRequests", "Throttled"})

# `InternalError` is included here as the *non-capacity* fallback: the capacity
# check above claims it first whenever the message says so.
_TRANSIENT_CODES: Final[frozenset[str]] = frozenset(
    {
        "InternalError",
        "InternalServerError",
        "ServiceUnavailable",
        "ExternalServerUnreachable",
        "BadGateway",
        "GatewayTimeout",
    }
)

# Codes that must never be reinterpreted as a capacity shortage, no matter how
# the message is worded. Quota exhaustion in particular is often described in
# capacity-like language, and retrying it forever would be useless.
_NEVER_CAPACITY_CODES: Final[frozenset[str]] = frozenset(
    {"LimitExceeded", "QuotaExceeded", "ServiceLimitExceeded", "InvalidatedRetryToken"}
)

# Local SDK configuration failures, keyed by exception class name so that this
# module does not import the OCI SDK at type-check time.
_CONFIG_EXCEPTION_NAMES: Final[frozenset[str]] = frozenset(
    {
        "ConfigFileNotFound",
        "InvalidConfig",
        "InvalidKeyFilePath",
        "InvalidPrivateKey",
        "MissingPrivateKeyPassphrase",
        "ProfileNotFound",
        "InvalidResourcePrincipalArguments",
    }
)

_TIMEOUT_EXCEPTION_NAMES: Final[frozenset[str]] = frozenset(
    {
        "ConnectTimeout",
        "ReadTimeout",
        "Timeout",
        "RequestTimeout",
        "MaximumWaitTimeExceeded",
    }
)

_TRANSIENT_EXCEPTION_NAMES: Final[frozenset[str]] = frozenset(
    {
        "RequestException",
        "BaseRequestException",
        "ConnectionError",
        "ConnectionResetError",
        "RemoteDisconnected",
        "ProtocolError",
        "TransientServiceError",
        "SSLError",
        "ChunkedEncodingError",
        "NewConnectionError",
        "MaxRetryError",
    }
)


def _extract_service_error(exc: BaseException) -> tuple[int | None, str | None, str, str | None]:
    """Pull ``(status, code, message, request_id)`` off an OCI ``ServiceError``.

    Uses duck typing rather than an ``isinstance`` check against the SDK so that
    unit tests can exercise the classifier with lightweight stand-ins.
    """
    status = getattr(exc, "status", None)
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    request_id = getattr(exc, "request_id", None)
    if request_id is None:
        headers = getattr(exc, "headers", None)
        if isinstance(headers, dict):
            request_id = headers.get("opc-request-id") or headers.get("opc-request-Id")
    if isinstance(status, str) and status.isdigit():
        status = int(status)
    if not isinstance(status, int):
        status = None
    return (
        status,
        (str(code) if code else None),
        str(message),
        (str(request_id) if request_id else None),
    )


def _exception_names(exc: BaseException) -> set[str]:
    """Return the exception's class name plus every base class name."""
    return {cls.__name__ for cls in type(exc).__mro__}


def _classify_service_error(status: int | None, code: str | None, message: str) -> ErrorCategory:
    """Map an OCI service error onto a category.

    Order matters: capacity detection runs before the generic 5xx rule because
    OCI reports host-capacity shortages as ``500 InternalError``.
    """
    capacity_worded = bool(_CAPACITY_MESSAGE_RE.search(message))

    # Quota and billing are fatal even when worded like capacity, because
    # "you may not have more" is not "there is none right now".
    if code in {"LimitExceeded", "QuotaExceeded", "ServiceLimitExceeded"}:
        return ErrorCategory.QUOTA
    if _BILLING_MESSAGE_RE.search(message):
        return ErrorCategory.BILLING

    # Status is corroboration, not the signal: Oracle does not document which
    # status accompanies "Out of host capacity", so an unexpected but plausible
    # one still counts. A 4xx that is not 400/429 does not.
    plausible_capacity_status = status in {400, 500, 503}
    if (
        capacity_worded
        and code in {"InternalError", "OutOfHostCapacity", "InsufficientCapacity"}
        and code not in _NEVER_CAPACITY_CODES
        and plausible_capacity_status
    ):
        return ErrorCategory.CAPACITY

    if code in _THROTTLE_CODES or status == 429:
        return ErrorCategory.THROTTLE

    if code and code in _FATAL_CODE_CATEGORIES:
        return _FATAL_CODE_CATEGORIES[code]

    if status == 401:
        return ErrorCategory.AUTH
    if status == 403:
        return ErrorCategory.PERMISSION
    if status == 404:
        return ErrorCategory.NOT_FOUND
    if status == 409:
        return ErrorCategory.CONFLICT
    if status == 400:
        return ErrorCategory.INVALID_REQUEST

    if code in _TRANSIENT_CODES:
        return ErrorCategory.TRANSIENT
    if status is not None and 500 <= status < 600:
        # A 500 that is not worded as capacity is still worth one short retry;
        # the caller bounds how many of those it will tolerate.
        return ErrorCategory.TRANSIENT

    return ErrorCategory.UNKNOWN


def classify_exception(exc: BaseException) -> ClassifiedError:
    """Reduce any exception raised by the gateway to a retry decision.

    Unknown exceptions map to :attr:`ErrorCategory.UNKNOWN`, which is *not*
    retryable. Failing closed is the point.
    """
    names = _exception_names(exc)
    status, code, message, request_id = _extract_service_error(exc)
    exception_type = type(exc).__name__

    if isinstance(exc, RequestOutcomeUnknown):
        category = ErrorCategory.UNKNOWN
    elif names & _CONFIG_EXCEPTION_NAMES:
        category = ErrorCategory.CONFIG
    elif isinstance(exc, ProvisionerError):
        category = (
            ErrorCategory.CONFIG if isinstance(exc, ConfigError) else ErrorCategory.INVALID_REQUEST
        )
    elif status is not None or code is not None:
        category = _classify_service_error(status, code, message)
    elif names & _TIMEOUT_EXCEPTION_NAMES or isinstance(exc, socket.timeout | TimeoutError):
        category = ErrorCategory.TIMEOUT
    elif names & _TRANSIENT_EXCEPTION_NAMES:
        category = ErrorCategory.TRANSIENT
    elif isinstance(exc, socket.gaierror | ConnectionError | OSError):
        # DNS failures and reset connections are transient; a bare OSError from
        # the socket layer is the same class of problem.
        category = ErrorCategory.TRANSIENT
    else:
        category = ErrorCategory.UNKNOWN

    return ClassifiedError(
        category=category,
        retryable=category in _RETRYABLE_CATEGORIES,
        status=status,
        code=code,
        message=message,
        request_id=request_id,
        exception_type=exception_type,
    )


def classify_launch_exception(exc: BaseException) -> ClassifiedError:
    """Classify a call *after* entering LaunchInstance, not a safe read-only call.

    Transport failures, generic 5xx, authentication/signing ambiguity, invalid
    retry tokens and unrecognised failures cannot prove non-acceptance. Even a
    subsequent empty list does not prove that an asynchronous launch never landed.
    Only narrow explicit service rejections may release the pending gate.
    """
    classified = classify_exception(exc)
    # An explicit invalid-token signal outranks message/status heuristics:
    # it cannot establish that an earlier use of this identity was rejected.
    if classified.code == "InvalidatedRetryToken":
        return replace(classified, category=ErrorCategory.UNKNOWN, retryable=False)
    explicit_rejection = (
        classified.category is ErrorCategory.CAPACITY
        or (classified.category is ErrorCategory.THROTTLE and classified.status == 429)
        or (
            classified.status is not None
            and 400 <= classified.status < 500
            and classified.category
            in {
                ErrorCategory.PERMISSION,
                ErrorCategory.NOT_FOUND,
                ErrorCategory.QUOTA,
                ErrorCategory.BILLING,
                ErrorCategory.INVALID_REQUEST,
                ErrorCategory.CONFLICT,
            }
        )
    )
    if explicit_rejection:
        return classified
    return replace(classified, category=ErrorCategory.UNKNOWN, retryable=False)


def describe_category(category: ErrorCategory) -> str:
    """Return a one-line, user-facing explanation of a category."""
    return _CATEGORY_HELP.get(category, "Unrecognised failure; treated as fatal.")


_CATEGORY_HELP: Final[dict[ErrorCategory, str]] = {
    ErrorCategory.CAPACITY: (
        "The availability domain has no free Ampere A1 host capacity right now. "
        "This is temporary and expected; the provisioner will try another domain."
    ),
    ErrorCategory.THROTTLE: (
        "OCI is rate-limiting this tenancy. Backing off before the next call."
    ),
    ErrorCategory.TRANSIENT: "A transient network or service error. Retrying shortly.",
    ErrorCategory.TIMEOUT: (
        "The request timed out. An instance may still have been created, so the "
        "provisioner must reconcile against the Compute API. An unresolved launch "
        "stops without another attempt."
    ),
    ErrorCategory.AUTH: (
        "Authentication failed. Check the API key fingerprint, key file, and user "
        "OCID in your OCI config profile."
    ),
    ErrorCategory.PERMISSION: (
        "The IAM policy for this user does not allow the call, or the resource is "
        "in a compartment you cannot see."
    ),
    ErrorCategory.NOT_FOUND: (
        "A referenced resource does not exist in this region or compartment."
    ),
    ErrorCategory.QUOTA: (
        "A service limit or compartment quota is exhausted. Waiting will not help; "
        "release resources or request a limit increase."
    ),
    ErrorCategory.BILLING: (
        "The tenancy has a subscription or billing problem, or an account upgrade "
        "is still in progress."
    ),
    ErrorCategory.INVALID_REQUEST: "OCI rejected the request parameters.",
    ErrorCategory.CONFLICT: "The resource is in a state incompatible with this operation.",
    ErrorCategory.CONFIG: "The local OCI SDK configuration or private key could not be used.",
    ErrorCategory.RETRY_TOKEN_INVALID: (
        "OCI rejected the idempotency token, which means an earlier request did reach "
        "the service. Stop and reconcile the original request; do not rotate an "
        "unresolved launch token."
    ),
    ErrorCategory.UNKNOWN: (
        "An unrecognised error. The provisioner stops rather than retry blindly."
    ),
}
