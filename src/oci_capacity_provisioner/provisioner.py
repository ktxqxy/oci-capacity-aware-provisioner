"""The provisioning engine.

This is the state machine described in ``docs/architecture.md``. It is the only
module that decides to send a ``LaunchInstance`` call, and it does so under four
standing rules:

1. **One request at a time.** There is no concurrency anywhere in this file.
2. **Check before every request.** Duplicate detection runs before *each*
   launch, not once at the start, because a run can last two days.
3. **Fail closed.** Anything the classifier does not recognise stops the run.
4. **Stop on success, immediately.** The first ``RUNNING`` instance ends
   everything.

The engine never sleeps with ``time.sleep``; it waits on an
:class:`threading.Event` so a signal can wake it instantly for a clean shutdown.
"""

from __future__ import annotations

import platform
import signal
import threading
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from oci_capacity_provisioner import task_guardrails
from oci_capacity_provisioner.capacity import CapacitySurvey, order_domains, survey_capacity
from oci_capacity_provisioner.constants import ExitCode
from oci_capacity_provisioner.errors import (
    ClassifiedError,
    ErrorCategory,
    GuardrailViolation,
    PrecheckError,
    ProvisionerError,
    RequestOutcomeUnknown,
    classify_exception,
    classify_launch_exception,
    describe_category,
)
from oci_capacity_provisioner.logging_setup import get_logger
from oci_capacity_provisioner.models import (
    CapacityObservation,
    InstanceInfo,
    LaunchOutcome,
    LaunchRequest,
    ProvisionerConfig,
    ResolvedImage,
    VnicInfo,
)
from oci_capacity_provisioner.notifications import (
    WebhookNotifier,
    fatal_notification,
    success_notification,
    timeout_notification,
)
from oci_capacity_provisioner.oci_gateway import OciGateway, OciSdkGateway
from oci_capacity_provisioner.policies import (
    GuardrailDecision,
    ResourceUsage,
    evaluate_guardrails,
)
from oci_capacity_provisioner.redaction import mask_ocid
from oci_capacity_provisioner.retry_policy import (
    AvailabilityDomainRotation,
    RetryPlan,
    RunDeadline,
)
from oci_capacity_provisioner.state import (
    RunState,
    StateStore,
    canonical_request_identity,
    initialise_state,
    launch_request_from,
    request_fingerprint,
)
from oci_capacity_provisioner.ui import NullReporter, Reporter, format_duration
from oci_capacity_provisioner.usage import find_duplicates, lookup_duplicates, measure_usage
from oci_capacity_provisioner.validators import read_ssh_public_key


class ShutdownRequested(ProvisionerError):
    """SIGINT or SIGTERM arrived; unwind cleanly."""

    exit_code = ExitCode.INTERRUPTED


@dataclass(slots=True)
class ShutdownSignal:
    """A signal-safe flag the engine polls and waits on.

    Handlers must do almost nothing, so they set an event; every blocking wait
    in the engine is on that event rather than on the clock.
    """

    event: threading.Event = field(default_factory=threading.Event)
    reason: str = ""

    def request(self, reason: str) -> None:
        if not self.reason:
            self.reason = reason
        self.event.set()

    @property
    def requested(self) -> bool:
        return self.event.is_set()

    def wait(self, seconds: float) -> bool:
        """Sleep up to ``seconds``. Returns True if woken by a shutdown."""
        return self.event.wait(timeout=max(0.0, seconds))

    def check(self) -> None:
        if self.requested:
            raise ShutdownRequested(f"Shutting down: {self.reason or 'signal received'}")


class SignalInstaller:
    """Installs SIGINT/SIGTERM handlers for the lifetime of a ``with`` block."""

    def __init__(self, shutdown: ShutdownSignal) -> None:
        self._shutdown = shutdown
        self._previous: dict[int, object] = {}

    def __enter__(self) -> ShutdownSignal:
        for signum, label in ((signal.SIGINT, "SIGINT"), (signal.SIGTERM, "SIGTERM")):
            try:
                self._previous[signum] = signal.getsignal(signum)
                signal.signal(signum, self._make_handler(label))
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                continue
        return self._shutdown

    def _make_handler(self, label: str):  # type: ignore[no-untyped-def]
        def handler(_signum: int, _frame: types.FrameType | None) -> None:
            self._shutdown.request(f"received {label}")

        return handler

    def __exit__(self, *_exc: object) -> None:
        for signum, previous in self._previous.items():
            try:
                signal.signal(signum, previous)  # type: ignore[arg-type]
            except (ValueError, OSError, TypeError):  # pragma: no cover
                continue


@dataclass(slots=True)
class PreflightResult:
    """Everything resolved before the first launch request is built."""

    image: ResolvedImage
    availability_domains: list[str]
    ssh_public_key: str
    guardrail: GuardrailDecision
    existing: list[InstanceInfo]
    state: RunState
    region_availability_domains: list[str] = field(default_factory=list)


class Provisioner:
    """Orchestrates a capacity-aware provisioning run."""

    def __init__(
        self,
        *,
        config: ProvisionerConfig,
        gateway: OciGateway,
        reporter: Reporter | None = None,
        state_store: StateStore | None = None,
        notifier: WebhookNotifier | None = None,
        shutdown: ShutdownSignal | None = None,
        use_capacity_report: bool = True,
    ) -> None:
        self.config = config
        self.gateway = gateway
        self.reporter: Reporter = reporter or NullReporter()
        self.store = state_store or StateStore()
        self.notifier = notifier or WebhookNotifier(
            config.webhook_url,
            enabled=config.notification.enabled,
            timeout_seconds=config.notification.timeout_seconds,
        )
        self.shutdown = shutdown or ShutdownSignal()
        self.use_capacity_report = use_capacity_report
        self.log = get_logger()

    # ------------------------------------------------------------------
    # Pre-flight
    # ------------------------------------------------------------------

    def preflight(self, *, deadline: RunDeadline | None = None) -> PreflightResult:
        """Resolve inputs and run every gate that must pass before launching.

        Raises :class:`PrecheckError` (or its
        :class:`~oci_capacity_provisioner.errors.GuardrailViolation` subclass)
        rather than returning a verdict, because there is no useful partial
        result: if any gate fails, no request may be sent.
        """
        self.shutdown.check()
        self._check_gateway_authorization()
        self._preflight_budget_check(deadline)
        # Read every journal BEFORE any cloud resolution. A different config or
        # newly selected image must not evade an older pending request.
        states = self.store.states()
        blocked = [state for state in states if state.blocks_new_task]
        if len(blocked) > 1:
            raise RequestOutcomeUnknown("Multiple pending/created task identities require review.")
        prior = blocked[0] if blocked else None
        if prior is not None:
            self._assert_pending_config(prior)
        # Static target validation must precede PUBLIC-key/image/SDK work, but
        # never precede the global journal scan or erase an incompatible pending.
        task_guardrails.validate_task_config(self.config)
        ssh_key = read_ssh_public_key(self.config.instance.ssh_public_key_file)
        if prior is not None:
            if (
                request_fingerprint(self.config, prior.resolved_image_id, ssh_key)
                != prior.fingerprint
                or (
                    self.config.image.image_id
                    and self.config.image.image_id != prior.resolved_image_id
                )
            ):
                raise RequestOutcomeUnknown(
                    "Configuration changed while a task is pending or created."
                )
            # Resume the original image identity; do not pick a newer platform
            # image merely because the process restarted.
            image = ResolvedImage(
                id=prior.resolved_image_id, display_name="journal image",
                operating_system=self.config.image.operating_system,
                operating_system_version=self.config.image.operating_system_version,
            )
        else:
            self._preflight_budget_check(deadline)
            task_guardrails.enforce_task_identity(self.gateway, self.config)
            self._preflight_budget_check(deadline)
            image = self._guard(
                "resolve the boot image",
                lambda: task_guardrails.enforce_task_image(self.gateway, self.config),
            )
        state = initialise_state(
            self.store, self.config, image.id, hostname=platform.node(),
            ssh_authorized_keys=ssh_key,
        )
        self.store.save(state)
        self.reporter.detail(f"image: {image.display_name} ({mask_ocid(image.id)})")

        # Recovery is read-only and OCID-first; it precedes usage/image/domain
        # probes which could fail and must never permit another launch.
        if state.blocks_new_task:
            # Recovery needs verified tenancy/home-region identity, NOT another
            # creation projection. The accepted instance itself can exhaust the
            # allowance and must still be reconciled without a new Launch.
            self._enforce_recovery_identity(state)
            return PreflightResult(
                image=image, availability_domains=[], ssh_public_key=ssh_key,
                guardrail=evaluate_guardrails(
                    requested_shape=self.config.instance.shape,
                    requested_ocpus=self.config.instance.ocpus,
                    requested_memory_gb=self.config.instance.memory_gb,
                    requested_boot_volume_gb=self.config.instance.boot_volume_gb,
                    usage=ResourceUsage.unmeasurable("Recovery only; no launch permitted."),
                ),
                existing=[], state=state,
            )

        self._preflight_budget_check(deadline)
        region_domains, domains = self._guard(
            "resolve the availability domains", self._resolve_domains
        )
        self.reporter.detail(f"availability domains: {', '.join(domains)}")

        # Measure over EVERY availability domain in the region, not the subset
        # the user wants to launch into. Boot volumes are listed per domain, so
        # restricting `availability_domains` in config.toml would otherwise hide
        # storage in the domains it excludes and undercount the 200 GB ceiling.
        self._preflight_budget_check(deadline)
        # Usage owns its own internal SDK enumeration. This stage cannot promise
        # a hard SDK latency bound; check again before the next engine-owned call.
        snapshot = measure_usage(
            self.gateway,
            compartment_id=self.config.oci.compartment_id,
            availability_domains=region_domains,
            require_full_scope=True,
        )
        guardrail = task_guardrails.validate_usage_snapshot(snapshot, self.config)
        if set(snapshot.availability_domains) != set(region_domains):
            raise PrecheckError("Preflight inventory did not cover every regional AD.")

        # Ask OCI directly with a server-side display_name filter rather than
        # reusing the usage snapshot: the snapshot exists to total resources,
        # and duplicate detection deserves its own authoritative query.
        self._preflight_budget_check(deadline)
        try:
            existing = lookup_duplicates(
                self.gateway,
                compartment_id=self.config.oci.compartment_id,
                display_name=self.config.instance.display_name,
            )
        except ProvisionerError:
            raise
        except Exception as exc:
            classified = classify_exception(exc)
            raise PrecheckError(
                "Could not determine whether an instance named "
                f"{self.config.instance.display_name!r} already exists "
                f"({classified.category}"
                f"{f' / {classified.code}' if classified.code else ''}).",
                remedy=(
                    "Refusing to launch without that answer, because proceeding blind is "
                    "how duplicate instances get created. Grant this user permission to "
                    "read instances in the compartment and try again."
                ),
            ) from exc

        # Include tenancy-wide matches, not just the target compartment's query.
        # Consistent repeated OCIDs are one item; contradictory records are not
        # permission to choose whichever was returned last.
        by_id: dict[str, InstanceInfo] = {}
        for instance in [
            *find_duplicates(snapshot.instances, self.config.instance.display_name), *existing,
        ]:
            if instance.id in by_id and by_id[instance.id] != instance:
                state.record_terminal("identity_unconfirmed")
                self.store.save(state)
                raise RequestOutcomeUnknown("Same-name inventory changed during preflight.")
            by_id[instance.id] = instance
        existing = list(by_id.values())
        # A visible existing instance does not skip scope validation above.
        # It goes only to strict reconciliation, never to another creation;
        # adding the requested instance again to its own usage is not required.
        if not existing and not guardrail.allowed:
            self.log.error(
                "guardrail.blocked",
                violations=guardrail.violations,
                projected_ocpus=guardrail.projected_ocpus,
                projected_memory_gb=guardrail.projected_memory_gb,
                projected_storage_gb=guardrail.projected_storage_gb,
            )
            raise GuardrailViolation(
                "Refusing to launch: the request would exceed the Always Free allowance.\n"
                + "\n".join(f"  - {violation}" for violation in guardrail.violations),
                remedy=(
                    "Terminate unused A1 instances or volumes, or reduce ocpus / memory_gb / "
                    "boot_volume_gb in config.toml. These ceilings are not configurable."
                ),
            )

        return PreflightResult(
            image=image,
            availability_domains=domains,
            ssh_public_key=ssh_key,
            guardrail=guardrail,
            existing=existing,
            state=state,
            region_availability_domains=region_domains,
        )

    def _check_gateway_authorization(self) -> None:
        # A+B permits fake/mock only. The outer lock/authorization owner must
        # replace this online refusal with a config-bound phase-C authorization
        # gate, not remove direct-engine protection.
        if isinstance(self.gateway, OciSdkGateway):
            raise PrecheckError("Online OCI calls are not authorized in phase A+B.")

    def _assert_pending_config(self, state: RunState) -> None:
        """Detect body changes using the journal, without reading any key file."""
        current = canonical_request_identity(self.config, state.resolved_image_id, "")
        original = state.request_identity
        if any(
            current[name] != original.get(name)
            for name in current if name != "ssh_public_key_sha256"
        ) or (
            self.config.image.image_id
            and self.config.image.image_id != state.resolved_image_id
        ):
            raise RequestOutcomeUnknown(
                "Configuration changed while a task is pending or created."
            )

    def _enforce_recovery_identity(self, state: RunState) -> None:
        self._assert_pending_config(state)
        try:
            task_guardrails.enforce_task_identity(self.gateway, self.config)
        except PrecheckError as exc:
            raise RequestOutcomeUnknown(
                "Could not verify the pending task's gateway identity; journal retained."
            ) from exc

    def _preflight_budget_check(self, deadline: RunDeadline | None) -> None:
        self.shutdown.check()
        if deadline is not None and deadline.expired():
            raise PrecheckError("Runtime budget exhausted during preflight; no launch sent.")

    def _guard[T](self, what: str, step: Callable[[], T]) -> T:
        """Run a pre-flight step, converting any stray failure into a PrecheckError.

        Every step here already raises a well-explained ``PrecheckError`` for the
        cases it anticipates. This is the backstop for the ones it does not: a
        throttle, a dropped connection, an SDK exception nobody predicted. Those
        must still stop the run with an accurate category and a remedy, rather
        than reaching the CLI as an unclassified "Unexpected error" — pre-flight
        is exactly where a user is trying to work out what is wrong.
        """
        try:
            return step()
        except (ProvisionerError, ShutdownRequested):
            raise  # already explained; do not re-wrap
        except Exception as exc:
            classified = classify_exception(exc)
            self.log.error("preflight.failed", step=what, **classified.as_log_fields())
            raise PrecheckError(
                f"Could not {what} "
                f"({classified.category}"
                f"{f' / {classified.code}' if classified.code else ''}).",
                remedy=describe_category(classified.category),
            ) from exc

    def _resolve_domains(self) -> tuple[list[str], list[str]]:
        """Return ``(every domain in the region, the domains to launch into)``.

        The two differ when the user restricts ``availability_domains``, and
        conflating them undercounts storage: boot volumes are listed per
        availability domain, so usage must be measured across the whole region
        even when launches deliberately target a subset of it.
        """
        self._check_gateway_authorization()
        configured = self.config.retry.availability_domains
        discovered = task_guardrails.resolve_region_domains(self.gateway)
        if not discovered:
            raise PrecheckError(
                f"No availability domains were returned for region {self.gateway.region}.",
                remedy="Confirm [oci].region names a region this tenancy is subscribed to.",
            )

        if not configured:
            return discovered, discovered

        unknown = [name for name in configured if name not in discovered]
        if unknown:
            raise PrecheckError(
                f"Configured availability domain(s) not present in {self.gateway.region}: "
                f"{', '.join(unknown)}",
                remedy=f"Domains available here: {', '.join(discovered)}",
            )
        return discovered, list(configured)

    # ------------------------------------------------------------------
    # Launch loop
    # ------------------------------------------------------------------

    def run(self, *, single_round: bool = False) -> LaunchOutcome:
        """Execute the provisioning run and return its outcome."""
        plan = RetryPlan.build(
            interval_seconds=self.config.retry.interval_seconds,
            jitter_seconds=self.config.retry.jitter_seconds,
            max_runtime_hours=self.config.retry.max_runtime_hours,
            single_round=single_round,
        )
        deadline = RunDeadline(max_runtime_seconds=plan.max_runtime_seconds)
        preflight = self.preflight(deadline=deadline)
        state = preflight.state

        if state.blocks_new_task:
            return self._reconcile(preflight, deadline)
        if preflight.existing:
            return self._existing(preflight.existing, preflight, deadline)

        rotation = AvailabilityDomainRotation(preflight.availability_domains)
        observations: list[CapacityObservation] = []

        self.log.info(
            "run.started",
            display_name=self.config.instance.display_name,
            region=self.gateway.region,
            availability_domains=preflight.availability_domains,
            interval_seconds=plan.interval_seconds,
            max_runtime_hours=self.config.retry.max_runtime_hours,
            single_round=single_round,
            image_id=mask_ocid(preflight.image.id),
        )

        try:
            return self._loop(preflight, plan, deadline, rotation, observations)
        except ShutdownRequested:
            state.record_terminal("interrupted")
            self.store.save(state)
            self.log.warning("run.interrupted", reason=self.shutdown.reason)
            raise
        # Every transition is persisted at its point of occurrence. Do not save
        # in a finally block: a second write failure could erase the original
        # RequestOutcomeUnknown / integrity exception and its causal chain.

    def _loop(
        self,
        preflight: PreflightResult,
        plan: RetryPlan,
        deadline: RunDeadline,
        rotation: AvailabilityDomainRotation,
        observations: list[CapacityObservation],
    ) -> LaunchOutcome:
        state = preflight.state
        round_number = 0

        while True:
            self.shutdown.check()
            if deadline.expired():
                return self._exhausted(
                    preflight, rounds=round_number, reason="Runtime budget exhausted.",
                    observations=observations, notify=False,
                )
            round_number += 1
            state.rounds = round_number
            self.reporter.heading(
                f"Round {round_number} — {format_duration(deadline.remaining())} of budget left"
            )

            survey = self._survey(rotation.domains, deadline)
            if survey is not None:
                observations.extend(survey.observations)
                if survey.warning:
                    self.reporter.warn(survey.warning)

            fallback = rotation.round_order()
            order = order_domains(fallback, survey)
            for domain in order:
                self.shutdown.check()
                if deadline.expired():
                    break
                outcome = self._attempt_domain(preflight, domain, round_number, deadline)
                if outcome is not None:
                    outcome.observations.extend(observations)
                    return outcome

            if plan.single_round:
                self.log.info(
                    "run.single_round_complete",
                    rounds=round_number,
                    attempts=state.attempts,
                )
                return self._exhausted(
                    preflight,
                    rounds=round_number,
                    reason="Every availability domain reported no capacity (--once).",
                    observations=observations,
                    notify=False,
                )

            rotation.advance()
            delay = plan.next_delay()
            if not deadline.allows_wait(delay):
                return self._exhausted(
                    preflight,
                    rounds=round_number,
                    reason=(
                        f"Ran out of the {self.config.retry.max_runtime_hours:g}h budget "
                        "without finding capacity."
                    ),
                    observations=observations,
                    notify=True,
                )

            next_attempt = datetime.now(UTC) + timedelta(seconds=delay)
            self.reporter.info(
                f"  No capacity this round. Next attempt at "
                f"{next_attempt.strftime('%H:%M:%S')} UTC (in {format_duration(delay)})."
            )
            self.log.info(
                "round.sleeping",
                round=round_number,
                delay_seconds=round(delay, 1),
                next_attempt_at=next_attempt.isoformat(timespec="seconds"),
            )
            self.store.save(state)
            if self.shutdown.wait(delay):
                self.shutdown.check()

    def _survey(
        self, domains: list[str], deadline: RunDeadline | None = None
    ) -> CapacitySurvey | None:
        self._check_gateway_authorization()
        if not self.use_capacity_report:
            return None
        survey = survey_capacity(
            self.gateway,
            compartment_id=self.config.oci.compartment_id,
            availability_domains=domains,
            shape=self.config.instance.shape,
            ocpus=float(self.config.instance.ocpus),
            memory_gb=float(self.config.instance.memory_gb),
            deadline=deadline,
            check_cancelled=self.shutdown.check,
        )
        for observation in survey.observations:
            self.log.info(
                "capacity.report",
                availability_domain=observation.availability_domain,
                status=str(observation.status),
                available_count=observation.available_count,
            )
        if survey.supported and survey.available_domains:
            self.reporter.detail(
                f"capacity report: available in {', '.join(survey.available_domains)}"
            )
        return survey

    # ------------------------------------------------------------------
    # A single availability domain
    # ------------------------------------------------------------------

    def _attempt_domain(
        self, preflight: PreflightResult, domain: str, round_number: int,
        deadline: RunDeadline | None = None,
    ) -> LaunchOutcome | None:
        """Try one availability domain. Returns an outcome only if the run ends."""
        state = preflight.state
        self._check_gateway_authorization()
        self.shutdown.check()
        if deadline is not None and deadline.expired():
            return None
        self.store.assert_task_identity(state.fingerprint)
        persisted = self.store.load(state.fingerprint)
        if persisted.blocks_new_task:
            # Also reject a stale in-memory preflight reused by a direct engine
            # caller after another call persisted this same request identity.
            state = persisted
            preflight.state = state
        if state.blocks_new_task:
            return self._reconcile(preflight, deadline)
        try:
            duplicates = lookup_duplicates(
                self.gateway, compartment_id=self.config.oci.compartment_id,
                display_name=self.config.instance.display_name,
            )
        except RequestOutcomeUnknown:
            state.record_terminal("unknown_outcome")
            self.store.save(state)
            raise
        except ProvisionerError:
            raise
        except Exception as exc:  # fail closed, no launch
            raise PrecheckError("Duplicate query failed; no launch sent.") from exc
        if duplicates:
            return self._existing(duplicates, preflight, deadline)

        self.shutdown.check()
        if deadline is not None and deadline.expired():
            return None
        state.ensure_token_epoch()
        request = launch_request_from(
            self.config, availability_domain=domain, image_id=preflight.image.id,
            ssh_authorized_keys=preflight.ssh_public_key, state=state,
        )
        # Never log the token or public-key hash, even via redacted_summary().
        self.log.info(
            "launch.attempt", round=round_number, attempt=state.attempts + 1,
            availability_domain=domain, shape=request.shape,
        )
        state.prepare_launch(request)
        self.store.save(state)  # fsync(file), atomic replace, fsync(parent), then send
        try:
            self.shutdown.check()
            if deadline is not None and deadline.expired():
                state.mark_pending("NOT_ACCEPTED")
                self.store.save(state)
                return None
            # Last network work before EVERY Launch: identity, full ANY subtree
            # usage, duplicate refresh and projected quota across ALL regional
            # ADs. A launch subset or a stale preflight is never authorization.
            # The guard owns its internal SDK enumeration. These checks prevent
            # a send after expiry, not a hard bound on a blocking SDK sweep.
            task_guardrails.prelaunch_guard(
                self.gateway, self.config, preflight.region_availability_domains,
                expected_image_id=state.resolved_image_id,
            )
            self._assert_pending_config(state)
            self.shutdown.check()
            if deadline is not None and deadline.expired():
                state.mark_pending("NOT_ACCEPTED")
                self.store.save(state)
                return None
        except Exception as exc:  # Launch was NOT entered in this block
            # This is proof of non-send, not an interpretation of a launch
            # exception. Existing UNKNOWN journals never enter this block.
            state.mark_pending("NOT_ACCEPTED")
            state.record_terminal("prelaunch_blocked")
            self.store.save(state)
            if isinstance(exc, ProvisionerError):
                raise
            raise PrecheckError("Prelaunch guard failed; no launch sent.") from exc
        try:
            instance = self.gateway.launch_instance(request)
        except Exception as exc:  # post-send journal must survive all errors
            classified = classify_launch_exception(exc)
            state.last_error_category = str(classified.category)
            state.mark_pending(
                "UNKNOWN" if classified.category is ErrorCategory.UNKNOWN else "NOT_ACCEPTED"
            )
            self.store.save(state)
            # Exception messages can contain a raw token/body: log category only.
            self.log.warning(
                "launch.failed", error_category=str(classified.category),
                status_code=classified.status, exception_type=classified.exception_type,
            )
            if classified.category is ErrorCategory.UNKNOWN:
                return self._reconcile(preflight, deadline, cause=exc)
            if classified.category is ErrorCategory.THROTTLE:
                # Do not evade tenancy-wide throttling by immediately switching AD.
                delay = float(self.config.retry.interval_seconds)
                if deadline is not None and not deadline.allows_wait(delay):
                    return self._exhausted(
                        preflight, rounds=round_number,
                        reason="Insufficient runtime budget for throttle backoff.",
                        observations=[], notify=False,
                    )
                self.log.info("launch.throttle_backoff", delay_seconds=delay)
                if self.shutdown.wait(delay):
                    self.shutdown.check()
                return None
            if classified.category is ErrorCategory.CAPACITY:
                return None
            if isinstance(exc, ProvisionerError):
                raise
            return self._fatal(preflight, classified)

        if not getattr(instance, "id", None):
            state.mark_pending("UNKNOWN")
            self.store.save(state)
            raise RequestOutcomeUnknown("Launch response lacks a usable instance identity.")
        state.instance_id = instance.id
        state.mark_pending("ACCEPTED")
        state.record_terminal("created_pending")
        self.store.save(state)
        return self._finalise(preflight, instance, round_number, deadline)

    def _reconcile(
        self, preflight: PreflightResult, deadline: RunDeadline | None = None,
        *, cause: BaseException | None = None,
    ) -> LaunchOutcome:
        """After an ambiguous failure, ask OCI whether the instance exists.

        Local state is never trusted for this. A launch that timed out on the
        client may have succeeded on the server, and the only authority on that
        is the Compute API.
        """
        self._check_gateway_authorization()
        state = preflight.state
        self._enforce_recovery_identity(state)
        self.shutdown.check()
        if state.pending and state.pending["status"] == "PREPARED":
            state.mark_pending("UNKNOWN")
            self.store.save(state)
        if deadline is not None and deadline.expired():
            raise RequestOutcomeUnknown(
                "Budget expired before authoritative reconciliation."
            ) from cause
        try:
            if state.instance_id:
                instance = self.gateway.get_instance(state.instance_id)
                self.shutdown.check()
                if deadline is not None and deadline.expired():
                    raise RequestOutcomeUnknown("Budget expired before duplicate reconciliation.")
                duplicates = lookup_duplicates(
                    self.gateway, compartment_id=self.config.oci.compartment_id,
                    display_name=self.config.instance.display_name,
                )
                if len(duplicates) > 1:
                    raise RequestOutcomeUnknown("Multiple same-name instances require review.")
                if not duplicates or duplicates[0].id != instance.id:
                    raise RequestOutcomeUnknown(
                        "OCID and same-name query disagree; pending retained."
                    )
                return self._already_exists(instance, state, deadline)
            duplicates = lookup_duplicates(
                self.gateway,
                compartment_id=self.config.oci.compartment_id,
                display_name=self.config.instance.display_name,
            )
        except RequestOutcomeUnknown:
            state.record_terminal("unknown_outcome")
            self.store.save(state)
            raise
        except ProvisionerError:
            raise
        except Exception as exc:  # failed lookup is NEVER an empty result
            state.record_terminal("unknown_outcome")
            self.store.save(state)
            raise RequestOutcomeUnknown(
                "Authoritative reconciliation failed; pending retained."
            ) from exc
        if not duplicates:
            state.record_terminal("unknown_outcome")
            self.store.save(state)
            raise RequestOutcomeUnknown(
                "Empty query cannot disprove launch acceptance; pending retained."
            ) from cause
        return self._existing(duplicates, preflight, deadline)

    def _existing(
        self, instances: list[InstanceInfo], preflight: PreflightResult,
        deadline: RunDeadline | None = None,
    ) -> LaunchOutcome:
        try:
            if len(instances) != 1:
                raise RequestOutcomeUnknown("Multiple same-name instances; refusing to select one.")
            return self._already_exists(instances[0], preflight.state, deadline)
        except RequestOutcomeUnknown:
            preflight.state.record_terminal("identity_unconfirmed")
            self.store.save(preflight.state)
            raise

    # ------------------------------------------------------------------
    # Terminal outcomes
    # ------------------------------------------------------------------

    def _finalise(
        self, preflight: PreflightResult, instance: InstanceInfo, round_number: int,
        deadline: RunDeadline | None = None,
    ) -> LaunchOutcome:
        """Wait for RUNNING, fetch addresses, notify, and return success."""
        state = preflight.state
        self._check_gateway_authorization()
        self._verify_instance(instance, state)
        self.shutdown.check()
        if deadline is not None and deadline.expired():
            return self._created_pending(instance, state, round_number)
        self.reporter.info("  waiting for the instance to reach RUNNING…")
        try:
            # An SDK call cannot be forcibly interrupted by these budget checks.
            # Pass the remaining waiter budget and check before every inner step;
            # transport timeouts/retries are the gateway owner's responsibility.
            timeout = 900 if deadline is None else max(1, min(900, int(deadline.remaining())))
            running = self.gateway.wait_for_running(instance.id, timeout_seconds=timeout)
        except ProvisionerError:
            # Preserve deliberate authorization/unknown/integrity errors.
            # The accepted OCID is already durable and must never be relaunched.
            raise
        except Exception as exc:  # noqa: BLE001 - the instance exists either way
            self.log.warning(
                "launch.wait_failed", instance_id=mask_ocid(instance.id),
                exception_type=type(exc).__name__,
            )
            self.reporter.warn(
                "The instance was created but did not reach RUNNING within the timeout. "
                "Check `oci-capacity-provisioner status`."
            )
            return self._created_pending(instance, state, round_number)

        self._verify_instance(running, state)
        if running.lifecycle_state != "RUNNING":
            return self._created_pending(running, state, round_number)
        vnic = None if deadline is not None and deadline.expired() else self._fetch_vnic(running)
        state.record_success(running.id)
        self.store.save(state)

        self.log.info(
            "run.succeeded",
            instance_id=mask_ocid(running.id),
            availability_domain=running.availability_domain,
            lifecycle_state=running.lifecycle_state,
            attempts=state.attempts,
            rounds=round_number,
        )
        if self.config.notification.notify_on_success:
            self.notifier.send(
                success_notification(
                    display_name=running.display_name,
                    instance_id=running.id,
                    availability_domain=running.availability_domain,
                    public_ip=vnic.public_ip if vnic else None,
                    private_ip=vnic.private_ip if vnic else None,
                    region=self.gateway.region,
                    attempts=state.attempts,
                )
            )
        return LaunchOutcome(
            succeeded=True,
            instance=running,
            vnic=vnic,
            attempts=state.attempts,
            rounds=round_number,
        )

    def _fetch_vnic(self, instance: InstanceInfo) -> VnicInfo | None:
        self._check_gateway_authorization()
        try:
            return self.gateway.get_primary_vnic(self.config.oci.compartment_id, instance.id)
        except Exception as exc:  # noqa: BLE001 - addresses are a convenience
            self.log.warning("vnic.lookup_failed", reason=type(exc).__name__)
            return None

    def _already_exists(
        self, instance: InstanceInfo, state: RunState, deadline: RunDeadline | None = None
    ) -> LaunchOutcome:
        """Recognise an exact journal OCID, or a fully verified same-name identity."""
        self._check_gateway_authorization()
        self._verify_instance(instance, state)
        state.instance_id = instance.id
        if state.pending and state.pending["status"] != "SUCCEEDED":
            state.mark_pending("ACCEPTED")
            self.store.save(state)
        if instance.lifecycle_state != "RUNNING":
            return self._created_pending(instance, state, already_existed=True)
        state.record_success(instance.id)
        state.record_terminal("already_exists")
        self.store.save(state)
        self.reporter.success(
            f"An instance named {instance.display_name!r} already exists "
            f"({instance.lifecycle_state} in {instance.availability_domain}). "
            "No launch request was sent."
        )
        self.log.info(
            "run.already_exists",
            instance_id=mask_ocid(instance.id),
            lifecycle_state=instance.lifecycle_state,
            availability_domain=instance.availability_domain,
        )
        return LaunchOutcome(
            succeeded=True,
            instance=instance,
            vnic=(
                None if deadline is not None and deadline.expired()
                else self._fetch_vnic(instance)
            ),
            reason="An instance with this display name already exists.",
            attempts=state.attempts,
            already_existed=True,
        )

    def _verify_instance(self, instance: InstanceInfo, state: RunState) -> None:
        identity = state.request_identity
        valid = (
            bool(identity)
            and bool(instance.id)
            and self.gateway.region == identity.get("region")
            and instance.display_name == identity.get("display_name")
            and instance.shape == identity.get("shape")
            and instance.ocpus == identity.get("ocpus")
            and instance.memory_in_gbs == identity.get("memory_gb")
            and (
                not state.pending
                or instance.availability_domain == state.pending["availability_domain"]
            )
            and (state.instance_id is None or instance.id == state.instance_id)
        )
        if not valid:
            state.record_terminal("identity_unconfirmed")
            self.store.save(state)
            raise RequestOutcomeUnknown(
                "Existing instance identity or shape/configuration mismatch."
            )
        if state.instance_id == instance.id:
            # The original accepted response supplied this exact OCID. Missing
            # SDK projection fields do not turn a *known* OCID into a name match.
            # Reject contradictory additional identity fields when exposed.
            for name in (
                "image_id", "compartment_id", "subnet_id", "boot_volume_gb",
                "assign_public_ip", "ssh_public_key_sha256",
            ):
                actual = getattr(instance, name, None)
                if actual is not None and actual != identity[name]:
                    raise RequestOutcomeUnknown("Recorded OCID has contradictory configuration.")
            return
        # Display names alone cannot prove ownership (nor image/SSH/storage).
        # Optional provenance fields default to None. Require a full
        # authoritative projection; never fill them from this request's config.
        if not state.unresolved or not all(
            getattr(instance, name, None) == identity[name]
            for name in (
                "image_id", "compartment_id", "subnet_id", "boot_volume_gb",
                "assign_public_ip", "ssh_public_key_sha256",
            )
        ):
            raise RequestOutcomeUnknown("Same-name instance provenance cannot be confirmed.")
        created_at = instance.time_created
        if state.pending is None:
            raise RequestOutcomeUnknown("Instance provenance has no pending request journal.")
        issued_at = datetime.fromisoformat(state.pending["issued_at"])
        if created_at is None or created_at.tzinfo is None or created_at < issued_at:
            raise RequestOutcomeUnknown("Same-name instance predates the original pending request.")

    def _created_pending(
        self, instance: InstanceInfo, state: RunState, rounds: int = 0,
        *, already_existed: bool = False,
    ) -> LaunchOutcome:
        state.instance_id = instance.id
        state.record_terminal("created_pending")
        self.store.save(state)
        return LaunchOutcome(
            succeeded=False, instance=instance, reason="CREATED/PENDING: not confirmed RUNNING.",
            attempts=state.attempts, rounds=rounds, already_existed=already_existed,
            fatal=True, error_category="CREATED_PENDING",
        )

    def _fatal(self, preflight: PreflightResult, classified: ClassifiedError) -> LaunchOutcome:
        state = preflight.state
        state.record_terminal(f"fatal:{classified.category}")
        self.store.save(state)
        explanation = describe_category(classified.category)
        self.reporter.error(f"{classified.category}: {explanation}")
        if classified.code:
            self.reporter.detail(f"OCI error code: {classified.code}")
        self.log.error(
            "run.fatal", error_category=str(classified.category),
            status_code=classified.status, exception_type=classified.exception_type,
        )
        if self.config.notification.notify_on_fatal:
            self.notifier.send(
                fatal_notification(
                    display_name=self.config.instance.display_name,
                    reason=explanation,
                    category=str(classified.category),
                    attempts=state.attempts,
                )
            )
        return LaunchOutcome(
            succeeded=False,
            reason=explanation,
            attempts=state.attempts,
            fatal=True,
            error_category=str(classified.category),
        )

    def _exhausted(
        self,
        preflight: PreflightResult,
        *,
        rounds: int,
        reason: str,
        observations: list[CapacityObservation],
        notify: bool,
    ) -> LaunchOutcome:
        state = preflight.state
        if state.blocks_new_task:
            raise RequestOutcomeUnknown(
                "A pending or created task cannot become capacity exhausted."
            )
        state.record_terminal("capacity_exhausted")
        self.store.save(state)
        self.reporter.warn(reason)
        self.log.info(
            "run.capacity_exhausted", rounds=rounds, attempts=state.attempts, reason=reason
        )
        if notify and self.config.notification.notify_on_timeout:
            self.notifier.send(
                timeout_notification(
                    display_name=self.config.instance.display_name,
                    attempts=state.attempts,
                    rounds=rounds,
                    runtime_hours=self.config.retry.max_runtime_hours,
                )
            )
        return LaunchOutcome(
            succeeded=False,
            reason=reason,
            attempts=state.attempts,
            rounds=rounds,
            observations=list(observations),
        )


def build_dry_run_request(
    config: ProvisionerConfig, preflight: PreflightResult, domain: str
) -> LaunchRequest:
    """Build the exact request ``launch`` would send, for ``--dry-run`` display."""
    return launch_request_from(
        config,
        availability_domain=domain,
        image_id=preflight.image.id,
        ssh_authorized_keys=preflight.ssh_public_key,
        state=preflight.state,
    )
