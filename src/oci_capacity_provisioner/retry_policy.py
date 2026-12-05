"""Pacing for the long-running capacity loop.

There are two independent retry layers in this tool and keeping them apart is
the whole point of this module (ADR 0002):

*SDK layer* — the ``oci`` SDK's own strategy, retrying a single HTTP call over a
dropped connection or a 429 within a few seconds. Configured once in the
gateway; nothing here touches it.

*Application layer* — this module. It decides when to try the *next launch*
after a host-capacity shortage, on a scale of minutes, with a hard floor and a
hard deadline. It never runs launches concurrently and never tightens below the
floor, regardless of what the config asks for.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from oci_capacity_provisioner.constants import (
    MIN_RETRY_INTERVAL_SECONDS,
    TRANSIENT_BACKOFF_BASE_SECONDS,
    TRANSIENT_BACKOFF_MAX_SECONDS,
    TRANSIENT_MAX_ATTEMPTS,
)


@dataclass(frozen=True, slots=True)
class RetryPlan:
    """Immutable pacing parameters for one provisioning run."""

    interval_seconds: int
    jitter_seconds: int
    max_runtime_seconds: float
    single_round: bool = False

    @classmethod
    def build(
        cls,
        *,
        interval_seconds: int,
        jitter_seconds: int,
        max_runtime_hours: float,
        single_round: bool = False,
    ) -> RetryPlan:
        """Construct a plan, clamping the interval up to the floor.

        Clamping rather than rejecting keeps a stale config file usable while
        still refusing to poll aggressively. Config validation rejects a
        too-small value outright, so this path only fires for programmatic use.
        """
        return cls(
            interval_seconds=max(interval_seconds, MIN_RETRY_INTERVAL_SECONDS),
            jitter_seconds=max(0, jitter_seconds),
            max_runtime_seconds=max(0.0, max_runtime_hours * 3600.0),
            single_round=single_round,
        )

    def next_delay(self, rng: random.Random | None = None) -> float:
        """Return the wait before the next round, with jitter applied.

        Jitter is one-sided (never below the floor) so that many independent
        installations do not synchronise onto the same minute boundary.
        """
        if self.jitter_seconds <= 0:
            return float(self.interval_seconds)
        source = rng if rng is not None else random.SystemRandom()
        return float(self.interval_seconds) + source.uniform(0.0, float(self.jitter_seconds))


@dataclass(slots=True)
class RunDeadline:
    """Wall-clock budget for a run.

    Takes an injectable clock so tests can advance time without sleeping.
    """

    max_runtime_seconds: float
    started_at: float = field(default_factory=time.monotonic)

    def elapsed(self, now: float | None = None) -> float:
        return (time.monotonic() if now is None else now) - self.started_at

    def remaining(self, now: float | None = None) -> float:
        return max(0.0, self.max_runtime_seconds - self.elapsed(now))

    def expired(self, now: float | None = None) -> bool:
        return self.remaining(now) <= 0.0

    def allows_wait(self, delay: float, now: float | None = None) -> bool:
        """True when sleeping ``delay`` still leaves time for another attempt.

        Sleeping past the deadline just to wake up and exit wastes the user's
        time, so the loop stops early instead.
        """
        return delay < self.remaining(now)


def transient_backoff(attempt: int) -> float:
    """Exponential backoff with full jitter for throttling and 5xx.

    ``attempt`` is 1-based. Capped well below the capacity interval so that the
    two layers cannot compound into an unpredictable wait.
    """
    attempt = max(attempt, 1)
    ceiling = min(
        TRANSIENT_BACKOFF_MAX_SECONDS,
        TRANSIENT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)),
    )
    return random.SystemRandom().uniform(0.0, ceiling)


def should_retry_transient(attempt: int) -> bool:
    """True while the short-lived backoff budget for one launch attempt remains."""
    return attempt < TRANSIENT_MAX_ATTEMPTS


class AvailabilityDomainRotation:
    """Round-robin over availability domains, one launch request at a time.

    The rotation advances across rounds so that a domain which failed first last
    round is not tried first again — otherwise a persistently full AD-1 would
    absorb the first attempt of every single round.
    """

    def __init__(self, domains: Sequence[str]) -> None:
        if not domains:
            raise ValueError("At least one availability domain is required")
        self._domains = list(domains)
        self._offset = 0

    @property
    def domains(self) -> list[str]:
        return list(self._domains)

    def __len__(self) -> int:
        return len(self._domains)

    def round_order(self, preferred: Sequence[str] | None = None) -> list[str]:
        """Return this round's try-order.

        When the capacity report supplies a ``preferred`` order it wins outright;
        the rotation offset only governs the fallback order.
        """
        count = len(self._domains)
        fallback = [self._domains[(self._offset + index) % count] for index in range(count)]
        if preferred:
            known = list(dict.fromkeys(domain for domain in preferred if domain in self._domains))
            if known:
                return known + [domain for domain in fallback if domain not in known]
        return fallback

    def advance(self) -> None:
        """Shift the starting domain for the next round."""
        self._offset = (self._offset + 1) % len(self._domains)

    def __iter__(self) -> Iterator[str]:
        return iter(self.round_order())
