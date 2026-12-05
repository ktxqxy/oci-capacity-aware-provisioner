"""Compute Capacity Report integration.

The report is a *hint*, and this module is written to keep it that way:

* It never reserves capacity, so a positive report is not a guarantee.
* It can be stale by the time a launch is sent, so it never replaces the launch.
* Many tenancies cannot call it at all (it needs its own IAM permission), so a
  failure downgrades to a warning and the provisioner carries on unchanged.

What it *is* good for is ordering: when the report can be obtained, trying the
availability domains that report ``AVAILABLE`` first turns a four-attempt round
into a one-attempt round most of the time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from oci_capacity_provisioner.errors import ProvisionerError, classify_exception
from oci_capacity_provisioner.models import CapacityObservation, CapacityStatus
from oci_capacity_provisioner.oci_gateway import OciGateway
from oci_capacity_provisioner.retry_policy import RunDeadline


@dataclass(frozen=True, slots=True)
class CapacitySurvey:
    """The outcome of polling every availability domain once."""

    observations: list[CapacityObservation]
    supported: bool
    warning: str | None = None

    @property
    def available_domains(self) -> list[str]:
        return [
            obs.availability_domain
            for obs in self.observations
            if obs.status is CapacityStatus.AVAILABLE
        ]

    @property
    def unavailable_domains(self) -> list[str]:
        return [
            obs.availability_domain
            for obs in self.observations
            if obs.status is CapacityStatus.OUT_OF_HOST_CAPACITY
        ]


def survey_capacity(
    gateway: OciGateway,
    *,
    compartment_id: str,
    availability_domains: list[str],
    shape: str,
    ocpus: float,
    memory_gb: float,
    deadline: RunDeadline | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> CapacitySurvey:
    """Ask the capacity report about each availability domain.

    The first failure disables the survey for this round rather than retrying
    per-AD: a missing permission fails identically for every domain, and
    hammering the endpoint to rediscover that is pointless.
    """
    observations: list[CapacityObservation] = []
    for domain in availability_domains:
        if check_cancelled is not None:
            check_cancelled()
        if deadline is not None and deadline.expired():
            return CapacitySurvey(
                observations=observations, supported=False,
                warning="Runtime budget exhausted during capacity survey.",
            )
        # A blocking SDK call may exceed the remaining budget; the gateway must
        # also bound transport timeouts. No further AD call starts after expiry.
        try:
            observations.append(
                gateway.get_capacity_report(
                    compartment_id=compartment_id,
                    availability_domain=domain,
                    shape=shape,
                    ocpus=ocpus,
                    memory_gb=memory_gb,
                )
            )
        except ProvisionerError:
            raise  # authorization/shutdown/integrity gates must never be downgraded
        except Exception as exc:  # noqa: BLE001 - advisory signal; never fatal
            classified = classify_exception(exc)
            return CapacitySurvey(
                observations=observations,
                supported=False,
                warning=(
                    "Capacity report unavailable "
                    f"({classified.category}: {classified.code or classified.exception_type}). "
                    "Continuing without it; this only affects the order in which "
                    "availability domains are tried."
                ),
            )
    return CapacitySurvey(observations=observations, supported=True)


def order_domains(availability_domains: list[str], survey: CapacitySurvey | None) -> list[str]:
    """Return the AD try-order for one round.

    Domains the report calls ``AVAILABLE`` go first, then anything it could not
    classify, then the ones reporting a shortage. Crucially, *every* domain is
    still tried: the report is never used to skip a launch attempt, because it
    is advisory and can be wrong in both directions.
    """
    if survey is None or not survey.supported or not survey.observations:
        return list(availability_domains)

    status_by_domain = {obs.availability_domain: obs.status for obs in survey.observations}
    rank = {
        CapacityStatus.AVAILABLE: 0,
        CapacityStatus.UNKNOWN: 1,
        CapacityStatus.HARDWARE_NOT_SUPPORTED: 2,
        CapacityStatus.OUT_OF_HOST_CAPACITY: 3,
    }
    return sorted(
        availability_domains,
        key=lambda domain: (
            rank.get(status_by_domain.get(domain, CapacityStatus.UNKNOWN), 1),
            availability_domains.index(domain),
        ),
    )
