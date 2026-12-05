"""Command-line interface.

Every command follows the same shape: resolve config, build a gateway if the
command needs one, do the work, print something a person can act on, and exit
with a code that means something (see
:class:`~oci_capacity_provisioner.constants.ExitCode`).

Tracebacks are never shown for expected failures. ``--debug`` opts into them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

import typer

from oci_capacity_provisioner import __version__
from oci_capacity_provisioner.config import (
    CliOverrides,
    build_config,
    default_config_write_path,
    load_config,
    read_config_document,
    write_config,
)
from oci_capacity_provisioner.constants import (
    A1_FLEX_SHAPE,
    CLI_NAME,
    DEFAULT_SSH_USERNAME,
    ENV_FAKE_SCENARIO,
    ExitCode,
)
from oci_capacity_provisioner.doctor import run_doctor
from oci_capacity_provisioner.errors import ProvisionerError
from oci_capacity_provisioner.locking import RunLock
from oci_capacity_provisioner.logging_setup import configure_logging, shutdown_logging
from oci_capacity_provisioner.models import CheckStatus, ProvisionerConfig
from oci_capacity_provisioner.oci_gateway import OciGateway, build_gateway, deny_online
from oci_capacity_provisioner.provisioner import (
    Provisioner,
    ShutdownRequested,
    ShutdownSignal,
    SignalInstaller,
    build_dry_run_request,
)
from oci_capacity_provisioner.redaction import mask_ocid, redact_text
from oci_capacity_provisioner.state import StateStore, request_fingerprint
from oci_capacity_provisioner.ui import (
    ConsoleReporter,
    build_console,
    emit,
    render_checks,
    render_launch_request,
)
from oci_capacity_provisioner.validators import validate_static

app = typer.Typer(
    name=CLI_NAME,
    help=(
        "Safety-first provisioning for Oracle Cloud Ampere A1 instances.\n\n"
        "Handles temporary host-capacity shortages with bounded retries, cost "
        "guardrails, idempotency, and duplicate-instance prevention."
    ),
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

console = build_console()
err_console = build_console(stderr=True)


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


class _Context:
    """Global flags carried across commands."""

    debug: bool = False


def _fail(exc: ProvisionerError) -> None:
    """Print a user-facing error and exit with the exception's code."""
    err_console.print(f"[fail]Error:[/fail] {exc.message}")
    if exc.remedy:
        err_console.print(f"[warn]Fix:[/warn] {exc.remedy}")
    if _Context.debug:
        err_console.print("[muted]Raw traceback suppressed to protect sensitive data.[/muted]")
    raise typer.Exit(code=int(exc.exit_code))


def _unexpected(exc: Exception) -> None:
    """Print redacted exception text; debug must not reintroduce raw secrets."""
    err_console.print("[fail]Unexpected error:[/fail]", end=" ")
    err_console.print(
        f"{type(exc).__name__}: {redact_text(str(exc))}", markup=False, highlight=False
    )
    if _Context.debug:
        err_console.print("[muted]Raw traceback suppressed to protect sensitive data.[/muted]")
    raise typer.Exit(code=int(ExitCode.FATAL))


def _overrides(**kwargs: Any) -> CliOverrides:
    return CliOverrides(**kwargs)


def _load(
    config_path: Path | None,
    overrides: CliOverrides | None = None,
    *,
    require_file: bool = True,
) -> ProvisionerConfig:
    try:
        return load_config(config_path, overrides=overrides, require_file=require_file)
    except ProvisionerError as exc:
        _fail(exc)
        raise  # pragma: no cover - _fail always raises


def _make_gateway(config: ProvisionerConfig) -> OciGateway:
    """Build the gateway, honouring the simulation seam when it is set.

    The seam exists for the end-to-end suite, which drives the real installed
    CLI as a subprocess. It replaces the OCI API only: every guardrail, pacing
    rule, and duplicate check still executes exactly as in a real run.
    """
    scenario_path = os.environ.get(ENV_FAKE_SCENARIO)
    if scenario_path:
        from oci_capacity_provisioner.testing import (  # noqa: PLC0415 - test-only path
            FakeOciGateway,
            load_scenario,
        )

        err_console.print(
            "[warn]Simulation mode:[/warn] using a fake OCI gateway from "
            f"{ENV_FAKE_SCENARIO}. No real OCI resources will be touched."
        )
        return FakeOciGateway(load_scenario(scenario_path))

    # This build must never be reached during A+B, even if build_gateway is
    # replaced. The constructor independently denies direct SDK callers.
    deny_online()

    return build_gateway(
        profile=config.oci.profile,
        region=config.oci.region or None,
        config_file=config.oci.config_file,
    )


def _configure_logs(config: ProvisionerConfig) -> None:
    configure_logging(level=config.logging.level, json_log_path=config.logging.json_log_file)


def _exit_from_checks(results: list, *, label: str) -> None:  # type: ignore[type-arg]
    failures = [r for r in results if r.status is CheckStatus.FAIL]
    warnings = [r for r in results if r.status is CheckStatus.WARN]
    if failures:
        console.print(
            f"\n[fail]{label}: {len(failures)} check(s) failed[/fail]"
            f"{f', {len(warnings)} warning(s)' if warnings else ''}."
        )
        raise typer.Exit(code=int(ExitCode.PRECHECK_FAILED))
    if warnings:
        console.print(f"\n[warn]{label}: passed with {len(warnings)} warning(s).[/warn]")
    else:
        console.print(f"\n[pass]{label}: all checks passed.[/pass]")


@app.callback()
def _root(
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    _Context.debug = debug


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the package version.

    Plain stdout, so `VERSION=$(oci-capacity-provisioner version)` yields exactly
    the version and nothing else — the release workflow depends on that.
    """
    emit(__version__)


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


@app.command()
def init(  # noqa: PLR0917 - a setup wizard legitimately has many inputs
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Where to write config.toml.")
    ] = None,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive",
            help="Never prompt; fail if a required value is missing.",
        ),
    ] = False,
    profile: Annotated[str | None, typer.Option(help="OCI config profile name.")] = None,
    region: Annotated[str | None, typer.Option(help="OCI region identifier.")] = None,
    compartment_id: Annotated[str | None, typer.Option(help="Target compartment OCID.")] = None,
    subnet_id: Annotated[str | None, typer.Option(help="Target subnet OCID.")] = None,
    display_name: Annotated[str | None, typer.Option(help="Instance display name.")] = None,
    ssh_public_key_path: Annotated[
        str | None, typer.Option(help="Path to an OpenSSH public key.")
    ] = None,
    ocpus: Annotated[int | None, typer.Option(help="OCPUs for the instance.")] = None,
    memory_gb: Annotated[int | None, typer.Option(help="Memory in GB.")] = None,
    boot_volume_gb: Annotated[int | None, typer.Option(help="Boot volume size in GB.")] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing config without asking.")
    ] = False,
) -> None:
    """Create config.toml, discovering OCI resources interactively.

    Never copies credentials or private key material into the generated file.
    OCIDs are written; they are identifiers, not secrets, but the file is
    created with owner-only permissions all the same.
    """
    target = (config_path or default_config_write_path()).expanduser()
    if target.exists() and not force:
        if non_interactive:
            _fail(
                ProvisionerError(
                    f"{target} already exists.",
                    remedy="Pass --force to overwrite it.",
                )
            )
        if not typer.confirm(f"{target} already exists. Overwrite it?", default=False):
            console.print("[muted]Left the existing config untouched.[/muted]")
            raise typer.Exit(code=int(ExitCode.OK))

    overrides = _overrides(
        profile=profile,
        region=region,
        compartment_id=compartment_id,
        subnet_id=subnet_id,
        display_name=display_name,
        ssh_public_key_path=ssh_public_key_path,
        ocpus=ocpus,
        memory_gb=memory_gb,
        boot_volume_gb=boot_volume_gb,
    )

    existing_document: dict[str, Any] = {}
    if target.is_file():
        try:
            existing_document = read_config_document(target)
        except ProvisionerError:
            existing_document = {}

    try:
        config = build_config(existing_document, overrides=overrides)
    except ProvisionerError as exc:
        _fail(exc)
        return

    if not non_interactive:
        config = _interactive_init(config)

    missing = [
        name
        for name, value in (
            ("region", config.oci.region),
            ("compartment_id", config.oci.compartment_id),
            ("subnet_id", config.oci.subnet_id),
        )
        if not value
    ]
    if missing:
        _fail(
            ProvisionerError(
                f"Missing required value(s): {', '.join(missing)}.",
                remedy=(
                    "Supply them as flags (--region, --compartment-id, --subnet-id), "
                    "or run `init` without --non-interactive to pick them from a list."
                ),
            )
        )

    write_config(config, target)
    console.print(f"[pass]✓[/pass] Wrote {target} (permissions 0600).")

    console.print("\n[heading]Validating the new configuration[/heading]")
    validated = _load(target, require_file=True)
    results = validate_static(validated)
    render_checks(console, results, title="Static validation")
    _exit_from_checks(results, label="validate-config")


def _interactive_init(config: ProvisionerConfig) -> ProvisionerConfig:
    """Fill in missing values by querying OCI and prompting.

    Discovery is best-effort: if the credentials are not usable yet, the user is
    told and falls back to typing OCIDs, rather than being blocked.
    """
    document: dict[str, Any] = {
        "oci": config.oci.model_dump(),
        "image": config.image.model_dump(),
        "instance": config.instance.model_dump(),
        "retry": config.retry.model_dump(),
        "logging": config.logging.model_dump(),
        "notification": config.notification.model_dump(),
    }

    document["oci"]["profile"] = typer.prompt("OCI config profile", default=config.oci.profile)

    gateway: OciGateway | None = None
    try:
        gateway = build_gateway(
            profile=str(document["oci"]["profile"]),
            region=config.oci.region or None,
            config_file=config.oci.config_file,
        )
    except ProvisionerError as exc:
        console.print(f"[warn]![/warn] Could not load that profile: {exc.message}")
        console.print("[muted]Falling back to manual entry.[/muted]")

    if gateway is not None:
        document["oci"]["region"] = typer.prompt("Region", default=gateway.region)
        document["oci"]["compartment_id"] = _choose_compartment(gateway, config)
        document["oci"]["subnet_id"] = _choose_subnet(
            gateway, str(document["oci"]["compartment_id"]), config
        )
    else:
        document["oci"]["region"] = typer.prompt("Region", default=config.oci.region or "")
        document["oci"]["compartment_id"] = typer.prompt(
            "Compartment OCID", default=config.oci.compartment_id or ""
        )
        document["oci"]["subnet_id"] = typer.prompt(
            "Subnet OCID", default=config.oci.subnet_id or ""
        )

    document["instance"]["display_name"] = typer.prompt(
        "Instance display name", default=config.instance.display_name
    )
    document["instance"]["ssh_public_key_path"] = typer.prompt(
        "SSH public key path", default=config.instance.ssh_public_key_path
    )
    document["instance"]["ocpus"] = typer.prompt("OCPUs", default=config.instance.ocpus, type=int)
    document["instance"]["memory_gb"] = typer.prompt(
        "Memory (GB)", default=config.instance.memory_gb, type=int
    )
    document["instance"]["boot_volume_gb"] = typer.prompt(
        "Boot volume (GB)", default=config.instance.boot_volume_gb, type=int
    )

    if gateway is not None:
        _report_image_discovery(gateway, document)

    try:
        return build_config(document)
    except ProvisionerError as exc:
        _fail(exc)
        raise  # pragma: no cover


def _choose_compartment(gateway: OciGateway, config: ProvisionerConfig) -> str:
    try:
        compartments = gateway.list_compartments(gateway.tenancy_id)
    except Exception as exc:  # noqa: BLE001 - discovery is optional
        console.print(f"[warn]![/warn] Could not list compartments ({type(exc).__name__}).")
        return str(typer.prompt("Compartment OCID", default=config.oci.compartment_id or ""))

    console.print("\n[heading]Compartments[/heading]")
    for index, item in enumerate(compartments, start=1):
        console.print(f"  {index:>2}. {item.name}  [muted]{mask_ocid(item.id)}[/muted]")
    choice = str(
        typer.prompt(
            "Select a compartment by number (or paste an OCID)",
            default="1" if compartments else "",
        )
    )
    if choice.isdigit() and 1 <= int(choice) <= len(compartments):
        return compartments[int(choice) - 1].id
    return choice


def _choose_subnet(gateway: OciGateway, compartment_id: str, config: ProvisionerConfig) -> str:
    try:
        subnets = gateway.list_subnets(compartment_id)
    except Exception as exc:  # noqa: BLE001 - discovery is optional
        console.print(f"[warn]![/warn] Could not list subnets ({type(exc).__name__}).")
        return str(typer.prompt("Subnet OCID", default=config.oci.subnet_id or ""))

    if not subnets:
        console.print("[warn]![/warn] No subnets found in that compartment.")
        return str(typer.prompt("Subnet OCID", default=config.oci.subnet_id or ""))

    console.print("\n[heading]Subnets[/heading]")
    for index, subnet in enumerate(subnets, start=1):
        public = "private" if subnet.prohibit_public_ip_on_vnic else "public IPs allowed"
        console.print(
            f"  {index:>2}. {subnet.display_name or '(unnamed)':<28} {subnet.cidr_block:<18} "
            f"[muted]{public}[/muted]"
        )
    choice = str(typer.prompt("Select a subnet by number (or paste an OCID)", default="1"))
    if choice.isdigit() and 1 <= int(choice) <= len(subnets):
        return subnets[int(choice) - 1].id
    return choice


def _report_image_discovery(gateway: OciGateway, document: dict[str, Any]) -> None:
    image_section = document["image"]
    try:
        images = gateway.list_images(
            str(document["oci"]["compartment_id"]),
            operating_system=str(image_section["operating_system"]),
            operating_system_version=str(image_section["operating_system_version"]),
            shape=A1_FLEX_SHAPE,
        )
    except Exception as exc:  # noqa: BLE001 - discovery is optional
        console.print(f"[warn]![/warn] Could not list images ({type(exc).__name__}).")
        return
    if images:
        console.print(
            f"\n[pass]✓[/pass] Found {len(images)} compatible Arm image(s); newest is "
            f"{images[0].display_name}."
        )
        console.print(
            "[muted]  image_id is left empty so the newest one is resolved at launch time.[/muted]"
        )
    else:
        console.print(
            f"[warn]![/warn] No {image_section['operating_system']} "
            f"{image_section['operating_system_version']} image compatible with "
            f"{A1_FLEX_SHAPE} was found."
        )


# ---------------------------------------------------------------------------
# validate-config
# ---------------------------------------------------------------------------


@app.command("validate-config")
def validate_config_command(
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to config.toml.")
    ] = None,
    online: Annotated[
        bool,
        typer.Option("--online", help="Additionally verify the resources exist in OCI."),
    ] = False,
) -> None:
    """Validate the configuration. Static by default; --online calls OCI."""
    config = _load(config_path)
    if not online:
        results = validate_static(config)
        render_checks(console, results, title="Static validation")
        _exit_from_checks(results, label="validate-config")
        return

    try:
        gateway = _make_gateway(config)
    except ProvisionerError as exc:
        _fail(exc)
        return

    try:
        report = run_doctor(config, gateway)
    except Exception as exc:  # noqa: BLE001 - surfaced without a traceback
        _unexpected(exc)
        return
    render_checks(console, report.results, title="Online validation")
    _exit_from_checks(report.results, label="validate-config --online")


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


@app.command()
def doctor(
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to config.toml.")
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Skip every check that needs network access.")
    ] = False,
) -> None:
    """Diagnose the environment. A single FAIL blocks launch."""
    config = _load(config_path, require_file=False)
    gateway: OciGateway | None = None
    if not offline:
        try:
            gateway = _make_gateway(config)
        except ProvisionerError as exc:
            err_console.print(f"[fail]✗[/fail] {exc.message}")
            if exc.remedy:
                err_console.print(f"[warn]Fix:[/warn] {exc.remedy}")
            raise typer.Exit(code=int(exc.exit_code)) from exc

    try:
        report = run_doctor(config, gateway)
    except Exception as exc:  # noqa: BLE001 - surfaced without a traceback
        _unexpected(exc)
        return

    render_checks(console, report.results, title="Environment diagnosis")
    _exit_from_checks(report.results, label="doctor")


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------


@app.command()
def launch(  # noqa: PLR0917 - the primary command exposes the config surface
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to config.toml.")
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the exact request without sending it."),
    ] = False,
    once: Annotated[
        bool,
        typer.Option("--once", help="Try each availability domain once, then stop."),
    ] = False,
    skip_doctor: Annotated[
        bool,
        typer.Option(
            "--skip-doctor",
            help="Skip the pre-flight diagnosis. Guardrails still run and still block.",
        ),
    ] = False,
    no_capacity_report: Annotated[
        bool,
        typer.Option("--no-capacity-report", help="Do not call the Compute Capacity Report API."),
    ] = False,
    profile: Annotated[str | None, typer.Option(help="Override the OCI profile.")] = None,
    region: Annotated[str | None, typer.Option(help="Override the region.")] = None,
    compartment_id: Annotated[str | None, typer.Option(help="Override the compartment.")] = None,
    subnet_id: Annotated[str | None, typer.Option(help="Override the subnet.")] = None,
    display_name: Annotated[str | None, typer.Option(help="Override the display name.")] = None,
    interval_seconds: Annotated[
        int | None, typer.Option(help="Seconds between rounds (minimum 300).")
    ] = None,
    max_runtime_hours: Annotated[
        float | None, typer.Option(help="Stop after this many hours.")
    ] = None,
) -> None:
    """Provision the instance, rotating availability domains on capacity shortages.

    Never falls back to another shape, never exceeds the Always Free allowance,
    and never creates a second instance with the same display name.
    """
    overrides = _overrides(
        profile=profile,
        region=region,
        compartment_id=compartment_id,
        subnet_id=subnet_id,
        display_name=display_name,
        interval_seconds=interval_seconds,
        max_runtime_hours=max_runtime_hours,
    )
    config = _load(config_path, overrides)
    _configure_logs(config)

    try:
        gateway = _make_gateway(config)
    except ProvisionerError as exc:
        _fail(exc)
        return

    # Take the lock *before* diagnosing. Two reasons: a lock held by another
    # process gets its own exit code and its own explanation instead of being
    # flattened into a generic pre-flight failure, and there is no window in
    # which the diagnosis passes and another process then claims the lock.
    lock = RunLock(display_name=config.instance.display_name)
    try:
        lock.acquire()
    except ProvisionerError as exc:
        _fail(exc)
        return

    if dry_run:
        try:
            _run_preflight_diagnosis(config, gateway, skip_doctor=skip_doctor)
            _dry_run(config, gateway)
        finally:
            lock.release()
            shutdown_logging()
        return

    try:
        _run_preflight_diagnosis(config, gateway, skip_doctor=skip_doctor)
    except BaseException:
        lock.release()
        shutdown_logging()
        raise

    reporter = ConsoleReporter(console)
    shutdown = ShutdownSignal()
    exit_code = ExitCode.OK
    try:
        with SignalInstaller(shutdown):
            provisioner = Provisioner(
                config=config,
                gateway=gateway,
                reporter=reporter,
                shutdown=shutdown,
                use_capacity_report=not no_capacity_report,
            )
            outcome = provisioner.run(single_round=once)
        exit_code = _report_outcome(config, outcome)
    except ShutdownRequested as exc:
        console.print(f"\n[warn]{exc.message}[/warn] State saved; the lock has been released.")
        exit_code = ExitCode.INTERRUPTED
    except ProvisionerError as exc:
        lock.release()
        shutdown_logging()
        _fail(exc)
        return
    except Exception as exc:  # noqa: BLE001 - surfaced without a traceback
        lock.release()
        shutdown_logging()
        _unexpected(exc)
        return
    finally:
        lock.release()
        shutdown_logging()

    raise typer.Exit(code=int(exit_code))


def _run_preflight_diagnosis(
    config: ProvisionerConfig, gateway: OciGateway, *, skip_doctor: bool
) -> None:
    """Run ``doctor`` and refuse to continue if anything failed."""
    if skip_doctor:
        return
    console.print("[heading]Pre-flight diagnosis[/heading]")
    try:
        report = run_doctor(config, gateway)
    except Exception as exc:  # noqa: BLE001 - surfaced without a traceback
        _unexpected(exc)
        return
    if report.failures:
        render_checks(console, report.results, title="Environment diagnosis")
        err_console.print(
            f"\n[fail]Refusing to launch: {len(report.failures)} check(s) failed.[/fail]"
        )
        raise typer.Exit(code=int(ExitCode.PRECHECK_FAILED))
    for warning in report.warnings:
        console.print(f"[warn]![/warn] {warning.name}: {warning.detail}")


def _dry_run(config: ProvisionerConfig, gateway: OciGateway) -> None:
    """Resolve everything a real launch would, then print it instead of sending it."""
    provisioner = Provisioner(config=config, gateway=gateway, reporter=ConsoleReporter(console))
    try:
        preflight = provisioner.preflight()
    except ProvisionerError as exc:
        _fail(exc)
        return

    if preflight.state.blocks_new_task or not preflight.availability_domains:
        console.print(
            "[warn]Recovery only: a pending or created task blocks a new request.[/warn]"
        )
        console.print("[muted]No LaunchInstance request was sent.[/muted]")
        raise typer.Exit(code=int(ExitCode.PRECHECK_FAILED))

    duplicate_detail = (
        f"an instance named {config.instance.display_name!r} already exists "
        f"({preflight.existing[0].lifecycle_state}) — launch would be a no-op"
        if preflight.existing
        else f"no live instance named {config.instance.display_name!r}"
    )
    request = build_dry_run_request(config, preflight, preflight.availability_domains[0])
    render_launch_request(
        console,
        request,
        profile=config.oci.profile,
        region=gateway.region,
        availability_domains=preflight.availability_domains,
        interval_seconds=config.retry.interval_seconds,
        max_runtime_hours=config.retry.max_runtime_hours,
        duplicate_detail=duplicate_detail,
        guardrail_lines=preflight.guardrail.summary_lines(),
        image_display_name=preflight.image.display_name,
    )
    console.print("\n[muted]Dry run only. No LaunchInstance request was sent.[/muted]")
    raise typer.Exit(code=int(ExitCode.OK))


def _report_outcome(config: ProvisionerConfig, outcome: Any) -> ExitCode:
    if outcome.succeeded and outcome.instance is not None:
        instance = outcome.instance
        console.print("\n[pass]Instance ready.[/pass]")
        console.print(f"  display name        : {instance.display_name}")
        console.print(f"  lifecycle state     : {instance.lifecycle_state}")
        console.print(f"  availability domain : {instance.availability_domain}")
        console.print(f"  shape               : {instance.shape}")
        console.print(
            f"  resources           : {instance.ocpus:g} OCPU / {instance.memory_in_gbs:g} GB"
        )
        console.print(f"  instance OCID       : {mask_ocid(instance.id)}")
        if outcome.vnic:
            console.print(f"  private IP          : {outcome.vnic.private_ip or '-'}")
            console.print(f"  public IP           : {outcome.vnic.public_ip or '-'}")
            if outcome.vnic.public_ip:
                # Plain and unwrapped: this is the line people copy.
                console.print()
                emit(f"  ssh {DEFAULT_SSH_USERNAME}@{outcome.vnic.public_ip}")
                console.print(
                    "  [muted]Add -i <path-to-private-key> if the matching key is not your "
                    "SSH default.[/muted]"
                )
        return ExitCode.OK

    console.print(f"\n[warn]Did not provision an instance:[/warn] {outcome.reason}")
    console.print(
        f"  attempts: {outcome.attempts}  rounds: {outcome.rounds}  "
        f"display name: {config.instance.display_name}"
    )
    if outcome.fatal:
        # Not a capacity outcome: something is wrong and waiting will not fix
        # it. Exit 1 so a supervisor treats it as a failure.
        if outcome.error_category:
            console.print(f"  error category: {outcome.error_category}")
        return ExitCode.FATAL
    return ExitCode.CAPACITY_EXHAUSTED


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


@app.command()
def status(
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to config.toml.")
    ] = None,
    display_name: Annotated[
        str | None, typer.Option(help="Look up a different display name.")
    ] = None,
) -> None:
    """Show the current state of the configured instance, as OCI reports it."""
    config = _load(config_path, _overrides(display_name=display_name))
    try:
        gateway = _make_gateway(config)
    except ProvisionerError as exc:
        _fail(exc)
        return

    name = config.instance.display_name
    try:
        instances = gateway.list_instances(config.oci.compartment_id, display_name=name)
    except Exception as exc:  # noqa: BLE001 - surfaced without a traceback
        _unexpected(exc)
        return

    live = [inst for inst in instances if inst.lifecycle_state != "TERMINATED"]
    if not live:
        console.print(f"No live instance named {name!r} in this compartment.")
        _print_local_state(config)
        raise typer.Exit(code=int(ExitCode.OK))

    for instance in live:
        console.print(f"\n[heading]{instance.display_name}[/heading]")
        console.print(f"  lifecycle state     : {instance.lifecycle_state}")
        console.print(f"  availability domain : {instance.availability_domain}")
        console.print(f"  shape               : {instance.shape}")
        console.print(
            f"  resources           : {instance.ocpus:g} OCPU / {instance.memory_in_gbs:g} GB"
        )
        console.print(f"  instance OCID       : {mask_ocid(instance.id)}")
        console.print(
            f"  created             : "
            f"{instance.time_created.isoformat() if instance.time_created else 'unknown'}"
        )
        try:
            vnic = gateway.get_primary_vnic(config.oci.compartment_id, instance.id)
        except Exception:  # noqa: BLE001 - addresses are a convenience
            vnic = None
        if vnic:
            console.print(f"  private IP          : {vnic.private_ip or '-'}")
            console.print(f"  public IP           : {vnic.public_ip or '-'}")
            if vnic.public_ip:
                console.print()
                emit(f"  ssh {DEFAULT_SSH_USERNAME}@{vnic.public_ip}")

    _print_local_state(config)


def _print_local_state(config: ProvisionerConfig) -> None:
    """Show the local run record, clearly labelled as local rather than authoritative."""
    if not config.image.image_id:
        return
    store = StateStore()
    state = store.load(request_fingerprint(config, config.image.image_id))
    if state.attempts or state.instance_id:
        console.print("\n[muted]Local run record (not authoritative):[/muted]")
        console.print(f"  [muted]attempts: {state.attempts}, rounds: {state.rounds}[/muted]")
        console.print(f"  [muted]last AD : {state.last_availability_domain or '-'}[/muted]")
        console.print(f"  [muted]outcome : {state.terminal_reason or 'in progress'}[/muted]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """Console-script entry point."""
    try:
        app()
    except SystemExit as exc:  # pragma: no cover - Typer's normal exit path
        return int(exc.code or 0)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
