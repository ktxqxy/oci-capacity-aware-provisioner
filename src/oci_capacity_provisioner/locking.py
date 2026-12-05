"""Single-writer guarantee for a machine.

Two provisioner processes racing on the same tenancy is the fastest way to get
two instances with the same display name and blow the free allowance, so a
machine-wide advisory lock wraps every mutating command.

The lock itself is an OS file lock (``filelock``), which the kernel releases if
the holder dies — that is what makes it crash-safe. A sidecar metadata file
records *who* holds it so a blocked run can print something better than
"resource busy", and so a genuinely stale lock (an NFS mount that survived a
reboot, say) can be diagnosed rather than blindly deleted.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from filelock import BaseFileLock, FileLock, Timeout

from oci_capacity_provisioner.constants import APP_NAME, LOCK_FILENAME, default_state_dir
from oci_capacity_provisioner.errors import LockHeldError
from oci_capacity_provisioner.state import _durable_mkdir, utc_now


@dataclass(frozen=True, slots=True)
class LockHolder:
    """Diagnostics about the process that currently owns the lock."""

    pid: int
    hostname: str
    started_at: str
    command: str
    display_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LockHolder | None:
        try:
            return cls(
                pid=int(payload["pid"]),
                hostname=str(payload.get("hostname", "")),
                started_at=str(payload.get("started_at", "")),
                command=str(payload.get("command", "")),
                display_name=str(payload.get("display_name", "")),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def age_seconds(self, now: datetime | None = None) -> float | None:
        try:
            started = datetime.fromisoformat(self.started_at)
        except ValueError:
            return None
        return ((now or utc_now()) - started).total_seconds()


def process_is_alive(pid: int) -> bool:
    """True when a process with ``pid`` currently exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # It exists; it just is not ours to signal.
        return True
    except OSError:
        return False
    return True


def process_command(pid: int) -> str | None:
    """Return the command line for ``pid``, or ``None`` if it cannot be read.

    Used to tell "PID 4242 is still our provisioner" apart from "PID 4242 was
    recycled by an unrelated program", which is the difference between waiting
    and clearing a stale lock.
    """
    if platform.system() == "Windows":  # pragma: no cover - best-effort on WSL only
        return None
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["/bin/ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = result.stdout.strip()
    return output or None


def lock_looks_stale(holder: LockHolder | None) -> tuple[bool, str]:
    """Decide whether a recorded holder is definitely gone.

    Deliberately conservative: anything ambiguous is reported as *not* stale.
    A lock is never removed automatically — the caller is told what it found and
    the user decides, after checking whether an instance already exists in OCI.
    """
    if holder is None:
        return False, "No lock metadata was recorded; cannot judge staleness."
    if holder.hostname and holder.hostname != platform.node():
        return False, (
            f"The lock was taken on host {holder.hostname!r}, not this one. "
            "Shared state directories are not supported; use a per-host state directory."
        )
    if not process_is_alive(holder.pid):
        return True, f"PID {holder.pid} is no longer running."

    current = process_command(holder.pid)
    if current is None:
        return False, f"PID {holder.pid} is running but its command line could not be read."
    if not holder.command:
        return False, f"PID {holder.pid} is running and no command was recorded to compare."

    # Compare against the command line captured when the lock was taken, rather
    # than pattern-matching for the package name. PID reuse is the failure mode
    # this guards against, and it is the *change* of command that reveals it —
    # which also means the check keeps working when the tool is invoked in an
    # unexpected way (``python -m``, a wrapper script, a test runner).
    if current.strip() == holder.command.strip():
        return False, f"PID {holder.pid} is still running the process that took the lock."
    return True, (
        f"PID {holder.pid} exists but is now a different program ({current[:80]!r}); "
        "the process that took the lock is gone."
    )


class RunLock:
    """A machine-wide advisory lock with a diagnostics sidecar."""

    def __init__(self, directory: Path | None = None, *, display_name: str = "") -> None:
        self.directory = directory or default_state_dir()
        self.lock_path = self.directory / LOCK_FILENAME
        self.meta_path = self.directory / f"{LOCK_FILENAME}.json"
        self.display_name = display_name
        self._lock: BaseFileLock = FileLock(str(self.lock_path), timeout=0)

    def read_holder(self) -> LockHolder | None:
        if not self.meta_path.is_file():
            return None
        try:
            return LockHolder.from_dict(json.loads(self.meta_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_holder(self) -> None:
        # Record the real command line so staleness can be judged by comparing
        # it later, rather than by guessing what this program looks like.
        command = process_command(os.getpid()) or " ".join(sys.argv) or APP_NAME
        holder = LockHolder(
            pid=os.getpid(),
            hostname=platform.node(),
            started_at=utc_now().isoformat(),
            command=command,
            display_name=self.display_name,
        )
        self.meta_path.write_text(json.dumps(holder.to_dict(), indent=2), encoding="utf-8")
        self.meta_path.chmod(0o600)

    def acquire(self) -> None:
        """Take the lock or raise :class:`LockHeldError` with an explanation."""
        _durable_mkdir(self.directory)
        self.directory.chmod(0o700)
        try:
            self._lock.acquire()
        except Timeout as exc:
            holder = self.read_holder()
            stale, reason = lock_looks_stale(holder)
            detail = (
                f"Another {APP_NAME} process holds the lock at {self.lock_path}."
                if holder is None
                else (
                    f"Lock at {self.lock_path} is held by PID {holder.pid} on "
                    f"{holder.hostname or 'this host'} since {holder.started_at}."
                )
            )
            if stale:
                remedy = (
                    f"{reason} The operating system should have released the lock; if this "
                    "persists, first run `oci-capacity-provisioner status` to check whether an "
                    f"instance already exists, then remove {self.lock_path} manually."
                )
            else:
                remedy = (
                    f"{reason} Wait for it to finish, or stop it with SIGTERM so it can shut "
                    "down cleanly. Never delete the lock file while a run is in progress."
                )
            raise LockHeldError(detail, remedy=remedy) from exc
        self._write_holder()

    def release(self) -> None:
        with contextlib.suppress(OSError):
            self.meta_path.unlink(missing_ok=True)
        with contextlib.suppress(Exception):
            self._lock.release()

    @property
    def is_locked(self) -> bool:
        return bool(self._lock.is_locked)

    @contextlib.contextmanager
    def held(self) -> Iterator[RunLock]:
        self.acquire()
        try:
            yield self
        finally:
            self.release()
