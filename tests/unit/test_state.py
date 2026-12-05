"""Run state, schema handling, and idempotency-token derivation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from oci_capacity_provisioner.config import build_config
from oci_capacity_provisioner.errors import RequestOutcomeUnknown, StateIntegrityError
from oci_capacity_provisioner.state import (
    STATE_SCHEMA_VERSION,
    TOKEN_MAX_AGE_SECONDS,
    RunState,
    StateStore,
    build_idempotency_token,
    initialise_state,
    launch_request_from,
    request_fingerprint,
)
from tests.conftest import AD1, AD2

# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def test_identical_configs_share_a_fingerprint(config_document: dict):
    a = request_fingerprint(build_config(config_document), "img-1")
    b = request_fingerprint(build_config(config_document), "img-1")
    assert a == b


def test_changing_the_instance_changes_the_fingerprint(config_document: dict):
    base = request_fingerprint(build_config(config_document), "img-1")
    for section, key, value in [
        ("instance", "display_name", "other"),
        ("instance", "ocpus", 1),
        ("instance", "memory_gb", 6),
        ("instance", "boot_volume_gb", 60),
        ("instance", "assign_public_ip", False),
        ("oci", "region", "eu-frankfurt-1"),
    ]:
        mutated = {k: dict(v) for k, v in config_document.items()}
        mutated[section][key] = value
        assert request_fingerprint(build_config(mutated), "img-1") != base, (section, key)


def test_changing_the_image_changes_the_fingerprint(config_document: dict):
    config = build_config(config_document)
    assert request_fingerprint(config, "img-1") != request_fingerprint(config, "img-2")


# ---------------------------------------------------------------------------
# Idempotency tokens
# ---------------------------------------------------------------------------


def test_token_is_stable_for_the_same_request_and_domain():
    """This is what makes a timed-out launch safe to repeat verbatim."""
    assert build_idempotency_token("fp", AD1, 0) == build_idempotency_token("fp", AD1, 0)


def test_token_differs_per_availability_domain():
    """Reusing one token across domains earns an InvalidatedRetryToken."""
    assert build_idempotency_token("fp", AD1, 0) != build_idempotency_token("fp", AD2, 0)


def test_token_changes_when_the_epoch_is_bumped():
    assert build_idempotency_token("fp", AD1, 0) != build_idempotency_token("fp", AD1, 1)


def test_token_fits_within_the_oci_header_limit():
    token = build_idempotency_token("f" * 64, AD1, 7)
    assert len(token) <= 64
    assert token.startswith("ocap-")


def test_token_epoch_is_not_bumped_by_a_failed_attempt():
    state = RunState(fingerprint="fp")
    state.ensure_token_epoch()
    first = state.token_for(AD1)
    state.record_attempt(AD1, error_category="CAPACITY")
    state.record_attempt(AD1, error_category="CAPACITY")
    assert state.token_for(AD1) == first


def test_expired_token_rotates_automatically():
    state = RunState(fingerprint="fp")
    state.ensure_token_epoch()
    first = state.token_for(AD1)
    assert state.token_issued_at is not None
    stale = datetime.fromisoformat(state.token_issued_at) + timedelta(
        seconds=TOKEN_MAX_AGE_SECONDS + 1
    )
    state.ensure_token_epoch(now=stale)
    assert state.token_for(AD1) != first
    assert state.token_epoch == 2


def test_token_without_an_issue_time_is_treated_as_expired():
    assert RunState(fingerprint="fp").token_expired()


def test_corrupt_issue_time_is_treated_as_expired():
    state = RunState(fingerprint="fp", token_issued_at="not-a-timestamp")
    assert state.token_expired()


def test_explicit_rotation_bumps_the_epoch():
    state = RunState(fingerprint="fp")
    state.rotate_token()
    assert state.token_epoch == 1


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_state_round_trips(state_store: StateStore):
    state = RunState(fingerprint="abc123", display_name="demo", rounds=4)
    state_store.save(state)
    assert state_store.load("abc123").rounds == 4


def test_missing_state_returns_a_fresh_record(state_store: StateStore):
    assert state_store.load("never-seen").attempts == 0


def test_corrupt_state_file_is_rejected(state_store: StateStore):
    path = state_store.path_for("abc123")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        state_store.load("abc123")


def test_state_from_a_different_schema_is_rejected(state_store: StateStore):
    path = state_store.path_for("abc123")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 9999, "attempts": 77}), encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        state_store.load("abc123")


def test_unknown_keys_are_rejected():
    payload = RunState(fingerprint="fp").to_dict()
    payload["future_field"] = "x"
    with pytest.raises(StateIntegrityError):
        RunState.from_dict(payload)


def test_state_file_is_owner_only(state_store: StateStore):
    path = state_store.save(RunState(fingerprint="abc123"))
    assert path.stat().st_mode & 0o077 == 0


def test_state_never_persists_a_secret(state_store: StateStore, config):
    state = initialise_state(state_store, config, "ocid1.image.oc1.iad.fake")
    state.record_attempt(AD1, request_id="SENSITIVEREQUESTID12345")
    payload = json.dumps(state_store.save(state).read_text())
    for forbidden in ("BEGIN", "PRIVATE KEY", "webhook", "http://", "https://"):
        assert forbidden not in payload
    assert "SENSITIVEREQUESTID12345" not in payload


def test_recorded_request_id_is_masked():
    state = RunState(fingerprint="fp")
    state.record_attempt(AD1, request_id="ABCDEFGHIJKLMNOP")
    assert state.last_request_id == "ABCDEFGH...MNOP"


# ---------------------------------------------------------------------------
# Launch request assembly
# ---------------------------------------------------------------------------


def test_launch_request_carries_the_state_token(config, state_store: StateStore):
    state = initialise_state(state_store, config, "ocid1.image.oc1.iad.fake")
    request = launch_request_from(
        config,
        availability_domain=AD1,
        image_id="ocid1.image.oc1.iad.fake",
        ssh_authorized_keys="ssh-ed25519 AAAA test",
        state=state,
    )
    assert request.idempotency_token == state.token_for(AD1)
    assert request.availability_domain == AD1
    assert request.shape == config.instance.shape


def test_redacted_summary_masks_every_ocid(config, state_store: StateStore):
    state = initialise_state(state_store, config, "ocid1.image.oc1.iad.fakeimagevalue")
    request = launch_request_from(
        config,
        availability_domain=AD1,
        image_id="ocid1.image.oc1.iad.fakeimagevalue",
        ssh_authorized_keys="ssh-ed25519 AAAA test",
        state=state,
    )
    summary = request.redacted_summary()
    assert "..." in summary["compartment_id"]
    assert "..." in summary["subnet_id"]
    assert "ssh_authorized_keys" not in summary


def test_initialise_state_resets_per_run_counters(config, state_store: StateStore):
    first = initialise_state(state_store, config, "img")
    first.rounds = 5
    first.record_terminal("capacity_exhausted")
    state_store.save(first)

    second = initialise_state(state_store, config, "img")
    assert second.rounds == 0
    assert second.terminal_reason is None
    assert second.attempts == first.attempts  # attempts accumulate across runs


def test_utc_timestamps_are_timezone_aware():
    state = RunState(fingerprint="fp")
    state.record_attempt(AD1)
    assert state.last_attempt_at is not None
    assert state.updated_at is not None
    assert datetime.fromisoformat(state.last_attempt_at).tzinfo is not None
    assert datetime.fromisoformat(state.updated_at).utcoffset() == UTC.utcoffset(None)


def prepare_pending(config, state_store):
    state = initialise_state(state_store, config, "img")
    key = config.instance.ssh_public_key_file.read_text().strip()
    request = launch_request_from(
        config, availability_domain=AD1, image_id="img",
        ssh_authorized_keys=key, state=state,
    )
    state.prepare_launch(request)
    state_store.save(state)
    return state, request


def test_fingerprint_includes_public_key_content(config):
    assert request_fingerprint(config, "img", "ssh-ed25519 AAAA one") != request_fingerprint(
        config, "img", "ssh-ed25519 BBBB two"
    )


def test_pending_contains_canonical_identity_not_public_key(config, state_store):
    state, request = prepare_pending(config, state_store)
    saved = state_store.load(state.fingerprint)
    assert saved.pending["status"] == "PREPARED"
    assert saved.pending["token"] == request.idempotency_token
    assert saved.pending["availability_domain"] == AD1
    assert len(saved.pending["identity"]["ssh_public_key_sha256"]) == 64
    assert saved.pending["identity"] == saved.request_identity
    assert request.ssh_authorized_keys not in state_store.path_for(state.fingerprint).read_text()
    assert state_store.pending_path.stat().st_mode & 0o077 == 0
    assert state_store.directory.stat().st_mode & 0o077 == 0
    assert state_store.path_for(state.fingerprint).parent.stat().st_mode & 0o077 == 0


def test_durable_save_fsyncs_file_before_replace_and_parent_after(
    config, state_store, monkeypatch
):
    import os
    import stat
    from pathlib import Path

    events = []
    original_fsync = os.fsync
    original_replace = Path.replace

    def fsync(fd):
        events.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        return original_fsync(fd)

    def replace(path, target):
        events.append("replace")
        return original_replace(path, target)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(Path, "replace", replace)
    prepare_pending(config, state_store)
    replaces = [index for index, event in enumerate(events) if event == "replace"]
    assert len(replaces) == 2  # global marker and per-request journal
    for index in replaces:
        assert events[index - 1] == "file"
        assert events[index + 1] == "dir"


def test_pending_cannot_rotate_even_when_token_is_expired(config, state_store):
    state, request = prepare_pending(config, state_store)
    state.token_issued_at = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    old_epoch = state.token_epoch
    state.ensure_token_epoch()
    assert state.token_epoch == old_epoch
    assert state.token_for(AD1) == request.idempotency_token
    with pytest.raises(RequestOutcomeUnknown):
        state.rotate_token()
    with pytest.raises(RequestOutcomeUnknown):
        state.token_for(AD2)
    with pytest.raises(RequestOutcomeUnknown):
        state_store.clear(state.fingerprint)


def test_configuration_change_cannot_select_a_new_state(config, state_store):
    prepare_pending(config, state_store)
    changed = config.model_copy(deep=True)
    changed.instance.display_name = "another-task"
    with pytest.raises(RequestOutcomeUnknown):
        initialise_state(state_store, changed, "img")


def test_missing_pending_run_with_global_marker_is_rejected(config, state_store):
    state, _ = prepare_pending(config, state_store)
    state_store.path_for(state.fingerprint).unlink()
    with pytest.raises(StateIntegrityError):
        state_store.states()


def test_rejection_is_persisted_before_another_domain(config, state_store):
    state, _ = prepare_pending(config, state_store)
    state.mark_pending("NOT_ACCEPTED")
    state_store.save(state)
    assert not state_store.pending_path.exists()
    assert state_store.load(state.fingerprint).pending["status"] == "NOT_ACCEPTED"
    request = launch_request_from(
        config, availability_domain=AD2, image_id="img",
        ssh_authorized_keys=config.instance.ssh_public_key_file.read_text().strip(), state=state,
    )
    state.prepare_launch(request)
    state_store.save(state)
    saved = state_store.load(state.fingerprint)
    assert saved.pending_history[0]["status"] == "NOT_ACCEPTED"
    assert saved.pending["availability_domain"] == AD2


@pytest.mark.parametrize("payload", [[], None, {}, {"schema_version": 1}])
def test_incompatible_payload_is_never_a_fresh_state(payload):
    with pytest.raises(StateIntegrityError):
        RunState.from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [("attempts", "1"), ("token_epoch", -1), ("instance_id", 7), ("pending", [])],
)
def test_bad_state_types_fail_closed(field, value):
    payload = RunState(fingerprint="fp").to_dict()
    payload[field] = value
    with pytest.raises(StateIntegrityError):
        RunState.from_dict(payload)


def test_schema_is_explicitly_upgraded():
    assert STATE_SCHEMA_VERSION == 2


@pytest.mark.parametrize("status", ["ACCEPTED", "SUCCEEDED"])
def test_created_journal_without_instance_id_is_rejected(config, state_store, status):
    state, _ = prepare_pending(config, state_store)
    state.instance_id = "fake-created-instance"
    state.mark_pending("ACCEPTED")
    if status == "SUCCEEDED":
        state.mark_pending("SUCCEEDED")
    payload = state.to_dict()
    payload["instance_id"] = None
    with pytest.raises(StateIntegrityError, match="no instance identity"):
        RunState.from_dict(payload)
    if status == "SUCCEEDED":
        state.instance_id = None
        assert state.blocks_new_task
        with pytest.raises(RequestOutcomeUnknown):
            state.rotate_token()


def test_malformed_key_unicode_is_rejected(config):
    from oci_capacity_provisioner.errors import ConfigError
    with pytest.raises(ConfigError, match="valid UTF-8"):
        request_fingerprint(config, "img", chr(0xD800))


def test_stale_save_cannot_erase_pending_history(config, state_store):
    from copy import deepcopy
    state = initialise_state(state_store, config, "img")
    state_store.save(state)
    stale = deepcopy(state)
    key = config.instance.ssh_public_key_file.read_text().strip()
    request = launch_request_from(
        config, availability_domain=AD1, image_id="img", ssh_authorized_keys=key, state=state,
    )
    state.prepare_launch(request)
    state_store.save(state)
    before = state_store.path_for(state.fingerprint).read_bytes()
    with pytest.raises(StateIntegrityError, match="Stale state write"):
        state_store.save(stale)
    assert state_store.path_for(state.fingerprint).read_bytes() == before
    assert state_store.pending_path.is_file()


def test_new_nested_journal_directories_sync_existing_ancestor(tmp_path, monkeypatch):
    from oci_capacity_provisioner import state as state_module
    synced = []
    original = state_module._fsync_directory
    def sync(path):
        synced.append(path)
        original(path)
    monkeypatch.setattr(state_module, "_fsync_directory", sync)
    store = StateStore(tmp_path / "level-one" / "level-two")
    store._atomic_write(store.directory / "metadata.json", {"fake": True})
    assert tmp_path in synced
    assert tmp_path / "level-one" in synced


def test_lock_then_journal_creation_syncs_all_missing_levels(tmp_path, monkeypatch):
    from oci_capacity_provisioner import state as state_module
    from oci_capacity_provisioner.locking import RunLock
    synced = []
    original = state_module._fsync_directory
    def sync(path):
        synced.append(path)
        original(path)
    monkeypatch.setattr(state_module, "_fsync_directory", sync)
    directory = tmp_path / "level-one" / "level-two"
    lock = RunLock(directory=directory)
    lock.acquire()
    try:
        StateStore(directory)._atomic_write(directory / "metadata.json", {"fake": True})
        assert tmp_path in synced
        assert tmp_path / "level-one" in synced
    finally:
        lock.release()


def test_unknown_cannot_be_manually_demoted_or_prepared_again(config, state_store):
    state, request = prepare_pending(config, state_store)
    state.mark_pending("UNKNOWN")
    with pytest.raises(RequestOutcomeUnknown):
        state.mark_pending("NOT_ACCEPTED")
    with pytest.raises(RequestOutcomeUnknown):
        state.prepare_launch(request)


def test_pending_fsync_failure_is_an_integrity_error(config, state_store, monkeypatch):
    import os

    state = initialise_state(state_store, config, "img")

    def failed(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", failed)
    with pytest.raises(StateIntegrityError, match="Durable journal write failed"):
        state_store.save(state)


def test_global_marker_cannot_be_overwritten_by_another_request(config, state_store):
    prepare_pending(config, state_store)
    with pytest.raises(RequestOutcomeUnknown):
        state_store.save(RunState(fingerprint="another"))
