"""Security boundary tests for checkpoint and rollout filesystem operations."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from hkrl.learner.checkpoint_registry import CheckpointMeta, CheckpointRegistry
from hkrl.training import local_session
from hkrl.training.batch_io import save_serialized_rollout_batch
from hkrl.training.local_session import LocalSession
from hkrl.utils.secure_files import atomic_write_bytes, read_bytes_no_follow

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name == "nt", reason="symlink creation requires Windows privileges")
def test_atomic_writes_replace_links_without_following_them(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")

    target = tmp_path / "checkpoint.pt"
    target.symlink_to(outside)
    atomic_write_bytes(target, b"checkpoint")

    assert outside.read_bytes() == b"outside"
    assert not target.is_symlink()
    assert target.read_bytes() == b"checkpoint"


@pytest.mark.skipif(os.name == "nt", reason="symlink creation requires Windows privileges")
def test_registry_rejects_linked_index_and_replaces_linked_checkpoint(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    registry_root = tmp_path / "registry"
    registry_root.mkdir()
    (registry_root / "index.jsonl").symlink_to(outside)

    with pytest.raises(OSError):
        CheckpointRegistry(str(registry_root))
    assert outside.read_bytes() == b"outside"

    (registry_root / "index.jsonl").unlink()
    (registry_root / "checkpoint_v000001.pt").symlink_to(outside)
    registry = CheckpointRegistry(str(registry_root))
    registry.publish({"model_state_dict": {}, "policy_version": 0}, 0, 0)

    assert outside.read_bytes() == b"outside"
    assert not (registry_root / "checkpoint_v000001.pt").is_symlink()


def test_restore_loads_the_bytes_whose_hash_was_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verified = b"verified checkpoint"
    substituted = b"substituted checkpoint"
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(verified)
    meta = CheckpointMeta(1, checkpoint.name, hashlib.sha256(verified).hexdigest(), 0, 0)

    session = LocalSession.__new__(LocalSession)
    session.registry = cast(
        Any,
        SimpleNamespace(latest=lambda: meta, resolve_path=lambda _: checkpoint),
    )
    session.identity = {"run": "expected"}
    session.update = 0
    session.steps = 0
    session.wall_seconds = 0.0
    session.last_checkpoint = None
    loaded: list[bytes] = []

    def read_then_replace(path: Path) -> bytes:
        payload = path.read_bytes()
        path.write_bytes(substituted)
        return payload

    def load_verified(source: io.BytesIO, **_: Any) -> dict[str, Any]:
        loaded.append(source.read())
        return {
            "run_identity": session.identity,
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "rng_state": {},
            "update": 1,
            "step": 2,
            "wall_seconds": 3.0,
        }

    monkeypatch.setattr(local_session, "read_bytes_no_follow", read_then_replace)
    monkeypatch.setattr(local_session.torch, "load", load_verified)
    monkeypatch.setattr(local_session, "restore_rng", lambda *_: None)
    model = SimpleNamespace(load_state_dict=lambda *_args, **_kwargs: None)
    algo = SimpleNamespace(optimizer=SimpleNamespace(load_state_dict=lambda *_: None))

    assert session.restore(model, algo)
    assert checkpoint.read_bytes() == substituted
    assert loaded == [verified]


@pytest.mark.skipif(os.name == "nt", reason="symlink creation requires Windows privileges")
def test_rollout_write_ignores_predictable_temporary_link(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    target = tmp_path / "rollout.npz"
    old_temporary = tmp_path / ".rollout.npz.tmp"
    old_temporary.symlink_to(outside)

    save_serialized_rollout_batch(target, b"rollout")

    assert outside.read_bytes() == b"outside"
    assert old_temporary.is_symlink()
    assert target.read_bytes() == b"rollout"


@pytest.mark.skipif(os.name == "nt", reason="symlink creation requires Windows privileges")
def test_online_staging_replaces_links_without_overwriting_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts/sisters/_lib"))
    from checkpoint_update import commit_checkpoint

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staging = work_dir / ".checkpoint-update"
    staging.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    (staging / "champion.pt").symlink_to(outside)
    source = tmp_path / "source.pt"
    source.write_bytes(b"checkpoint")

    commit_checkpoint(work_dir, {"champion.pt": source})

    assert outside.read_bytes() == b"outside"
    assert (work_dir / "champion.pt").read_bytes() == b"checkpoint"

    with pytest.raises(ValueError, match="Invalid pending checkpoint filename"):
        commit_checkpoint(work_dir, {"../escaped.pt": source})
    assert not (tmp_path / "escaped.pt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link identity check")
def test_sensitive_read_rejects_hard_link_alias(tmp_path: Path) -> None:
    original = tmp_path / "original.pt"
    original.write_bytes(b"checkpoint")
    alias = tmp_path / "alias.pt"
    os.link(original, alias)

    with pytest.raises(OSError, match="multiple hard links"):
        read_bytes_no_follow(alias)


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory ownership check")
def test_atomic_write_rejects_replaceable_directory_chain(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    private = shared / "private"
    private.mkdir(mode=0o700)

    with pytest.raises(PermissionError, match="replaceable through writable directory"):
        atomic_write_bytes(private / "checkpoint.pt", b"checkpoint")
