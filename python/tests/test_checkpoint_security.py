"""Checkpoint authenticity, identity binding, and rollback regression tests."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import hkrl.worker.checkpoint_client as checkpoint_client_module
from hkrl.learner.checkpoint_registry import (
    CheckpointMeta,
    CheckpointRegistry,
    checkpoint_manifest_hmac,
)
from hkrl.worker.checkpoint_client import CheckpointClient

BASE_URL = "https://registry.example/checkpoints/"
MANIFEST_KEY = b"independent-checkpoint-key-material"
RUN_ID = "sisters-training-run"
MODEL_CONFIG_DIGEST = "a" * 64


def _state(policy_version: int) -> dict[str, object]:
    return {
        "model_state_dict": {"weight": torch.tensor([float(policy_version)])},
        "policy_version": policy_version,
    }


def _registry_files(root: Path) -> dict[str, bytes]:
    files = {"index.jsonl": (root / "index.jsonl").read_bytes()}
    for checkpoint in root.glob("checkpoint_*.pt"):
        files[checkpoint.name] = checkpoint.read_bytes()
    return files


def _serve_registry(
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, bytes],
) -> None:
    def get_bytes(url: str, *, auth_token: str | None, timeout_s: float) -> bytes:
        assert auth_token is None
        assert timeout_s > 0
        assert url.startswith(BASE_URL)
        return files[url.removeprefix(BASE_URL)]

    monkeypatch.setattr(checkpoint_client_module, "_http_get_bytes", get_bytes)


def _remote_client(tmp_path: Path, *, run_id: str = RUN_ID) -> CheckpointClient:
    return CheckpointClient(
        BASE_URL,
        manifest_key=MANIFEST_KEY,
        expected_run_id=run_id,
        expected_model_config_digest=MODEL_CONFIG_DIGEST,
        rollback_state_path=tmp_path / "accepted-checkpoint.json",
    )


def _meta_line(meta: CheckpointMeta) -> bytes:
    return (json.dumps(asdict(meta), sort_keys=True) + "\n").encode()


def test_remote_client_requires_https_and_independent_trust(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must use HTTPS"):
        CheckpointClient("http://registry.example/checkpoints")

    with pytest.raises(ValueError, match="independent manifest_key"):
        CheckpointClient(
            BASE_URL,
            expected_run_id=RUN_ID,
            expected_model_config_digest=MODEL_CONFIG_DIGEST,
            rollback_state_path=tmp_path / "floor.json",
        )

    with pytest.raises(ValueError, match="cannot be disabled"):
        CheckpointClient(
            BASE_URL,
            verify_hash=False,
            manifest_key=MANIFEST_KEY,
            expected_run_id=RUN_ID,
            expected_model_config_digest=MODEL_CONFIG_DIGEST,
            rollback_state_path=tmp_path / "floor.json",
        )


def test_remote_client_rejects_matching_tampered_index_and_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry_root = tmp_path / "registry"
    registry = CheckpointRegistry(
        str(registry_root),
        manifest_key=MANIFEST_KEY,
        run_id=RUN_ID,
        model_config_digest=MODEL_CONFIG_DIGEST,
    )
    meta = registry.publish(_state(1), policy_version=1, step=10)
    files = _registry_files(registry_root)
    _serve_registry(monkeypatch, files)

    client = _remote_client(tmp_path)
    assert client.latest_version() == 1
    state = client.pull(1)
    assert state["policy_version"] == 1
    client.record_accepted(1, state)

    tampered_meta = json.loads(files["index.jsonl"])
    tampered_meta["sha256"] = "f" * 64
    files["index.jsonl"] = (json.dumps(tampered_meta) + "\n").encode()
    files[meta.path] = b"attacker-selected checkpoint"
    with pytest.raises(ValueError, match="manifest authentication failed"):
        client.latest_version()


def test_remote_client_rejects_cross_run_and_payload_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry_root = tmp_path / "registry"
    registry = CheckpointRegistry(
        str(registry_root),
        manifest_key=MANIFEST_KEY,
        run_id=RUN_ID,
        model_config_digest=MODEL_CONFIG_DIGEST,
    )
    registry.publish(_state(1), policy_version=1, step=10)
    files = _registry_files(registry_root)
    _serve_registry(monkeypatch, files)

    with pytest.raises(ValueError, match="another run or model"):
        _remote_client(tmp_path, run_id="another-run").latest_version()

    client = _remote_client(tmp_path)
    state = client.pull(1)
    binding = state["checkpoint_manifest"]
    assert isinstance(binding, dict)
    binding["run_id"] = "another-run"
    with pytest.raises(ValueError, match="does not match"):
        client.record_accepted(1, state)


def test_remote_client_persists_all_rollback_floors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry_root = tmp_path / "registry"
    registry = CheckpointRegistry(
        str(registry_root),
        manifest_key=MANIFEST_KEY,
        run_id=RUN_ID,
        model_config_digest=MODEL_CONFIG_DIGEST,
    )
    first = registry.publish(_state(1), policy_version=1, step=10)
    second = registry.publish(_state(2), policy_version=2, step=20)
    files = _registry_files(registry_root)
    full_index = files["index.jsonl"]
    _serve_registry(monkeypatch, files)

    client = _remote_client(tmp_path)
    state = client.pull(second.version)
    client.record_accepted(second.version, state)

    restarted = _remote_client(tmp_path)
    assert restarted.latest_version() == second.version
    assert restarted.pull(second.version)["policy_version"] == 2

    files["index.jsonl"] = full_index.splitlines(keepends=True)[0]
    with pytest.raises(ValueError, match="version regressed"):
        restarted.latest_version()

    regressed_policy = CheckpointMeta(
        version=3,
        path=first.path,
        sha256=first.sha256,
        policy_version=1,
        created_step=20,
        run_id=RUN_ID,
        model_config_digest=MODEL_CONFIG_DIGEST,
    )
    regressed_policy.manifest_hmac = checkpoint_manifest_hmac(
        regressed_policy,
        MANIFEST_KEY,
    )
    files["index.jsonl"] = _meta_line(regressed_policy)
    with pytest.raises(ValueError, match="policy_version regressed"):
        restarted.latest_version()

    regressed_step = CheckpointMeta(
        version=3,
        path=first.path,
        sha256=first.sha256,
        policy_version=2,
        created_step=10,
        run_id=RUN_ID,
        model_config_digest=MODEL_CONFIG_DIGEST,
    )
    regressed_step.manifest_hmac = checkpoint_manifest_hmac(
        regressed_step,
        MANIFEST_KEY,
    )
    files["index.jsonl"] = _meta_line(regressed_step)
    with pytest.raises(ValueError, match="created_step regressed"):
        restarted.latest_version()


def test_unsigned_local_registry_behavior_is_preserved(tmp_path: Path) -> None:
    registry = CheckpointRegistry(str(tmp_path / "registry"))
    meta = registry.publish(_state(4), policy_version=4, step=40)

    client = CheckpointClient(registry.root)
    assert client.latest_version() == meta.version
    assert client.pull(meta.version)["policy_version"] == 4
