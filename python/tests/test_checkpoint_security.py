"""Checkpoint authenticity, download limits, identity binding, and rollback tests."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import hkrl.worker.checkpoint_client as checkpoint_client_module
import pytest
import torch
from hkrl.learner.checkpoint_payload import (
    DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
    validate_checkpoint_payload,
)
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
    def get_bytes(
        url: str,
        *,
        auth_token: str | None,
        timeout_s: float,
        max_bytes: int,
        resource: str,
    ) -> bytes:
        assert auth_token is None
        assert timeout_s > 0
        assert max_bytes > 0
        assert resource
        assert url.startswith(BASE_URL)
        payload = files[url.removeprefix(BASE_URL)]
        if len(payload) > max_bytes:
            raise ValueError(f"{resource} exceeds the {max_bytes}-byte limit")
        return payload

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


class _Response:
    def __init__(self, payload: bytes, content_length: str | None = None) -> None:
        self._body = BytesIO(payload)
        self.headers = {} if content_length is None else {"Content-Length": content_length}
        self.read_sizes: list[int] = []
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        chunk = self._body.read(size)
        self.bytes_read += len(chunk)
        return chunk


def test_declared_http_body_limit_rejected_before_read() -> None:
    response = _Response(b"small", content_length="6")

    with pytest.raises(ValueError, match="exceeds the 5-byte limit"):
        checkpoint_client_module._read_http_response(
            response,
            max_bytes=5,
            resource="checkpoint index",
        )

    assert response.read_sizes == []


def test_streamed_http_body_stops_at_limit() -> None:
    response = _Response(b"oversized")

    with pytest.raises(ValueError, match="exceeds the 4-byte limit"):
        checkpoint_client_module._read_http_response(
            response,
            max_bytes=4,
            resource="checkpoint",
        )

    assert response.bytes_read == 5
    assert response.read_sizes == [5]


def test_local_index_limit_rejects_oversized_file(tmp_path: Path) -> None:
    (tmp_path / "index.jsonl").write_bytes(b"12345")
    client = CheckpointClient(str(tmp_path), max_index_bytes=4)

    with pytest.raises(ValueError, match="checkpoint index exceeds the 4-byte limit"):
        client.latest_version()


def test_local_checkpoint_limit_rejects_oversized_file(tmp_path: Path) -> None:
    checkpoint = b"12345"
    (tmp_path / "checkpoint.pt").write_bytes(checkpoint)
    _write_index(tmp_path, checkpoint)
    client = CheckpointClient(str(tmp_path), max_checkpoint_bytes=4)

    with pytest.raises(ValueError, match="checkpoint exceeds the 4-byte limit"):
        client.pull(1)


def test_metadata_budget_rejects_before_cpu_load(monkeypatch: pytest.MonkeyPatch) -> None:
    archive = _serialize_checkpoint({"weight": torch.ones(1)})
    limits = replace(DEFAULT_CHECKPOINT_PAYLOAD_LIMITS, max_tensor_elements=2)
    load_locations: list[str] = []

    def fake_load(*args: Any, map_location: str, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        load_locations.append(map_location)
        if map_location != "meta":
            raise AssertionError("CPU load must not run after metadata validation fails")
        return {"model_state_dict": {"weight": torch.empty(2, 2, device="meta")}}

    monkeypatch.setattr(checkpoint_client_module.torch, "load", fake_load)

    with pytest.raises(ValueError, match="per-tensor element budget"):
        checkpoint_client_module._load_checkpoint_payload(
            archive,
            expected_model_state=None,
            max_checkpoint_bytes=len(archive),
            limits=limits,
        )

    assert load_locations == ["meta"]


def test_archive_rejects_compressed_members() -> None:
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", b"\x80\x04N.")
    checkpoint = output.getvalue()

    with pytest.raises(ValueError, match="must not contain compressed members"):
        checkpoint_client_module._validate_checkpoint_archive(
            checkpoint,
            max_checkpoint_bytes=len(checkpoint),
            max_members=4,
        )


def test_payload_rejects_tensor_count_budget() -> None:
    limits = replace(DEFAULT_CHECKPOINT_PAYLOAD_LIMITS, max_tensors=1)
    payload = {"model_state_dict": {"first": torch.ones(1), "second": torch.ones(1)}}

    with pytest.raises(ValueError, match="too many tensors"):
        validate_checkpoint_payload(payload, limits=limits)


def test_payload_rejects_storage_budget() -> None:
    limits = replace(DEFAULT_CHECKPOINT_PAYLOAD_LIMITS, max_storage_bytes=4)
    backing = torch.ones(2, dtype=torch.float32)
    payload = {"model_state_dict": {"weight": backing[:1]}}

    with pytest.raises(ValueError, match="tensor storage budget"):
        validate_checkpoint_payload(payload, limits=limits)


def test_payload_rejects_nesting_budget() -> None:
    limits = replace(DEFAULT_CHECKPOINT_PAYLOAD_LIMITS, max_nesting_depth=2)
    payload = {"model_state_dict": {"nested": {"weight": torch.ones(1)}}}

    with pytest.raises(ValueError, match="nesting depth"):
        validate_checkpoint_payload(payload, limits=limits)


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        ({}, "keys do not match"),
        ({"weight": torch.ones(3)}, "shape does not match"),
        ({"weight": torch.ones(2, dtype=torch.float64)}, "dtype does not match"),
    ],
)
def test_payload_rejects_model_schema_mismatch(
    candidate: dict[str, torch.Tensor],
    message: str,
) -> None:
    expected = {"weight": torch.ones(2, dtype=torch.float32)}

    with pytest.raises(ValueError, match=message):
        validate_checkpoint_payload(
            {"model_state_dict": candidate},
            expected_model_state=expected,
        )


def test_checkpoint_round_trip_preserves_expected_model(tmp_path: Path) -> None:
    expected = {"weight": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    checkpoint = _serialize_checkpoint(expected, policy_version=7)
    (tmp_path / "checkpoint.pt").write_bytes(checkpoint)
    _write_index(tmp_path, checkpoint)
    client = CheckpointClient(str(tmp_path), max_checkpoint_bytes=len(checkpoint))

    loaded = client.pull(1, expected_model_state=expected)

    assert loaded["policy_version"] == 7
    loaded_model = loaded["model_state_dict"]
    assert isinstance(loaded_model, dict)
    loaded_weight = loaded_model["weight"]
    assert isinstance(loaded_weight, torch.Tensor)
    assert torch.equal(loaded_weight, expected["weight"])
    assert client.current_version == 1


def _serialize_checkpoint(
    model_state: dict[str, torch.Tensor],
    *,
    policy_version: int = 1,
) -> bytes:
    output = BytesIO()
    torch.save(
        {"model_state_dict": model_state, "policy_version": policy_version},
        output,
    )
    return output.getvalue()


def _write_index(root: Path, checkpoint: bytes) -> None:
    metadata = {
        "version": 1,
        "path": "checkpoint.pt",
        "sha256": hashlib.sha256(checkpoint).hexdigest(),
        "policy_version": 1,
        "created_step": 1,
    }
    (root / "index.jsonl").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
