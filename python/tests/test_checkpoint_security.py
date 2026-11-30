"""Security-boundary tests for checkpoint download and activation."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import torch

from hkrl.learner.checkpoint_payload import (
    DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
    validate_checkpoint_payload,
)
from hkrl.worker import checkpoint_client as checkpoint_client_module
from hkrl.worker.checkpoint_client import CheckpointClient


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
    limits = replace(DEFAULT_CHECKPOINT_PAYLOAD_LIMITS, max_tensor_elements=1)
    load_locations: list[str] = []

    def fake_load(*args: Any, map_location: str, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        load_locations.append(map_location)
        if map_location != "meta":
            raise AssertionError("CPU load must not run after metadata validation fails")
        return {"model_state_dict": {"weight": torch.empty(2, device="meta")}}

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
