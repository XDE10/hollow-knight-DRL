"""Static regression coverage for bounded demonstration NPZ ingestion."""

from __future__ import annotations

import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import torch

from hkrl import spaces
from hkrl.models.heads import ACTION_TENSOR_DIM_NO_MACRO
from hkrl.training import demonstration_replay as replay


def _episode(*, macro: bool = False, steps: int = 4) -> dict[str, np.ndarray]:
    action_width = ACTION_TENSOR_DIM_NO_MACRO + int(macro)
    mask_width = spaces.N_MOVEMENT_X + spaces.N_AIM_Y + spaces.N_BUTTONS + spaces.N_DURATION
    if macro:
        mask_width += spaces.DEFAULT_N_MACROS + 1
    actions = np.zeros((steps, action_width), dtype=np.int64)
    actions[:, :2] = 1
    entity_mask = np.zeros((steps, 3), dtype=np.bool_)
    entity_mask[:, 0] = True
    return {
        "global": np.zeros((steps, spaces.GLOBAL_FEATURE_DIM), dtype=np.float32),
        "player": np.zeros(
            (steps, spaces.PLAYER_FEATURE_DIMS["privileged"]), dtype=np.float32
        ),
        "entities": np.zeros(
            (steps, 3, spaces.ENTITY_FEATURE_DIMS["privileged"]), dtype=np.float32
        ),
        "entity_mask": entity_mask,
        "actions": actions,
        "rewards": np.arange(steps, dtype=np.float32),
        "masks": np.ones((steps, mask_width), dtype=np.bool_),
    }


def _payload(arrays: dict[str, np.ndarray]) -> bytes:
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def _forbid_numpy_load(*args: object, **kwargs: object) -> None:
    raise AssertionError("np.load must not run before preflight accepts the archive")


@pytest.mark.parametrize("macro", [False, True])
def test_valid_demonstration_preserves_recurrent_context(macro: bool) -> None:
    data = replay.read_demonstration(Path("episode-000.npz"), _payload(_episode(macro=macro)))

    expected_noop = spaces.canonical_noop_action_values(enable_macro=macro)
    assert data["actions"].dtype == torch.int64
    assert data["prev_action"][0].tolist() == list(expected_noop)
    assert data["prev_reward"].squeeze(-1).tolist() == [0.0, 0.0, 1.0, 2.0]


def test_valid_annotations_remain_available() -> None:
    episode = _episode()
    episode.update(
        dodge_outcomes=np.zeros((4, 2), dtype=np.int8),
        safe_nail=np.zeros(4, dtype=np.bool_),
        imitation_valid=np.ones(4, dtype=np.bool_),
    )

    data = replay.read_demonstration(Path("episode-000.npz"), _payload(episode))

    assert data["dodge_outcomes"].shape == (4, 2)
    assert data["safe_nail"].dtype == torch.bool
    assert data["imitation_valid"].all()


def test_excessive_member_count_is_rejected_before_zip_indexing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for index in range(11):
            archive.writestr(f"extra-{index}.npy", b"x")

    def forbid_zip_index(*args: object, **kwargs: object) -> None:
        raise AssertionError("ZipFile must not index an excessive central directory")

    monkeypatch.setattr(replay, "ZipFile", forbid_zip_index)
    with pytest.raises(ValueError, match="too many members"):
        replay.read_demonstration(Path("episode-000.npz"), stream.getvalue())


def test_unknown_compressed_member_is_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.BytesIO(_payload(_episode()))
    with ZipFile(stream, "a", compression=ZIP_DEFLATED) as archive:
        archive.writestr("unknown.npy", b"\0" * (1024 * 1024))

    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)
    with pytest.raises(ValueError, match="unknown demonstration archive member"):
        replay.read_demonstration(Path("episode-000.npz"), stream.getvalue())


def test_oversized_member_is_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload(_episode())
    monkeypatch.setattr(replay, "_MAX_MEMBER_UNCOMPRESSED_BYTES", 1)
    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)

    with pytest.raises(ValueError, match="member exceeds size limit"):
        replay.read_demonstration(Path("episode-000.npz"), payload)


def test_excessive_dimensions_are_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = _episode()
    episode["global"] = np.zeros((4, 1, 1, spaces.GLOBAL_FEATURE_DIM), dtype=np.float32)
    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)

    with pytest.raises(ValueError, match="invalid global dimensions"):
        replay.read_demonstration(Path("episode-000.npz"), _payload(episode))


def test_unsupported_dtype_is_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = _episode()
    episode["global"] = episode["global"].astype(np.complex128)
    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)

    with pytest.raises(ValueError, match="invalid global dtype"):
        replay.read_demonstration(Path("episode-000.npz"), _payload(episode))


def test_excessive_compression_ratio_is_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload(_episode())
    monkeypatch.setattr(replay, "_MAX_COMPRESSION_RATIO", 0.5)
    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)

    with pytest.raises(ValueError, match="compression ratio limit"):
        replay.read_demonstration(Path("episode-000.npz"), payload)


def test_aggregate_storage_is_rejected_before_array_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload(_episode())
    monkeypatch.setattr(replay, "_MAX_EPISODE_STORAGE_BYTES", 1)
    monkeypatch.setattr(replay.np, "load", _forbid_numpy_load)

    with pytest.raises(ValueError, match="aggregate storage limit"):
        replay.read_demonstration(Path("episode-000.npz"), payload)


def test_compressed_archive_read_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "episode-000.npz"
    path.write_bytes(b"x" * 33)
    monkeypatch.setattr(replay, "_MAX_ARCHIVE_BYTES", 32)

    with pytest.raises(ValueError, match="compressed size limit"):
        replay._read_bounded_payload(path)
