"""Episode-local replay for supervised movement and buttons alongside local recurrent PPO."""

from __future__ import annotations

import hashlib
import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np
import torch
from torch import Tensor

from hkrl import spaces
from hkrl.models.base import ActorCritic
from hkrl.models.heads import ACTION_TENSOR_DIM_NO_MACRO, CompositeActionDistribution
from hkrl.training.sisters_dodges import DODGE_BUTTONS

DEMO_OBS = ("global", "player", "entities", "entity_mask", "prev_action", "prev_reward")

_REQUIRED_ARRAYS = frozenset(
    {"global", "player", "entities", "entity_mask", "actions", "rewards", "masks"}
)
_OPTIONAL_ARRAYS = frozenset({"dodge_outcomes", "safe_nail", "imitation_valid"})
_ALLOWED_ARRAYS = _REQUIRED_ARRAYS | _OPTIONAL_ARRAYS

_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_CENTRAL_DIRECTORY_BYTES = 64 * 1024
_MAX_MEMBER_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
_MAX_EPISODE_STORAGE_BYTES = 512 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 2_000
_MAX_NPY_HEADER_BYTES = 16 * 1024
_MAX_ARRAY_DIMENSIONS = 3
_MAX_ARRAY_ELEMENTS = 64_000_000
_MAX_EPISODE_STEPS = 1_000_000

_END_OF_CENTRAL_DIRECTORY = struct.Struct("<4s4H2LH")
_END_OF_CENTRAL_DIRECTORY_SIGNATURE = b"PK\x05\x06"

_FLOAT_DTYPES = frozenset(np.dtype(name) for name in ("float16", "float32", "float64"))
_INTEGER_DTYPES = frozenset(np.dtype(name) for name in ("int8", "int16", "int32", "int64", "uint8"))
_MASK_DTYPES = frozenset(np.dtype(name) for name in ("bool", "int8", "uint8"))
_BOOL_DTYPES = frozenset({np.dtype("bool")})
_ALLOWED_DTYPES = {
    "global": _FLOAT_DTYPES,
    "player": _FLOAT_DTYPES,
    "entities": _FLOAT_DTYPES,
    "entity_mask": _MASK_DTYPES,
    "actions": _INTEGER_DTYPES,
    "rewards": _FLOAT_DTYPES | _INTEGER_DTYPES,
    "masks": _MASK_DTYPES,
    "dodge_outcomes": _INTEGER_DTYPES,
    "safe_nail": _BOOL_DTYPES,
    "imitation_valid": _BOOL_DTYPES,
}


@dataclass(frozen=True)
class _ArrayHeader:
    shape: tuple[int, ...]
    dtype: np.dtype
    nbytes: int


def split_demonstrations(directory: Path) -> tuple[list[Path], list[Path]]:
    """Hold out every fourth whole episode in collector order."""
    files = sorted(directory.glob("episode-*.npz"))
    return [p for i, p in enumerate(files) if i % 4 != 3], files[3::4]


def _read_bounded_payload(path: Path) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_ARCHIVE_BYTES + 1)
    if len(payload) > _MAX_ARCHIVE_BYTES:
        raise ValueError(f"demonstration archive exceeds compressed size limit: {path}")
    return payload


def _central_directory_member_count(path: Path, payload: bytes) -> int:
    """Reject oversized or multi-disk ZIP directories before ZipFile indexes their entries."""
    if len(payload) > _MAX_ARCHIVE_BYTES:
        raise ValueError(f"demonstration archive exceeds compressed size limit: {path}")
    search_start = max(0, len(payload) - (65_535 + _END_OF_CENTRAL_DIRECTORY.size))
    search_end = len(payload)
    record: tuple[bytes, int, int, int, int, int, int, int] | None = None
    record_offset = -1
    while search_end > search_start:
        offset = payload.rfind(
            _END_OF_CENTRAL_DIRECTORY_SIGNATURE,
            search_start,
            search_end,
        )
        if offset < 0:
            break
        if offset + _END_OF_CENTRAL_DIRECTORY.size > len(payload):
            search_end = offset
            continue
        candidate = _END_OF_CENTRAL_DIRECTORY.unpack_from(payload, offset)
        if offset + _END_OF_CENTRAL_DIRECTORY.size + candidate[-1] == len(payload):
            record = candidate
            record_offset = offset
            break
        search_end = offset
    if record is None:
        raise ValueError(f"invalid demonstration ZIP directory: {path}")

    (
        _,
        disk_number,
        directory_disk,
        disk_members,
        total_members,
        directory_size,
        directory_offset,
        _,
    ) = record
    if (
        disk_number != 0
        or directory_disk != 0
        or disk_members != total_members
        or total_members == 0xFFFF
        or directory_size == 0xFFFFFFFF
        or directory_offset == 0xFFFFFFFF
    ):
        raise ValueError(f"multi-disk or ZIP64 demonstration archive is not supported: {path}")
    if total_members > len(_ALLOWED_ARRAYS):
        raise ValueError(f"demonstration archive has too many members: {path}")
    if directory_size > _MAX_CENTRAL_DIRECTORY_BYTES:
        raise ValueError(f"demonstration ZIP directory exceeds size limit: {path}")
    if directory_offset + directory_size != record_offset:
        raise ValueError(f"invalid demonstration ZIP directory bounds: {path}")
    return total_members


def _read_array_header(path: Path, archive: ZipFile, member: ZipInfo) -> _ArrayHeader:
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        # Older NumPy type stubs omit the runtime header-size keyword.
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(  # type: ignore[call-arg]
                stream, max_header_size=_MAX_NPY_HEADER_BYTES
            )
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(  # type: ignore[call-arg]
                stream, max_header_size=_MAX_NPY_HEADER_BYTES
            )
        else:
            raise ValueError(f"unsupported NPY version in demonstration archive: {path}")
        data_offset = stream.tell()

    name = member.filename.removesuffix(".npy")
    dtype = np.dtype(dtype)
    if not dtype.isnative or dtype not in _ALLOWED_DTYPES[name]:
        raise ValueError(f"invalid {name} dtype in demonstration archive: {path}")
    if len(shape) > _MAX_ARRAY_DIMENSIONS or any(
        not isinstance(dimension, int) or dimension < 0 or dimension > _MAX_EPISODE_STEPS
        for dimension in shape
    ):
        raise ValueError(f"invalid {name} dimensions in demonstration archive: {path}")
    elements = math.prod(shape)
    if elements > _MAX_ARRAY_ELEMENTS:
        raise ValueError(f"{name} exceeds demonstration element limit: {path}")
    nbytes = elements * dtype.itemsize
    if nbytes > _MAX_MEMBER_UNCOMPRESSED_BYTES:
        raise ValueError(f"{name} exceeds demonstration storage limit: {path}")
    if data_offset + nbytes != member.file_size:
        raise ValueError(f"invalid {name} NPY payload size in demonstration archive: {path}")
    return _ArrayHeader(tuple(shape), dtype, nbytes)


def _validate_array_shapes(path: Path, arrays: dict[str, _ArrayHeader]) -> None:
    action_shape = arrays["actions"].shape
    if (
        len(action_shape) != 2
        or action_shape[0] == 0
        or action_shape[0] > _MAX_EPISODE_STEPS
        or action_shape[1] not in (ACTION_TENSOR_DIM_NO_MACRO, ACTION_TENSOR_DIM_NO_MACRO + 1)
    ):
        raise ValueError(f"invalid packed demonstration actions: {path}")
    steps = action_shape[0]
    if any(not header.shape or header.shape[0] != steps for header in arrays.values()):
        raise ValueError(f"inconsistent or empty demonstration episode: {path}")

    if arrays["global"].shape != (steps, spaces.GLOBAL_FEATURE_DIM):
        raise ValueError(f"invalid global observations in demonstration archive: {path}")
    player_shape = arrays["player"].shape
    if len(player_shape) != 2 or player_shape[1] not in spaces.PLAYER_FEATURE_DIMS.values():
        raise ValueError(f"invalid player observations in demonstration archive: {path}")
    entity_shape = arrays["entities"].shape
    if (
        len(entity_shape) != 3
        or entity_shape[1] == 0
        or entity_shape[2] not in spaces.ENTITY_FEATURE_DIMS.values()
    ):
        raise ValueError(f"invalid entity observations in demonstration archive: {path}")
    if arrays["entity_mask"].shape != entity_shape[:2]:
        raise ValueError(f"invalid entity mask in demonstration archive: {path}")
    if arrays["rewards"].shape not in ((steps,), (steps, 1)):
        raise ValueError(f"invalid rewards in demonstration archive: {path}")

    mask_shape = arrays["masks"].shape
    minimum_mask = spaces.N_MOVEMENT_X + spaces.N_AIM_Y + spaces.N_BUTTONS + spaces.N_DURATION
    maximum_mask = minimum_mask + spaces.DEFAULT_N_MACROS + 1
    expected_mask_range = (
        range(minimum_mask + 1, maximum_mask + 1)
        if action_shape[1] == ACTION_TENSOR_DIM_NO_MACRO + 1
        else range(minimum_mask, minimum_mask + 1)
    )
    if len(mask_shape) != 2 or mask_shape[1] not in expected_mask_range:
        raise ValueError(f"invalid action masks in demonstration archive: {path}")
    if "dodge_outcomes" in arrays and arrays["dodge_outcomes"].shape != (
        steps,
        len(DODGE_BUTTONS),
    ):
        raise ValueError(f"invalid dodge outcomes: {path}")
    if "safe_nail" in arrays and (
        "dodge_outcomes" not in arrays or arrays["safe_nail"].shape != (steps,)
    ):
        raise ValueError(f"invalid counterattack labels: {path}")
    if "imitation_valid" in arrays and arrays["imitation_valid"].shape != (steps,):
        raise ValueError(f"invalid demonstration target mask: {path}")

    # Include the derived long actions, float previous actions, and recurrent rewards.
    projected_storage = sum(header.nbytes for header in arrays.values())
    projected_storage += math.prod(action_shape) * (
        np.dtype("int64").itemsize + np.dtype("float32").itemsize
    )
    projected_storage += steps * np.dtype("float32").itemsize * 2
    if projected_storage > _MAX_EPISODE_STORAGE_BYTES:
        raise ValueError(f"demonstration episode exceeds aggregate storage limit: {path}")


def _preflight_demonstration(path: Path, payload: bytes) -> tuple[str, ...]:
    expected_members = {f"{name}.npy": name for name in _ALLOWED_ARRAYS}
    directory_members = _central_directory_member_count(path, payload)
    try:
        with ZipFile(io.BytesIO(payload), "r") as archive:
            members = archive.infolist()
            if len(members) != directory_members or len(members) > len(_ALLOWED_ARRAYS):
                raise ValueError(f"invalid demonstration archive member count: {path}")
            filenames = [member.filename for member in members]
            if len(set(filenames)) != len(filenames):
                raise ValueError(f"duplicate demonstration archive member: {path}")
            names = {expected_members.get(filename) for filename in filenames}
            if None in names:
                raise ValueError(f"unknown demonstration archive member: {path}")
            present = {name for name in names if name is not None}
            missing = _REQUIRED_ARRAYS - present
            if missing:
                raise ValueError(f"missing demonstration arrays {sorted(missing)}: {path}")

            total_uncompressed = 0
            for member in members:
                if member.flag_bits & 0x1:
                    raise ValueError(f"encrypted demonstration archive member: {path}")
                if member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                    raise ValueError(f"unsupported demonstration compression method: {path}")
                if member.file_size > _MAX_MEMBER_UNCOMPRESSED_BYTES:
                    raise ValueError(f"demonstration archive member exceeds size limit: {path}")
                if member.file_size and not member.compress_size:
                    raise ValueError(f"invalid demonstration member compression size: {path}")
                if member.file_size > max(1, member.compress_size) * _MAX_COMPRESSION_RATIO:
                    raise ValueError(
                        f"demonstration member exceeds compression ratio limit: {path}"
                    )
                total_uncompressed += member.file_size
            if total_uncompressed > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError(f"demonstration archive exceeds total size limit: {path}")

            headers = {
                expected_members[member.filename]: _read_array_header(path, archive, member)
                for member in members
            }
            _validate_array_shapes(path, headers)
            return tuple(headers)
    except BadZipFile as exc:
        raise ValueError(f"invalid demonstration ZIP archive: {path}") from exc


def read_demonstration(path: Path, payload: bytes) -> dict[str, Tensor]:
    """Validate resource bounds, then recover the live worker's recurrent context."""
    names = _preflight_demonstration(path, payload)
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        episode = {key: torch.from_numpy(archive[key]) for key in names}
    actions = episode["actions"].long()
    macro = actions.shape[-1] == ACTION_TENSOR_DIM_NO_MACRO + 1
    noop = actions.new_tensor(spaces.canonical_noop_action_values(enable_macro=macro))
    episode["prev_action"] = torch.cat((noop[None], actions[:-1])).float()
    rewards = episode["rewards"].float().reshape(-1, 1)
    episode["prev_reward"] = torch.cat((torch.zeros_like(rewards[:1]), rewards[:-1]))
    episode["actions"] = actions
    return episode


def compact_obs(data: dict[str, Tensor]) -> dict[str, Tensor]:
    """Discard only entity columns padded in every frame of this minibatch."""
    obs = {key: data[key] for key in DEMO_OBS}
    keep = obs["entity_mask"].bool().any(dim=(0, 1))
    if not keep.any():
        keep[0] = True
    obs["entities"] = obs["entities"][:, :, keep]
    obs["entity_mask"] = obs["entity_mask"][:, :, keep]
    return obs


class DemonstrationReplay:
    def __init__(self, directory: Path, length: int, burn_in: int) -> None:
        self.length = length
        self.burn_in = burn_in
        self.episodes: list[dict[str, Tensor]] = []
        self.windows: list[tuple[int, int]] = []
        self.dodge_windows: list[int] = []
        self.counter_windows: list[int] = []
        self.hashes: dict[str, str] = {}
        files, holdout = split_demonstrations(directory)
        if not holdout or length <= 0 or burn_in < 0:
            raise ValueError("demonstration replay needs a whole-episode split and valid lengths")
        for path in files:
            payload = _read_bounded_payload(path)
            data = read_demonstration(path, payload)
            episode = {key: data[key] for key in (*DEMO_OBS, "actions", "masks")}
            actions = episode["actions"]
            index = len(self.episodes)
            if "dodge_outcomes" in data:
                grades = data["dodge_outcomes"]
                if (
                    grades.shape != (len(actions), len(DODGE_BUTTONS))
                    or not ((grades >= -1) & (grades <= 2)).all()
                ):
                    raise ValueError(f"invalid dodge outcomes: {path}")
                episode["dodge_outcomes"] = grades
            if "safe_nail" in data:
                if (
                    "dodge_outcomes" not in episode
                    or data["safe_nail"].shape != (len(actions),)
                    or data["safe_nail"].dtype != torch.bool
                ):
                    raise ValueError(f"invalid counterattack labels: {path}")
                episode["safe_nail"] = data["safe_nail"]
            if "imitation_valid" in data:
                eligible = data["imitation_valid"]
                if eligible.dtype != torch.bool or eligible.shape != (len(actions),):
                    raise ValueError(f"invalid demonstration target mask: {path}")
                episode["imitation_valid"] = eligible
            if self.episodes and self.episodes[0].keys() != episode.keys():
                raise ValueError("cannot mix annotated and unannotated demonstrations")
            for start in range(0, len(actions), length):
                if (
                    "imitation_valid" in episode
                    and not episode["imitation_valid"][start : start + length].any()
                ):
                    continue
                if (
                    "dodge_outcomes" in episode
                    and (episode["dodge_outcomes"][start : start + length] > 0).any()
                ):
                    self.dodge_windows.append(len(self.windows))
                if "safe_nail" in episode and episode["safe_nail"][start : start + length].any():
                    self.counter_windows.append(len(self.windows))
                self.windows.append((index, start))
            self.episodes.append(episode)
            self.hashes[path.name] = hashlib.sha256(payload).hexdigest()
        if not self.windows:
            raise ValueError("demonstration set has no eligible training decisions")

    def loss(self, model: ActorCritic, rng: np.random.Generator, device: torch.device) -> Tensor:
        clips = []
        choices = rng.integers(len(self.windows), size=3)
        if self.dodge_windows:
            choices[0] = rng.choice(self.dodge_windows)
        if self.counter_windows:
            choices[1] = rng.choice(self.counter_windows)
        for choice in choices:
            index, start = self.windows[int(choice)]
            episode = self.episodes[index]
            lo = max(0, start - self.burn_in)
            hi = min(start + self.length, len(episode["actions"]))
            times = torch.arange(lo, lo + self.length + self.burn_in)
            clip = {k: t[times.clamp(max=hi - 1)] for k, t in episode.items()}
            clip["valid"] = (times >= start) & (times < hi)
            if "imitation_valid" in clip:
                clip["valid"] &= clip.pop("imitation_valid")
            clips.append(clip)
        data = {k: torch.stack([clip[k] for clip in clips]).to(device) for k in clips[0]}
        mask = data.pop("masks").bool()
        valid = data.pop("valid")
        actions = data.pop("actions")
        dist, _, _ = model(compact_obs(data), action_mask=mask)
        if "dodge_outcomes" in data:
            return dodge_imitation_loss(
                dist, actions, mask, valid, data["dodge_outcomes"], data.get("safe_nail")
            )
        move_loss = -dist.movement_x.log_prob(actions[..., 0])[valid].mean()
        # An unavailable attack/jump conveys no evidence about whether to press it.
        button_targets = actions[..., 2 : 2 + spaces.N_BUTTONS].float()
        button_logp = dist.buttons.log_prob(button_targets)
        loss = move_loss
        for name in ("attack", "jump_tap"):
            bit = spaces.BUTTON_BITS[name]
            valid_button = valid & mask[..., spaces.N_MOVEMENT_X + spaces.N_AIM_Y + bit]
            weights = valid_button * (1 + 3 * button_targets[..., bit])
            loss = loss - (weights * button_logp[..., bit]).sum() / weights.sum().clamp(min=1)
        return loss


def dodge_imitation_loss(
    dist: CompositeActionDistribution,
    actions: Tensor,
    mask: Tensor,
    valid: Tensor,
    grades: Tensor,
    safe_nail: Tensor | None = None,
) -> Tensor:
    """Keep ordinary movement and attacks while learning infrequent verified evasions."""
    loss = -dist.movement_x.log_prob(actions[..., 0])[valid].mean()
    loss -= 0.35 * dist.aim_y.log_prob(actions[..., 1])[valid].mean()
    targets = actions[..., 2 : 2 + spaces.N_BUTTONS].float()
    logp = dist.buttons.log_prob(targets)
    offset = spaces.N_MOVEMENT_X + spaces.N_AIM_Y
    for name in ("attack", "jump_hold", *DODGE_BUTTONS):
        bit = spaces.BUTTON_BITS[name]
        legal = valid & mask[..., offset + bit]
        if name in DODGE_BUTTONS:
            grade = grades[..., DODGE_BUTTONS.index(name)]
            positive = (grade > 0) & legal
            negative = (targets[..., bit] == 0) & legal
            # A failed or unobserved attempt is neither a positive nor a negative.
            weights = positive * (1 + (grade == 2).float())
            pos_nll = -(weights * logp[..., bit]).sum() / weights.sum().clamp(min=1)
            neg_nll = -(negative * logp[..., bit]).sum() / negative.sum().clamp(min=1)
            loss = loss + 0.45 * pos_nll + 0.55 * neg_nll
        else:
            weights = legal * (1 + 3 * targets[..., bit])
            nll = -(weights * logp[..., bit]).sum() / weights.sum().clamp(min=1)
            loss = loss + nll * (0.35 if name == "jump_hold" else 1)
    if safe_nail is not None:
        counter = valid & safe_nail
        log_move = dist.movement_x.log_prob(actions[..., 0])
        loss -= (log_move * counter).sum() / counter.sum().clamp(min=1)
        duration_logp = dist.duration.log_prob(actions[..., 2 + spaces.N_BUTTONS])
        long_jump = actions[..., 2 + spaces.N_BUTTONS] == spaces.N_DURATION - 1
        safe_jump = valid & long_jump & (grades[..., 0] > 0)
        regular = valid & ~long_jump
        loss -= 0.4 * (duration_logp * safe_jump).sum() / safe_jump.sum().clamp(min=1)
        loss -= 0.4 * (duration_logp * regular).sum() / regular.sum().clamp(min=1)
    return loss
