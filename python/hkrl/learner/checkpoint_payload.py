"""Checkpoint payload validation shared by registry and workers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, fields
from numbers import Integral
from typing import Any

import torch

from hkrl.utils.live_tuning import LiveTuning


@dataclass(frozen=True)
class CheckpointPayloadLimits:
    """Resource ceilings applied before a checkpoint can be activated."""

    max_tensors: int = 4_096
    max_tensor_elements: int = 64 * 1024 * 1024
    max_total_elements: int = 128 * 1024 * 1024
    max_storage_bytes: int = 256 * 1024 * 1024
    max_container_items: int = 100_000
    max_nesting_depth: int = 32
    max_tensor_dimensions: int = 16

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"checkpoint limit {field.name} must be a positive integer")


DEFAULT_CHECKPOINT_PAYLOAD_LIMITS = CheckpointPayloadLimits()

_ALLOWED_TENSOR_DTYPES = frozenset(
    dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        getattr(torch, "uint16", None),
        getattr(torch, "uint32", None),
        getattr(torch, "uint64", None),
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
        getattr(torch, "complex32", None),
        torch.complex64,
        torch.complex128,
    )
    if dtype is not None
)


def validate_checkpoint_payload(
    payload: object,
    *,
    expected_model_state: Mapping[Any, Any] | None = None,
    limits: CheckpointPayloadLimits = DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
    check_finite: bool = True,
) -> dict[str, object]:
    """Return a loadable checkpoint payload after structural and resource checks."""
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")

    _validate_checkpoint_resources(payload, limits=limits)
    validate_model_state_dict(
        payload.get("model_state_dict"),
        name="model_state_dict",
        expected_state=expected_model_state,
        limits=limits,
        check_finite=check_finite,
    )

    policy_version = payload.get("policy_version")
    if policy_version is not None:
        _validate_non_negative_int("policy_version", policy_version)

    tuning_version = payload.get("tuning_version")
    live_tuning = payload.get("live_tuning")
    if tuning_version is not None:
        _validate_non_negative_int("tuning_version", tuning_version)
    if live_tuning is not None:
        tuning = LiveTuning.model_validate(live_tuning)
        if tuning_version is None:
            raise ValueError("checkpoint live_tuning requires tuning_version")
        if tuning.version != int(tuning_version):
            raise ValueError("checkpoint live_tuning version does not match tuning_version")
    elif tuning_version not in (None, 0):
        raise ValueError("checkpoint tuning_version requires live_tuning")

    return payload


def validate_model_state_dict(
    state: object,
    *,
    name: str = "model_state_dict",
    expected_state: Mapping[Any, Any] | None = None,
    limits: CheckpointPayloadLimits = DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
    check_finite: bool = True,
) -> Mapping[Any, Any]:
    """Return a state dict after checking its schema, tensors, and resource use."""
    if not isinstance(state, Mapping):
        raise ValueError(f"checkpoint missing {name}")
    _validate_checkpoint_resources(state, limits=limits)
    _validate_state_mapping(
        name,
        state,
        expected_state=expected_state,
        limits=limits,
        check_finite=check_finite,
    )
    return state


def _validate_checkpoint_resources(
    root: object,
    *,
    limits: CheckpointPayloadLimits,
) -> None:
    tensor_count = 0
    total_elements = 0
    total_storage_bytes = 0
    total_container_items = 0
    seen_containers: set[int] = set()
    seen_storages: set[int] = set()
    stack: list[tuple[str, object, int]] = [("checkpoint", root, 0)]

    while stack:
        name, value, depth = stack.pop()
        if isinstance(value, torch.Tensor):
            tensor_count += 1
            if tensor_count > limits.max_tensors:
                raise ValueError("checkpoint contains too many tensors")
            elements, storage_identity, storage_bytes = _validate_tensor_metadata(
                name,
                value,
                limits=limits,
            )
            total_elements += elements
            if storage_identity not in seen_storages:
                seen_storages.add(storage_identity)
                total_storage_bytes += storage_bytes
            if total_elements > limits.max_total_elements:
                raise ValueError("checkpoint tensor element budget exceeded")
            if total_storage_bytes > limits.max_storage_bytes:
                raise ValueError("checkpoint tensor storage budget exceeded")
            continue

        children: Iterable[tuple[str, object, int]]
        if isinstance(value, Mapping):
            item_count = len(value)
            children = (
                (f"{name}.{key}", child, depth + 1) for key, child in value.items()
            )
        elif isinstance(value, (Sequence, Set)) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            item_count = len(value)
            children = (
                (f"{name}[{index}]", child, depth + 1)
                for index, child in enumerate(value)
            )
        else:
            continue
        identity = id(value)
        if identity in seen_containers:
            continue
        seen_containers.add(identity)
        if depth >= limits.max_nesting_depth:
            raise ValueError("checkpoint nesting depth exceeded")
        total_container_items += item_count
        if total_container_items > limits.max_container_items:
            raise ValueError("checkpoint container item budget exceeded")
        stack.extend(children)


def _validate_tensor_metadata(
    name: str,
    value: torch.Tensor,
    *,
    limits: CheckpointPayloadLimits,
) -> tuple[int, int, int]:
    if value.layout != torch.strided or value.is_quantized:
        raise ValueError(f"{name} must be a dense, unquantized tensor")
    if value.dtype not in _ALLOWED_TENSOR_DTYPES:
        raise ValueError(f"{name} has unsupported dtype {value.dtype}")
    if value.ndim > limits.max_tensor_dimensions:
        raise ValueError(f"{name} has too many dimensions")
    if any(int(dimension) > limits.max_tensor_elements for dimension in value.shape):
        raise ValueError(f"{name} dimension exceeds the element budget")
    elements = int(value.numel())
    if elements > limits.max_tensor_elements:
        raise ValueError(f"{name} exceeds the per-tensor element budget")
    storage = value.untyped_storage()
    storage_bytes = int(storage.nbytes())
    return elements, int(storage._cdata), storage_bytes


def _validate_state_mapping(
    name: str,
    state: Mapping[Any, Any],
    *,
    expected_state: Mapping[Any, Any] | None,
    limits: CheckpointPayloadLimits,
    check_finite: bool,
) -> None:
    seen_mappings: set[int] = set()
    stack: list[tuple[str, Mapping[Any, Any], Mapping[Any, Any] | None, int]] = [
        (name, state, expected_state, 0)
    ]
    while stack:
        mapping_name, mapping, expected, depth = stack.pop()
        identity = id(mapping)
        if identity in seen_mappings:
            raise ValueError(f"{mapping_name} contains a repeated or cyclic mapping")
        seen_mappings.add(identity)
        if depth >= limits.max_nesting_depth:
            raise ValueError(f"{mapping_name} exceeds the nesting depth limit")
        if expected is not None and len(mapping) != len(expected):
            raise ValueError(f"{mapping_name} keys do not match the expected model")

        for key, value in mapping.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{mapping_name} keys must be non-empty strings")
            field = f"{mapping_name}.{key}"
            expected_value: object | None = None
            if expected is not None:
                if key not in expected:
                    raise ValueError(f"{field} is not present in the expected model")
                expected_value = expected[key]

            if isinstance(value, torch.Tensor):
                if expected is not None:
                    if not isinstance(expected_value, torch.Tensor):
                        raise ValueError(f"{field} does not match the expected model structure")
                    if value.shape != expected_value.shape:
                        raise ValueError(f"{field} shape does not match the expected model")
                    if value.dtype != expected_value.dtype:
                        raise ValueError(f"{field} dtype does not match the expected model")
                _validate_tensor(field, value, check_finite=check_finite)
            elif isinstance(value, Mapping):
                nested_expected: Mapping[Any, Any] | None = None
                if expected is not None:
                    if not isinstance(expected_value, Mapping):
                        raise ValueError(f"{field} does not match the expected model structure")
                    nested_expected = expected_value
                stack.append((field, value, nested_expected, depth + 1))
            else:
                raise ValueError(f"{field} must be a tensor")


def _validate_tensor(name: str, value: torch.Tensor, *, check_finite: bool) -> None:
    if check_finite and (value.is_floating_point() or value.is_complex()):
        if not bool(torch.isfinite(value.detach()).all().cpu().item()):
            raise ValueError(f"{name} contains non-finite values")


def _validate_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"checkpoint {name} must be an integer")
    if int(value) < 0:
        raise ValueError(f"checkpoint {name} must be non-negative")
