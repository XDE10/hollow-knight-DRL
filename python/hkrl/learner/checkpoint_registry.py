"""Versioned, authenticated checkpoint registry (PRD §4.2, §9.10).

Stores policy checkpoints by version with a content hash and, when configured,
an independently keyed manifest MAC for remote workers. Also the policy registry
the coordinator/evaluator reference.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from hkrl.learner.checkpoint_payload import validate_checkpoint_payload

CHECKPOINT_MANIFEST_FIELD = "checkpoint_manifest"


@dataclass
class CheckpointMeta:
    version: int
    path: str
    sha256: str
    policy_version: int
    created_step: int
    run_id: str | None = None
    model_config_digest: str | None = None
    manifest_hmac: str | None = None


class CheckpointRegistry:
    """Append-only store of checkpoints keyed by version."""

    def __init__(
        self,
        root: str,
        *,
        manifest_key: bytes | None = None,
        run_id: str | None = None,
        model_config_digest: str | None = None,
    ) -> None:
        signing_values = (manifest_key, run_id, model_config_digest)
        if any(value is not None for value in signing_values) and not all(
            value is not None for value in signing_values
        ):
            raise ValueError(
                "manifest_key, run_id, and model_config_digest must be configured together"
            )
        self._manifest_key = (
            None if manifest_key is None else validate_manifest_key(manifest_key)
        )
        self._run_id = None if run_id is None else _validate_run_id(run_id)
        self._model_config_digest = (
            None
            if model_config_digest is None
            else _validate_model_config_digest(model_config_digest)
        )
        self.root = str(Path(root).expanduser().resolve())
        self._root_path = Path(self.root)
        self._index_path = self._root_path / "index.jsonl"
        self._root_path.mkdir(parents=True, exist_ok=True)
        self._metas: dict[int, CheckpointMeta] = {}
        self._has_signed_metas = False
        self._load_index()

    def publish(self, state: dict[str, object], policy_version: int, step: int) -> CheckpointMeta:
        """Persist a checkpoint, compute its hash, return its metadata.

        Checkpoint versions are registry-local and monotonic; ``policy_version``
        records the learner policy version carried by rollout batches.
        """
        version = self._next_version()
        version, policy_version, step = _validate_checkpoint_numbers(
            version,
            policy_version,
            step,
        )
        payload = state
        if self._manifest_key is not None:
            if CHECKPOINT_MANIFEST_FIELD in state:
                raise ValueError(f"{CHECKPOINT_MANIFEST_FIELD} is reserved by the registry")
            state_policy_version = state.get("policy_version")
            if state_policy_version is not None and state_policy_version != policy_version:
                raise ValueError("checkpoint policy_version does not match published metadata")
            assert self._run_id is not None
            assert self._model_config_digest is not None
            payload = dict(state)
            payload["policy_version"] = policy_version
            payload[CHECKPOINT_MANIFEST_FIELD] = {
                "version": version,
                "policy_version": policy_version,
                "created_step": step,
                "run_id": self._run_id,
                "model_config_digest": self._model_config_digest,
            }
        elif self._has_signed_metas:
            raise ValueError("cannot append an unsigned checkpoint to an authenticated registry")

        validate_checkpoint_payload(payload)
        filename = f"checkpoint_v{version:06d}.pt"
        path = self._root_path / filename
        torch.save(payload, path)
        meta = CheckpointMeta(
            version=version,
            path=filename,
            sha256=_sha256_file(path),
            policy_version=policy_version,
            created_step=step,
            run_id=self._run_id,
            model_config_digest=self._model_config_digest,
        )
        if self._manifest_key is not None:
            meta.manifest_hmac = checkpoint_manifest_hmac(meta, self._manifest_key)
        self._append_meta(meta)
        self._metas[version] = meta
        self._has_signed_metas = self._has_signed_metas or meta.manifest_hmac is not None
        return meta

    def latest(self) -> CheckpointMeta | None:
        if not self._metas:
            return None
        return self._metas[max(self._metas)]

    def get(self, version: int) -> CheckpointMeta:
        try:
            return self._metas[version]
        except KeyError as exc:
            raise KeyError(f"unknown checkpoint version {version}") from exc

    def resolve_path(self, meta_or_path: CheckpointMeta | str) -> Path:
        """Resolve a checkpoint metadata path against this registry root."""
        path = meta_or_path.path if isinstance(meta_or_path, CheckpointMeta) else meta_or_path
        return _checkpoint_path(self._root_path, path)

    def _load_index(self) -> None:
        if not self._index_path.exists():
            return

        with open(self._index_path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    meta = _meta_from_payload(payload)
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"invalid checkpoint index line {line_no}") from exc
                _checkpoint_path(self._root_path, meta.path)
                if meta.version in self._metas:
                    raise ValueError(f"duplicate checkpoint version {meta.version}")
                if meta.manifest_hmac is not None:
                    self._has_signed_metas = True
                if self._manifest_key is not None:
                    if meta.manifest_hmac is None:
                        raise ValueError("authenticated registry contains an unsigned checkpoint")
                    assert self._run_id is not None
                    assert self._model_config_digest is not None
                    if (
                        meta.run_id != self._run_id
                        or meta.model_config_digest != self._model_config_digest
                    ):
                        raise ValueError("checkpoint manifest belongs to another run or model")
                    verify_checkpoint_manifest(meta, self._manifest_key)
                self._metas[meta.version] = meta

    def _append_meta(self, meta: CheckpointMeta) -> None:
        with open(self._index_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_meta_payload(meta), sort_keys=True))
            fh.write("\n")

    def _next_version(self) -> int:
        return 1 if not self._metas else max(self._metas) + 1


def _meta_from_payload(payload: dict[str, Any]) -> CheckpointMeta:
    path = payload["path"]
    _validate_checkpoint_path(path)
    version, policy_version, created_step = _validate_checkpoint_numbers(
        payload["version"],
        payload["policy_version"],
        payload["created_step"],
    )
    sha256 = str(payload["sha256"])
    _validate_sha256(sha256)
    run_id = payload.get("run_id")
    model_config_digest = payload.get("model_config_digest")
    manifest_hmac = payload.get("manifest_hmac")
    signed_values = (run_id, model_config_digest, manifest_hmac)
    if any(value is not None for value in signed_values) and not all(
        value is not None for value in signed_values
    ):
        raise ValueError("checkpoint manifest authentication fields must appear together")
    if run_id is not None:
        run_id = _validate_run_id(run_id)
        model_config_digest = _validate_model_config_digest(model_config_digest)
        manifest_hmac = _validate_manifest_hmac(manifest_hmac)
    return CheckpointMeta(
        version=version,
        path=path,
        sha256=sha256,
        policy_version=policy_version,
        created_step=created_step,
        run_id=run_id,
        model_config_digest=model_config_digest,
        manifest_hmac=manifest_hmac,
    )


def checkpoint_manifest_hmac(meta: CheckpointMeta, key: bytes) -> str:
    """Return the HMAC-SHA256 for the canonical remote checkpoint manifest."""
    validated_key = validate_manifest_key(key)
    return hmac.new(validated_key, _canonical_manifest(meta), hashlib.sha256).hexdigest()


def verify_checkpoint_manifest(meta: CheckpointMeta, key: bytes) -> None:
    """Reject metadata not authenticated by the independently provisioned key."""
    if meta.manifest_hmac is None:
        raise ValueError("remote checkpoint manifest is unsigned")
    expected = checkpoint_manifest_hmac(meta, key)
    if not hmac.compare_digest(meta.manifest_hmac, expected):
        raise ValueError(f"checkpoint manifest authentication failed for version {meta.version}")


def validate_checkpoint_binding(payload: dict[str, object], meta: CheckpointMeta) -> None:
    """Require the loaded payload to carry the identity and counters in its manifest."""
    binding = payload.get(CHECKPOINT_MANIFEST_FIELD)
    if not isinstance(binding, dict) or set(binding) != {
        "version",
        "policy_version",
        "created_step",
        "run_id",
        "model_config_digest",
    }:
        raise ValueError("checkpoint payload is missing its authenticated manifest binding")
    version, policy_version, created_step = _validate_checkpoint_numbers(
        binding["version"],
        binding["policy_version"],
        binding["created_step"],
    )
    actual = {
        "version": version,
        "policy_version": policy_version,
        "created_step": created_step,
        "run_id": _validate_run_id(binding["run_id"]),
        "model_config_digest": _validate_model_config_digest(
            binding["model_config_digest"]
        ),
    }
    expected = _checkpoint_binding(meta)
    if actual != expected or payload.get("policy_version") != meta.policy_version:
        raise ValueError("checkpoint payload does not match its authenticated manifest")


def validate_manifest_key(key: bytes) -> bytes:
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("manifest_key must contain at least 32 bytes")
    return key


def _checkpoint_binding(meta: CheckpointMeta) -> dict[str, object]:
    if meta.run_id is None or meta.model_config_digest is None:
        raise ValueError("checkpoint metadata is missing run or model identity")
    return {
        "version": meta.version,
        "policy_version": meta.policy_version,
        "created_step": meta.created_step,
        "run_id": meta.run_id,
        "model_config_digest": meta.model_config_digest,
    }


def _canonical_manifest(meta: CheckpointMeta) -> bytes:
    payload = {
        **_checkpoint_binding(meta),
        "path": meta.path,
        "sha256": meta.sha256,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _meta_payload(meta: CheckpointMeta) -> dict[str, object]:
    payload: dict[str, object] = {
        "version": meta.version,
        "path": meta.path,
        "sha256": meta.sha256,
        "policy_version": meta.policy_version,
        "created_step": meta.created_step,
    }
    if meta.manifest_hmac is not None:
        payload.update(
            {
                "run_id": meta.run_id,
                "model_config_digest": meta.model_config_digest,
                "manifest_hmac": meta.manifest_hmac,
            }
        )
    return payload


def _checkpoint_path(root: Path, path: str) -> Path:
    _validate_checkpoint_path(path)
    checkpoint_path = Path(path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    resolved_root = root.resolve()
    resolved_checkpoint = checkpoint_path.expanduser().resolve()
    try:
        resolved_checkpoint.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError("checkpoint path escapes registry root") from exc
    return resolved_checkpoint


def _validate_checkpoint_path(path: Any) -> None:
    if not isinstance(path, str) or not path.strip() or Path(path) == Path("."):
        raise ValueError("checkpoint path must name a file")


def _validate_checkpoint_numbers(
    version: Any,
    policy_version: Any,
    created_step: Any,
) -> tuple[int, int, int]:
    version = _positive_int(version, name="version")
    policy_version = _non_negative_int(policy_version, name="policy_version")
    created_step = _non_negative_int(created_step, name="created_step")
    return version, policy_version, created_step


def _positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"checkpoint {name} must be an integer")
    if value <= 0:
        raise ValueError(f"checkpoint {name} must be positive")
    return value


def _non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"checkpoint {name} must be an integer")
    if value < 0:
        raise ValueError(f"checkpoint {name} must be non-negative")
    return value


def _validate_sha256(value: str) -> None:
    if len(value) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in value):
        raise ValueError("checkpoint sha256 must be 64 hex characters")


def _validate_run_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("checkpoint run_id must be a non-empty string")
    return value


def _validate_model_config_digest(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("checkpoint model_config_digest must be a SHA-256 digest")
    _validate_sha256(value)
    return value.lower()


def _validate_manifest_hmac(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("checkpoint manifest_hmac must be a SHA-256 digest")
    _validate_sha256(value)
    return value.lower()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
