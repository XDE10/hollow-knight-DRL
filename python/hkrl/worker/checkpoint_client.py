"""Checkpoint pulling + authentication on the worker (PRD §9.10).

Polls the learner's checkpoint registry, authenticates remote manifests with an
independent key, and hash-verifies weights before loading.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
    url2pathname,
)

import torch

from hkrl.learner.checkpoint_payload import validate_checkpoint_payload
from hkrl.learner.checkpoint_registry import (
    CheckpointMeta,
    validate_checkpoint_binding,
    validate_manifest_key,
    verify_checkpoint_manifest,
)
from hkrl.utils.live_tuning import atomic_write_json


@dataclass(frozen=True)
class _CheckpointFloor:
    version: int
    policy_version: int
    created_step: int
    sha256: str
    manifest_hmac: str


class CheckpointClient:
    """Pulls and verifies policy checkpoints for hot-swapping."""

    def __init__(
        self,
        registry_endpoint: str,
        verify_hash: bool = True,
        auth_token: str | None = None,
        timeout_s: float = 10.0,
        *,
        manifest_key: bytes | None = None,
        expected_run_id: str | None = None,
        expected_model_config_digest: str | None = None,
        rollback_state_path: str | Path | None = None,
    ) -> None:
        if auth_token == "":
            raise ValueError("auth_token must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

        self.registry_endpoint = registry_endpoint
        self.verify_hash = verify_hash
        self.auth_token = auth_token
        self.timeout_s = timeout_s
        self._current_version = -1
        self._manifest_key: bytes | None = None
        self._expected_run_id: str | None = None
        self._expected_model_config_digest: str | None = None
        self._rollback_state_path: Path | None = None
        self._rollback_floor: _CheckpointFloor | None = None
        self._pending_metas: dict[int, CheckpointMeta] = {}
        self._metadata_lock = Lock()
        self._parsed_endpoint = urlparse(registry_endpoint)
        self._kind: Literal["local", "remote"]
        self._root: Path | None
        self._base_url: str | None
        if Path(registry_endpoint).is_absolute() or self._parsed_endpoint.scheme in ("", "file"):
            self._kind = "local"
            self._root = _resolve_local_endpoint(registry_endpoint)
            self._base_url = None
            if any(
                value is not None
                for value in (
                    manifest_key,
                    expected_run_id,
                    expected_model_config_digest,
                    rollback_state_path,
                )
            ):
                raise ValueError("remote checkpoint trust settings require an HTTPS endpoint")
        elif self._parsed_endpoint.scheme == "http":
            raise ValueError("remote checkpoint registries must use HTTPS")
        elif self._parsed_endpoint.scheme == "https":
            self._kind = "remote"
            self._root = None
            self._base_url = registry_endpoint.rstrip("/") + "/"
            if not verify_hash:
                raise ValueError("remote checkpoint hash verification cannot be disabled")
            if manifest_key is None:
                raise ValueError("remote checkpoints require an independent manifest_key")
            if not isinstance(expected_run_id, str) or not expected_run_id.strip():
                raise ValueError("remote checkpoints require a non-empty expected_run_id")
            if expected_model_config_digest is None:
                raise ValueError("remote checkpoints require expected_model_config_digest")
            _validate_sha256(expected_model_config_digest)
            if rollback_state_path is None:
                raise ValueError("remote checkpoints require a rollback_state_path")
            self._manifest_key = validate_manifest_key(manifest_key)
            self._expected_run_id = expected_run_id
            self._expected_model_config_digest = expected_model_config_digest.lower()
            self._rollback_state_path = Path(rollback_state_path).expanduser().resolve()
            self._rollback_floor = _load_rollback_floor(
                self._rollback_state_path,
                expected_run_id=self._expected_run_id,
                expected_model_config_digest=self._expected_model_config_digest,
            )
        else:
            raise ValueError(
                f"unsupported checkpoint registry endpoint scheme {self._parsed_endpoint.scheme!r}"
            )

    @property
    def current_version(self) -> int:
        return self._current_version

    def latest_version(self) -> int:
        """Return the newest available checkpoint version (or -1)."""
        metas = self._load_index()
        if not metas:
            if self._rollback_floor is not None:
                raise ValueError("checkpoint registry is empty below the persisted rollback floor")
            return -1
        latest = metas[max(metas)]
        if self._kind == "remote":
            self._check_rollback(latest)
        return latest.version

    def pull(self, version: int) -> dict[str, object]:
        """Download + hash-verify a checkpoint; return a loadable state dict.

        Remote checkpoints are loaded only after the manifest is authenticated,
        its rollback floors are checked, and its content hash matches.
        """
        metas = self._load_index()
        try:
            meta = metas[version]
        except KeyError as exc:
            raise KeyError(f"unknown checkpoint version {version}") from exc

        if self._kind == "remote":
            self._check_rollback(meta)
        payload = self._read_checkpoint(meta)
        if self.verify_hash:
            actual_hash = _sha256_bytes(payload)
            if actual_hash != meta.sha256:
                raise ValueError(
                    f"checkpoint sha256 mismatch for version {version}: "
                    f"expected {meta.sha256}, got {actual_hash}"
                )

        state = validate_checkpoint_payload(
            torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        )
        if self._kind == "remote":
            validate_checkpoint_binding(state, meta)
            with self._metadata_lock:
                self._pending_metas[version] = meta
        self._current_version = version
        return state

    def record_accepted(self, version: int, state: Mapping[str, object]) -> None:
        """Persist remote monotonic floors after the worker accepts loaded state."""
        if self._kind == "local":
            self._current_version = version
            return

        with self._metadata_lock:
            meta = self._pending_metas.get(version)
            if meta is None:
                raise ValueError(
                    f"checkpoint version {version} was not authenticated before loading"
                )
            payload = dict(state)
            validate_checkpoint_payload(payload)
            validate_checkpoint_binding(payload, meta)
            self._check_rollback(meta)
            assert meta.manifest_hmac is not None
            floor = _CheckpointFloor(
                version=meta.version,
                policy_version=meta.policy_version,
                created_step=meta.created_step,
                sha256=meta.sha256,
                manifest_hmac=meta.manifest_hmac,
            )
            assert self._rollback_state_path is not None
            assert self._expected_run_id is not None
            assert self._expected_model_config_digest is not None
            atomic_write_json(
                self._rollback_state_path,
                {
                    "format": 1,
                    "run_id": self._expected_run_id,
                    "model_config_digest": self._expected_model_config_digest,
                    "checkpoint_version": floor.version,
                    "policy_version": floor.policy_version,
                    "created_step": floor.created_step,
                    "sha256": floor.sha256,
                    "manifest_hmac": floor.manifest_hmac,
                },
            )
            self._rollback_floor = floor
            self._current_version = version
            self._pending_metas = {
                pending_version: pending_meta
                for pending_version, pending_meta in self._pending_metas.items()
                if pending_version > version
            }

    def _load_index(self) -> dict[int, CheckpointMeta]:
        if self._kind == "local":
            assert self._root is not None
            return _load_index(self._root)

        assert self._base_url is not None
        try:
            payload = _http_get_bytes(
                urljoin(self._base_url, "index.jsonl"),
                auth_token=self.auth_token,
                timeout_s=self.timeout_s,
            )
        except HTTPError as exc:
            if exc.code == 404:
                return {}
            raise
        metas = _parse_index(payload.decode("utf-8").splitlines())
        assert self._manifest_key is not None
        assert self._expected_run_id is not None
        assert self._expected_model_config_digest is not None
        for meta in metas.values():
            verify_checkpoint_manifest(meta, self._manifest_key)
            if (
                meta.run_id != self._expected_run_id
                or meta.model_config_digest != self._expected_model_config_digest
            ):
                raise ValueError("checkpoint manifest belongs to another run or model")
        return metas

    def _read_checkpoint(self, meta: CheckpointMeta) -> bytes:
        if self._kind == "local":
            assert self._root is not None
            path = _checkpoint_path(self._root, meta.path)
            with open(path, "rb") as fh:
                return fh.read()

        assert self._base_url is not None
        return _http_get_bytes(
            _checkpoint_url(self._base_url, meta.path),
            auth_token=self.auth_token,
            timeout_s=self.timeout_s,
        )

    def _check_rollback(self, meta: CheckpointMeta) -> None:
        floor = self._rollback_floor
        if floor is None:
            return
        if meta.version < floor.version:
            raise ValueError(
                f"checkpoint version regressed from {floor.version} to {meta.version}"
            )
        if meta.version == floor.version:
            if (
                meta.policy_version != floor.policy_version
                or meta.created_step != floor.created_step
                or meta.sha256 != floor.sha256
                or meta.manifest_hmac != floor.manifest_hmac
            ):
                raise ValueError(f"checkpoint version {meta.version} changed after acceptance")
            return
        if meta.policy_version < floor.policy_version:
            raise ValueError(
                "checkpoint policy_version regressed from "
                f"{floor.policy_version} to {meta.policy_version}"
            )
        if meta.created_step < floor.created_step:
            raise ValueError(
                f"checkpoint created_step regressed from {floor.created_step} "
                f"to {meta.created_step}"
            )


def _resolve_local_endpoint(endpoint: str) -> Path:
    # urlparse treats a Windows drive letter as a URL scheme. Native paths also
    # preserve literal percent escapes; only a file URI should be URL-decoded.
    if Path(endpoint).is_absolute():
        return Path(endpoint).expanduser().resolve()
    parsed = urlparse(endpoint)
    if parsed.scheme in ("", "file"):
        if parsed.scheme == "file" and parsed.netloc not in ("", "localhost"):
            raise ValueError("file checkpoint endpoints must be local")
        raw_path = url2pathname(parsed.path) if parsed.scheme == "file" else endpoint
        return Path(raw_path).expanduser().resolve()
    raise ValueError(f"unsupported checkpoint registry endpoint scheme {parsed.scheme!r}")


def _load_index(root: Path) -> dict[int, CheckpointMeta]:
    index_path = root / "index.jsonl"
    if not index_path.exists():
        return {}

    with open(index_path, encoding="utf-8") as fh:
        return _parse_index(fh)


def _parse_index(lines: Any) -> dict[int, CheckpointMeta]:
    metas: dict[int, CheckpointMeta] = {}
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            meta = _meta_from_payload(payload)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"invalid checkpoint index line {line_no}") from exc
        if meta.version in metas:
            raise ValueError(f"duplicate checkpoint version {meta.version}")
        metas[meta.version] = meta
    return metas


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
        model_config_digest = _validate_digest(
            model_config_digest,
            name="model_config_digest",
        )
        manifest_hmac = _validate_digest(manifest_hmac, name="manifest_hmac")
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


def _checkpoint_url(base_url: str, path: str) -> str:
    _validate_checkpoint_path(path)
    parsed = urlparse(path)
    if parsed.scheme or parsed.netloc or path.startswith("/"):
        raise ValueError("remote checkpoint paths must be relative to the registry root")
    parts = [part for part in path.split("/") if part]
    if any(part == ".." for part in parts):
        raise ValueError("remote checkpoint path escapes registry root")
    quoted_path = "/".join(quote(part) for part in parts)
    url = urljoin(base_url, quoted_path)
    if not url.startswith(base_url):
        raise ValueError("remote checkpoint path escapes registry root")
    return url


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


def _validate_sha256(value: Any) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdefABCDEF" for ch in value)
    ):
        raise ValueError("checkpoint sha256 must be 64 hex characters")


def _validate_run_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("checkpoint run_id must be a non-empty string")
    return value


def _validate_digest(value: Any, *, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"checkpoint {name} must be a SHA-256 digest")
    _validate_sha256(value)
    return value.lower()


def _load_rollback_floor(
    path: Path,
    *,
    expected_run_id: str,
    expected_model_config_digest: str,
) -> _CheckpointFloor | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid checkpoint rollback state") from exc
    expected_fields = {
        "format",
        "run_id",
        "model_config_digest",
        "checkpoint_version",
        "policy_version",
        "created_step",
        "sha256",
        "manifest_hmac",
    }
    if not isinstance(payload, dict) or set(payload) != expected_fields:
        raise ValueError("invalid checkpoint rollback state")
    if isinstance(payload["format"], bool) or payload["format"] != 1:
        raise ValueError("unsupported checkpoint rollback state format")
    if (
        payload["run_id"] != expected_run_id
        or _validate_digest(
            payload["model_config_digest"],
            name="model_config_digest",
        )
        != expected_model_config_digest
    ):
        raise ValueError("checkpoint rollback state belongs to another run or model")
    version, policy_version, created_step = _validate_checkpoint_numbers(
        payload["checkpoint_version"],
        payload["policy_version"],
        payload["created_step"],
    )
    return _CheckpointFloor(
        version=version,
        policy_version=policy_version,
        created_step=created_step,
        sha256=_validate_digest(payload["sha256"], name="sha256"),
        manifest_hmac=_validate_digest(payload["manifest_hmac"], name="manifest_hmac"),
    )


class _SameOriginHttpsRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        if urlparse(newurl).scheme != "https" or _origin(newurl) != _origin(req.full_url):
            raise ValueError("checkpoint redirects must remain on the same HTTPS origin")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get_bytes(url: str, *, auth_token: str | None, timeout_s: float) -> bytes:
    headers = {}
    if auth_token is not None:
        headers["Authorization"] = f"Bearer {auth_token}"
    request = Request(url, headers=headers)
    handlers: list[Any] = [_SameOriginHttpsRedirectHandler()]
    if _bypass_proxy(url):
        handlers.insert(0, ProxyHandler({}))
    opener = build_opener(*handlers)
    with opener.open(request, timeout=timeout_s) as response:
        if urlparse(response.geturl()).scheme != "https":
            raise ValueError("checkpoint response used a plaintext redirect")
        return response.read()


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parsed = urlparse(url)
    port = parsed.port
    if port is None and parsed.scheme.lower() == "https":
        port = 443
    return parsed.scheme.lower(), parsed.hostname, port


def _bypass_proxy(url: str) -> bool:
    host = urlparse(url).hostname
    if host is None:
        return False
    if host.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
