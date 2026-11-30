"""Checkpoint pulling, authentication, and bounded verification on the worker (PRD §9.10).

Polls the learner's checkpoint registry, authenticates remote manifests with an
independent key, enforces download limits, and hash-verifies weights before loading.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import pickletools
import struct
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, url2pathname

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hkrl.learner.checkpoint_payload import (
    DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
    CheckpointPayloadLimits,
    validate_checkpoint_payload,
)
from hkrl.learner.checkpoint_registry import (
    CheckpointMeta,
    validate_checkpoint_binding,
    validate_manifest_key,
    verify_checkpoint_manifest,
)
from hkrl.utils.live_tuning import atomic_write_json

DEFAULT_MAX_INDEX_BYTES = 1024 * 1024
DEFAULT_MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024

_READ_CHUNK_BYTES = 64 * 1024
_MAX_ARCHIVE_DIRECTORY_BYTES = 1024 * 1024
_MAX_PICKLE_BYTES = 8 * 1024 * 1024
_MAX_PICKLE_OPCODES = 500_000
_ZIP_EOCD_SIGNATURE = b"PK\x05\x06"
_ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
_ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"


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
        max_index_bytes: int = DEFAULT_MAX_INDEX_BYTES,
        max_checkpoint_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
        payload_limits: CheckpointPayloadLimits = DEFAULT_CHECKPOINT_PAYLOAD_LIMITS,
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
        _validate_byte_limit("max_index_bytes", max_index_bytes)
        _validate_byte_limit("max_checkpoint_bytes", max_checkpoint_bytes)
        if not isinstance(payload_limits, CheckpointPayloadLimits):
            raise TypeError("payload_limits must be CheckpointPayloadLimits")

        self.registry_endpoint = registry_endpoint
        self.verify_hash = verify_hash
        self.auth_token = auth_token
        self.timeout_s = timeout_s
        self.max_index_bytes = max_index_bytes
        self.max_checkpoint_bytes = max_checkpoint_bytes
        self.payload_limits = payload_limits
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

    def pull(
        self,
        version: int,
        *,
        expected_model_state: Mapping[Any, Any] | None = None,
    ) -> dict[str, object]:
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

        state = _load_checkpoint_payload(
            payload,
            expected_model_state=expected_model_state,
            max_checkpoint_bytes=self.max_checkpoint_bytes,
            limits=self.payload_limits,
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
            return _load_index(self._root, max_bytes=self.max_index_bytes)

        assert self._base_url is not None
        try:
            payload = _http_get_bytes(
                urljoin(self._base_url, "index.jsonl"),
                auth_token=self.auth_token,
                timeout_s=self.timeout_s,
                max_bytes=self.max_index_bytes,
                resource="checkpoint index",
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
            return _read_file_bytes(
                path,
                max_bytes=self.max_checkpoint_bytes,
                resource="checkpoint",
            )

        assert self._base_url is not None
        return _http_get_bytes(
            _checkpoint_url(self._base_url, meta.path),
            auth_token=self.auth_token,
            timeout_s=self.timeout_s,
            max_bytes=self.max_checkpoint_bytes,
            resource="checkpoint",
        )

    def _check_rollback(self, meta: CheckpointMeta) -> None:
        floor = self._rollback_floor
        if floor is None:
            return
        if meta.version < floor.version:
            raise ValueError(f"checkpoint version regressed from {floor.version} to {meta.version}")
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


class _NoCheckpointRedirectHandler(HTTPRedirectHandler):
    """Reject redirects before urllib can copy credentials to another request."""

    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise HTTPError(
            req.full_url,
            code,
            "checkpoint registry redirects are not allowed",
            headers,
            fp,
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


def _load_index(root: Path, *, max_bytes: int) -> dict[int, CheckpointMeta]:
    index_path = root / "index.jsonl"
    if not index_path.exists():
        return {}

    payload = _read_file_bytes(index_path, max_bytes=max_bytes, resource="checkpoint index")
    return _parse_index(payload.decode("utf-8").splitlines())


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
    if payload["run_id"] != expected_run_id or (
        _validate_digest(payload["model_config_digest"], name="model_config_digest")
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


def _http_get_bytes(
    url: str,
    *,
    auth_token: str | None,
    timeout_s: float,
    max_bytes: int,
    resource: str,
) -> bytes:
    headers = {}
    if auth_token is not None:
        headers["Authorization"] = f"Bearer {auth_token}"
    request = Request(url, headers=headers)
    handlers: list[Any] = [_NoCheckpointRedirectHandler()]
    if _bypass_proxy(url):
        handlers.insert(0, ProxyHandler({}))
    opener = build_opener(*handlers)
    with opener.open(request, timeout=timeout_s) as response:
        if _http_origin(response.geturl()) != _http_origin(url):
            raise ValueError("checkpoint response escaped request origin")
        return _read_http_response(response, max_bytes=max_bytes, resource=resource)


def _read_http_response(response: Any, *, max_bytes: int, resource: str) -> bytes:
    content_length = response.headers.get("Content-Length")
    if content_length is not None:
        try:
            declared_bytes = int(content_length, 10)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {resource} Content-Length") from exc
        if declared_bytes < 0:
            raise ValueError(f"invalid {resource} Content-Length")
        if declared_bytes > max_bytes:
            raise ValueError(f"{resource} exceeds the {max_bytes}-byte limit")
    return _read_limited(response, max_bytes=max_bytes, resource=resource)


def _read_file_bytes(path: Path, *, max_bytes: int, resource: str) -> bytes:
    if path.stat().st_size > max_bytes:
        raise ValueError(f"{resource} exceeds the {max_bytes}-byte limit")
    with open(path, "rb") as stream:
        return _read_limited(stream, max_bytes=max_bytes, resource=resource)


def _read_limited(stream: Any, *, max_bytes: int, resource: str) -> bytes:
    output = BytesIO()
    remaining = max_bytes
    while True:
        chunk = stream.read(min(_READ_CHUNK_BYTES, remaining + 1))
        if not chunk:
            return output.getvalue()
        if not isinstance(chunk, bytes):
            raise ValueError(f"{resource} stream returned non-byte data")
        if len(chunk) > remaining:
            raise ValueError(f"{resource} exceeds the {max_bytes}-byte limit")
        output.write(chunk)
        remaining -= len(chunk)


def _load_checkpoint_payload(
    payload: bytes,
    *,
    expected_model_state: Mapping[Any, Any] | None,
    max_checkpoint_bytes: int,
    limits: CheckpointPayloadLimits,
) -> dict[str, object]:
    _validate_checkpoint_archive(
        payload,
        max_checkpoint_bytes=max_checkpoint_bytes,
        max_members=limits.max_tensors + 64,
    )
    with FakeTensorMode():
        metadata_payload = torch.load(BytesIO(payload), map_location="meta", weights_only=True)
    validate_checkpoint_payload(
        metadata_payload,
        expected_model_state=expected_model_state,
        limits=limits,
        check_finite=False,
    )
    return validate_checkpoint_payload(
        torch.load(BytesIO(payload), map_location="cpu", weights_only=True),
        expected_model_state=expected_model_state,
        limits=limits,
    )


def _validate_checkpoint_archive(
    payload: bytes,
    *,
    max_checkpoint_bytes: int,
    max_members: int,
) -> None:
    expected_members = _validate_zip_directory(payload, max_members=max_members)
    try:
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            members = archive.infolist()
            if len(members) != expected_members:
                raise ValueError("checkpoint archive directory entry count is inconsistent")
            names: set[str] = set()
            pickle_member: zipfile.ZipInfo | None = None
            total_size = 0
            for member in members:
                if member.filename in names:
                    raise ValueError("checkpoint archive contains duplicate member names")
                names.add(member.filename)
                if member.flag_bits & 0x1:
                    raise ValueError("checkpoint archive must not contain encrypted members")
                if member.compress_type != zipfile.ZIP_STORED:
                    raise ValueError("checkpoint archive must not contain compressed members")
                if member.compress_size != member.file_size:
                    raise ValueError("checkpoint archive member sizes are inconsistent")
                total_size += member.file_size
                if total_size > max_checkpoint_bytes:
                    raise ValueError("checkpoint archive contents exceed the byte limit")
                if member.filename == "data.pkl" or member.filename.endswith("/data.pkl"):
                    if pickle_member is not None:
                        raise ValueError("checkpoint archive contains multiple pickle records")
                    pickle_member = member
            if pickle_member is None:
                raise ValueError("checkpoint archive is missing its pickle record")
            if pickle_member.file_size > _MAX_PICKLE_BYTES:
                raise ValueError("checkpoint pickle metadata exceeds the byte limit")
            with archive.open(pickle_member) as stream:
                pickle_payload = _read_limited(
                    stream,
                    max_bytes=_MAX_PICKLE_BYTES,
                    resource="checkpoint pickle metadata",
                )
    except zipfile.BadZipFile as exc:
        raise ValueError("checkpoint must use the bounded ZIP serialization format") from exc
    _validate_pickle_opcodes(pickle_payload)


def _validate_zip_directory(payload: bytes, *, max_members: int) -> int:
    minimum_offset = max(0, len(payload) - 22 - 65_535)
    search_end = len(payload)
    eocd_offset = -1
    while search_end > minimum_offset:
        candidate = payload.rfind(_ZIP_EOCD_SIGNATURE, minimum_offset, search_end)
        if candidate < 0:
            break
        if candidate + 22 <= len(payload):
            comment_length = struct.unpack_from("<H", payload, candidate + 20)[0]
            if candidate + 22 + comment_length == len(payload):
                eocd_offset = candidate
                break
        search_end = candidate
    if eocd_offset < 0:
        raise ValueError("checkpoint must use the bounded ZIP serialization format")

    (
        _,
        disk_number,
        directory_disk,
        disk_members,
        total_members,
        directory_size,
        directory_offset,
        _,
    ) = struct.unpack_from("<4s4H2IH", payload, eocd_offset)
    if disk_number != 0 or directory_disk != 0 or disk_members != total_members:
        raise ValueError("checkpoint archive must not span multiple disks")
    directory_boundary = eocd_offset
    if total_members == 0xFFFF or directory_size == 0xFFFFFFFF or directory_offset == 0xFFFFFFFF:
        (
            disk_members,
            total_members,
            directory_size,
            directory_offset,
            directory_boundary,
        ) = _read_zip64_directory(payload, eocd_offset=eocd_offset)
        if disk_members != total_members:
            raise ValueError("checkpoint archive must not span multiple disks")
    if total_members == 0 or total_members > max_members:
        raise ValueError("checkpoint archive contains too many members")
    if directory_size > _MAX_ARCHIVE_DIRECTORY_BYTES:
        raise ValueError("checkpoint archive directory exceeds the byte limit")
    if directory_offset + directory_size > directory_boundary:
        raise ValueError("checkpoint archive directory is invalid")
    return total_members


def _read_zip64_directory(payload: bytes, *, eocd_offset: int) -> tuple[int, int, int, int, int]:
    locator_offset = eocd_offset - 20
    if locator_offset < 0:
        raise ValueError("checkpoint ZIP64 directory is missing")
    locator_signature, directory_disk, zip64_offset, disk_count = struct.unpack_from(
        "<4sIQI", payload, locator_offset
    )
    if (
        locator_signature != _ZIP64_LOCATOR_SIGNATURE
        or directory_disk != 0
        or disk_count != 1
        or zip64_offset + 56 > locator_offset
    ):
        raise ValueError("checkpoint ZIP64 directory is invalid")
    (
        signature,
        record_size,
        _,
        _,
        disk_number,
        central_directory_disk,
        disk_members,
        total_members,
        directory_size,
        directory_offset,
    ) = struct.unpack_from("<4sQ2H2I4Q", payload, zip64_offset)
    if (
        signature != _ZIP64_EOCD_SIGNATURE
        or record_size < 44
        or record_size > 1024
        or zip64_offset + 12 + record_size != locator_offset
        or disk_number != 0
        or central_directory_disk != 0
    ):
        raise ValueError("checkpoint ZIP64 directory is invalid")
    return disk_members, total_members, directory_size, directory_offset, zip64_offset


def _validate_pickle_opcodes(payload: bytes) -> None:
    try:
        for count, _ in enumerate(pickletools.genops(payload), start=1):
            if count > _MAX_PICKLE_OPCODES:
                raise ValueError("checkpoint pickle metadata contains too many operations")
    except (ValueError, struct.error) as exc:
        raise ValueError("checkpoint pickle metadata is invalid") from exc


def _validate_byte_limit(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _http_origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or parsed.hostname is None:
        raise ValueError("checkpoint response URL must use HTTP(S) with a host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("checkpoint response URL has an invalid port") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, parsed.hostname.lower(), port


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
