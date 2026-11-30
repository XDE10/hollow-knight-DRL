"""Publish online training checkpoints with restartable file replacements."""

import hashlib
import json
import shutil
from functools import partial
from pathlib import Path

from hkrl.utils.secure_files import (
    atomic_write_binary,
    atomic_write_bytes,
    open_binary_no_follow,
    read_bytes_no_follow,
    secure_directory,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open_binary_no_follow(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pending_checkpoint(work_dir: Path) -> Path:
    return work_dir / ".checkpoint-update" / "pending.json"


def recover_checkpoint(work_dir: Path) -> None:
    if not work_dir.exists():
        return
    work_dir = secure_directory(work_dir, create=False)
    pending = pending_checkpoint(work_dir)
    try:
        secure_directory(pending.parent, create=False)
    except FileNotFoundError:
        return
    try:
        pending_payload = read_bytes_no_follow(pending)
    except FileNotFoundError:
        return
    expected = json.loads(pending_payload.decode("utf-8"))
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"Invalid pending checkpoint record: {pending}")
    replacements = []
    for name, digest in expected.items():
        _validate_checkpoint_filename(name, pending)
        staged = pending.parent / name
        target = work_dir / name
        source = staged if staged.is_file() else target
        if not source.is_file() or _sha256(source) != digest:
            raise ValueError(f"Incomplete checkpoint update: missing or invalid {source}")
        if source == staged:
            replacements.append((staged, target))
    for staged, target in replacements:
        staged.replace(target)
    pending.unlink()


def commit_checkpoint(work_dir: Path, files: dict[str, Path], history: list | None = None) -> None:
    work_dir = secure_directory(work_dir, create=False)
    pending = pending_checkpoint(work_dir)
    if pending.exists():
        raise ValueError(f"Unfinished checkpoint update: {pending}. Use --resume to recover it.")
    pending.parent.mkdir(mode=0o700, exist_ok=True)
    secure_directory(pending.parent, create=False)
    staged_files = {}
    for name, source in files.items():
        _validate_checkpoint_filename(name, pending)
        staged = pending.parent / name
        with source.open("rb") as input_file:
            staged_files[name] = atomic_write_binary(
                staged,
                partial(shutil.copyfileobj, input_file),
            )
    if history is not None:
        name = "rl-history.json"
        staged = pending.parent / name
        staged_files[name] = _write_json(staged, history)
    if staged_files:
        _write_json(pending, staged_files)
        recover_checkpoint(work_dir)


def _write_json(path: Path, value: dict | list) -> str:
    return atomic_write_bytes(path, (json.dumps(value, indent=2) + "\n").encode("utf-8"))


def _validate_checkpoint_filename(name: object, pending: Path) -> None:
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith((".pt", ".bin", ".json"))
        or name == pending.name
    ):
        raise ValueError(f"Invalid pending checkpoint filename: {name}")
