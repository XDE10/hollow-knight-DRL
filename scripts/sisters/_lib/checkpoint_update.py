"""Publish online training checkpoints with restartable file replacements."""

import hashlib
import json
import os
import shutil
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pending_checkpoint(work_dir: Path) -> Path:
    return work_dir / ".checkpoint-update" / "pending.json"


def recover_checkpoint(work_dir: Path) -> None:
    pending = pending_checkpoint(work_dir)
    if not pending.is_file():
        return
    expected = json.loads(pending.read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"Invalid pending checkpoint record: {pending}")
    replacements = []
    for name, digest in expected.items():
        if Path(name).name != name or not name.endswith((".pt", ".bin", ".json")) or name == pending.name:
            raise ValueError(f"Invalid pending checkpoint filename: {name}")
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
    pending = pending_checkpoint(work_dir)
    if pending.exists():
        raise ValueError(f"Unfinished checkpoint update: {pending}. Use --resume to recover it.")
    pending.parent.mkdir(exist_ok=True)
    staged_files = {}
    for name, source in files.items():
        staged = pending.parent / name
        with source.open("rb") as input_file, staged.open("wb") as output_file:
            shutil.copyfileobj(input_file, output_file)
            output_file.flush()
            os.fsync(output_file.fileno())
        staged_files[name] = _sha256(staged)
    if history is not None:
        name = "rl-history.json"
        staged = pending.parent / name
        _write_json(staged, history)
        staged_files[name] = _sha256(staged)
    if staged_files:
        marker = pending.with_suffix(".tmp")
        _write_json(marker, staged_files)
        marker.replace(pending)
        recover_checkpoint(work_dir)


def _write_json(path: Path, value: dict | list) -> None:
    with path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
