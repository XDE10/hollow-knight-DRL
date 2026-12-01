"""Descriptor-bound file operations for integrity-sensitive training state."""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

_DIRECTORY_WRITE_BITS = stat.S_IWGRP | stat.S_IWOTH


def secure_directory(path: str | Path, *, create: bool = True) -> Path:
    """Return a canonical directory that lower-trust local users cannot replace."""
    requested = Path(path).expanduser()
    if create:
        requested.mkdir(mode=0o700, parents=True, exist_ok=True)

    requested_stat = requested.lstat()
    if stat.S_ISLNK(requested_stat.st_mode) or not stat.S_ISDIR(requested_stat.st_mode):
        raise NotADirectoryError(f"secure storage path is not a directory: {requested}")

    directory = requested.resolve(strict=True)
    _validate_directory_chain(directory)
    return directory


def atomic_write_binary(path: str | Path, writer: Callable[[BinaryIO], object]) -> str:
    """Write through a random exclusive file and return its descriptor-bound SHA-256."""
    target = _secure_target(path)
    temporary, fd = _create_temporary_file(target)
    try:
        with os.fdopen(fd, "w+b") as stream:
            fd = -1
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            digest = _sha256_stream(stream)
            opened_stat = os.fstat(stream.fileno())

        _validate_opened_path(temporary, opened_stat, require_owner=True)
        os.replace(temporary, target)
        return digest
    finally:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: str | Path, payload: bytes) -> str:
    """Atomically write bytes and return the SHA-256 of the exact published content."""
    return atomic_write_binary(path, lambda stream: stream.write(payload))


def append_bytes_no_follow(path: str | Path, payload: bytes) -> None:
    """Append to an owned regular file without following a link at its pathname."""
    target = _secure_target(path)
    flags = os.O_WRONLY | os.O_APPEND | _optional_open_flags()
    while True:
        try:
            fd = os.open(target, flags)
            break
        except FileNotFoundError:
            try:
                fd = os.open(target, flags | os.O_CREAT | os.O_EXCL, 0o600)
                break
            except FileExistsError:
                continue

    try:
        opened_stat = os.fstat(fd)
        _validate_opened_path(target, opened_stat, require_owner=True)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written == 0:
                raise OSError("zero-byte write while appending secure file")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def open_binary_no_follow(path: str | Path) -> Iterator[BinaryIO]:
    """Open one regular, single-link file identity for descriptor-bound reads."""
    source = Path(path)
    fd = os.open(source, os.O_RDONLY | _optional_open_flags())
    try:
        opened_stat = os.fstat(fd)
        _validate_opened_path(source, opened_stat, require_owner=True)
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            yield stream
    finally:
        if fd >= 0:
            os.close(fd)


def read_bytes_no_follow(path: str | Path) -> bytes:
    """Read bytes from the same regular file identity validated by the opener."""
    with open_binary_no_follow(path) as stream:
        return stream.read()


def _secure_target(path: str | Path) -> Path:
    requested = Path(path).expanduser()
    if requested.name in {"", ".", ".."}:
        raise ValueError("secure file path must name a file")
    directory = secure_directory(requested.parent)
    return directory / requested.name


def _create_temporary_file(target: Path) -> tuple[Path, int]:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | _optional_open_flags()
    for _ in range(128):
        temporary = target.with_name(f".{target.name}.{secrets.token_hex(16)}.tmp")
        try:
            return temporary, os.open(temporary, flags, 0o600)
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create a unique temporary file beside {target}")


def _optional_open_flags() -> int:
    return (
        int(getattr(os, "O_BINARY", 0))
        | int(getattr(os, "O_CLOEXEC", 0))
        | int(getattr(os, "O_NOFOLLOW", 0))
        | int(getattr(os, "O_NONBLOCK", 0))
    )


def _validate_directory_chain(directory: Path) -> None:
    if sys.platform == "win32":
        return
    owner = os.geteuid()
    directory_stat = directory.stat()
    if directory_stat.st_uid != owner:
        raise PermissionError(f"secure storage directory is not owned by this user: {directory}")
    if directory_stat.st_mode & _DIRECTORY_WRITE_BITS:
        raise PermissionError(f"secure storage directory is writable by another user: {directory}")

    child = directory
    while child.parent != child:
        parent = child.parent
        parent_stat = parent.stat()
        if parent_stat.st_mode & _DIRECTORY_WRITE_BITS:
            child_stat = child.stat()
            sticky_owner_boundary = bool(parent_stat.st_mode & stat.S_ISVTX) and (
                child_stat.st_uid == owner
            )
            if not sticky_owner_boundary:
                raise PermissionError(
                    f"secure storage path can be replaced through writable directory: {parent}"
                )
        child = parent


def _validate_opened_path(path: Path, opened_stat: os.stat_result, *, require_owner: bool) -> None:
    path_stat = path.lstat()
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISREG(opened_stat.st_mode):
        raise OSError(f"secure file path is not a regular file: {path}")
    if (path_stat.st_dev, path_stat.st_ino) != (opened_stat.st_dev, opened_stat.st_ino):
        raise OSError(f"secure file path changed while it was opened: {path}")
    if opened_stat.st_nlink != 1:
        raise OSError(f"secure file must not have multiple hard links: {path}")
    if sys.platform != "win32":
        if opened_stat.st_mode & _DIRECTORY_WRITE_BITS:
            raise PermissionError(f"secure file is writable by another user: {path}")
        if require_owner and opened_stat.st_uid != os.geteuid():
            raise PermissionError(f"secure file is not owned by this user: {path}")


def _sha256_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()
