"""Helpers for private DrugMiner runtime files and directories."""

import os
import tempfile
from pathlib import Path
from typing import Union


PathLike = Union[str, Path]
PRIVATE_DIRECTORY_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


def ensure_private_directory(path: PathLike) -> Path:
    target = Path(path)
    if target.is_symlink():
        raise RuntimeError("Refusing private runtime directory symlink: %s" % target)
    target.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIRECTORY_MODE)
    target.chmod(PRIVATE_DIRECTORY_MODE)
    return target


def ensure_private_file(path: PathLike) -> Path:
    target = Path(path)
    if target.is_symlink():
        raise RuntimeError("Refusing private runtime file symlink: %s" % target)
    if target.exists():
        target.chmod(PRIVATE_FILE_MODE)
    return target


def prepare_private_file(path: PathLike) -> Path:
    target = Path(path)
    ensure_private_directory(target.parent)
    if target.is_symlink():
        raise RuntimeError("Refusing private runtime file symlink: %s" % target)
    if not target.exists():
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(str(target), flags, PRIVATE_FILE_MODE)
        os.close(descriptor)
    return ensure_private_file(target)


def write_private_bytes(path: PathLike, content: bytes) -> int:
    target = Path(path)
    ensure_private_directory(target.parent)
    if target.is_symlink():
        raise RuntimeError("Refusing private runtime file symlink: %s" % target)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(str(target), flags, PRIVATE_FILE_MODE)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            written = handle.write(content)
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    ensure_private_file(target)
    return written


def write_private_text(path: PathLike, content: str, encoding: str = "utf-8") -> int:
    return write_private_bytes(path, content.encode(encoding))


def write_private_bytes_atomic(
    path: PathLike,
    content: bytes,
    mode: int = PRIVATE_FILE_MODE,
) -> int:
    """Atomically replace a private file without following destination symlinks."""
    target = Path(path)
    ensure_private_directory(target.parent)
    if target.is_symlink():
        raise RuntimeError("Refusing private runtime file symlink: %s" % target)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".%s." % target.name,
        dir=str(target.parent),
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            written = handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(target))
        target.chmod(mode)
        return written
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def write_private_text_atomic(
    path: PathLike,
    content: str,
    encoding: str = "utf-8",
    mode: int = PRIVATE_FILE_MODE,
) -> int:
    return write_private_bytes_atomic(path, content.encode(encoding), mode=mode)
