"""Atomic file writers delegating to the shared bromidelab.fs_utils module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bromidelab.fs_utils import (
    atomic_write_bytes as _fs_atomic_write_bytes,
    atomic_write_json as _fs_atomic_write_json,
    unique_tmp_path,
)

_unique_tmp_path = unique_tmp_path


def atomic_write_bytes(dest: Path, data: bytes) -> int:
    """Atomically write non-empty bytes to dest via unique temp file + os.replace()."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"Expected bytes-like object, got {type(data).__name__}")
    return _fs_atomic_write_bytes(Path(dest), bytes(data), verify_nonempty=True, hidden_tmp=False)


def atomic_write_json(dest: Path, obj: Any) -> None:
    """Atomically serialize obj as compact UTF-8 JSON via atomic_write_bytes."""
    _fs_atomic_write_json(Path(dest), obj, indent=None, hidden_tmp=False)
