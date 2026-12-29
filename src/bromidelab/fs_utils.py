"""Pixel-blind atomic file write utilities shared across orchestrator and workers."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import secrets
import threading
from typing import Any


def unique_tmp_path(dest: Path, *, hidden: bool = True) -> Path:
    """Return a unique sibling temporary path containing '.tmp.' for orphan GC."""
    prefix = "." if hidden else ""
    nonce = secrets.token_hex(6)
    name = f"{prefix}{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{nonce}"
    return dest.parent / name


def atomic_write_bytes(
    dest: Path,
    data: bytes,
    *,
    before_replace: Callable[[], bool] | None = None,
    verify_nonempty: bool = False,
    fsync: bool = True,
    hidden_tmp: bool = True,
) -> int:
    """Atomically write bytes via unique sibling temp file and os.replace().

    When before_replace is provided, it runs right before os.replace(); returning
    False or raising aborts the write and removes the temp file.
    """
    if verify_nonempty and not data:
        raise ValueError(f"Refusing to write empty file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(dest, hidden=hidden_tmp)
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            if fsync:
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        size = int(tmp.stat().st_size)
        if verify_nonempty and size <= 0:
            raise ValueError(f"Temp file is empty: {tmp}")
        if before_replace is not None and before_replace() is False:
            raise RuntimeError(f"Write aborted before replace: {dest}")
        os.replace(tmp, dest)
        return size
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(dest: Path, text: str) -> None:
    """Atomically write UTF-8 text via unique sibling temp file and os.replace()."""
    atomic_write_bytes(dest, text.encode("utf-8"))


def atomic_write_json(
    dest: Path,
    payload: Any,
    *,
    indent: int | None = 2,
    hidden_tmp: bool = True,
) -> None:
    """Atomically serialize a JSON payload to disk."""
    if indent is None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    else:
        raw = json.dumps(payload, indent=indent, ensure_ascii=False).encode("utf-8")
    atomic_write_bytes(dest, raw, hidden_tmp=hidden_tmp)
