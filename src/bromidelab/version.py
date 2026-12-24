"""Single source of truth for BromideLab display version (reads VERSION file)."""

from __future__ import annotations

import os
from pathlib import Path

_FALLBACK_VERSION = "v0.1-beta"


def _read_version() -> str:
    env_ver = os.environ.get("BROMIDELAB_VERSION", "").strip()
    if env_ver:
        return env_ver
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "VERSION",  # repo root: src/bromidelab/version.py -> VERSION
        here.parents[3] / "VERSION",  # standalone zip: app/src/bromidelab/version.py -> VERSION
    ]
    for path in candidates:
        try:
            if path.is_file():
                val = path.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except OSError:
            continue
    return _FALLBACK_VERSION


APP_VERSION: str = _read_version()
