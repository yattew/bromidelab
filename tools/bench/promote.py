#!/usr/bin/env python3
"""Promote a verified local benchmark run into committed benchmarks/history/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from common import (
    DASHBOARD_DEFAULT_OUT,
    EXIT_FAIL,
    EXIT_PASS,
    HISTORY_DIR,
    slugify,
    write_json_atomic,
)

SUITE_KEYS = [
    "live_cpu",
    "live_wgpu",
    "export_cli_cpu",
    "export_cli_wgpu",
    "export_ui_cpu",
    "export_ui_wgpu",
    "fidelity",
]


def _compact_fidelity(data: dict[str, Any]) -> dict[str, Any]:
    """Keep compact fidelity metrics; drop large raw base64 patches if oversized."""
    out = dict(data)
    patches = out.get("worst_patches")
    if isinstance(patches, list):
        compact_patches = []
        for p in patches:
            if not isinstance(p, dict):
                continue
            compact_patches.append({k: v for k, v in p.items() if not k.endswith("_b64")})
        out["worst_patches"] = compact_patches
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Promote a local benchmark run to history.")
    p.add_argument("--run-dir", type=Path, required=True, help="Path to local run directory.")
    p.add_argument("--out-history", type=Path, default=HISTORY_DIR)
    p.add_argument(
        "--regen-dashboard",
        dest="regen_dashboard",
        action="store_true",
        default=True,
        help="Regenerate benchmarks/index.html after promotion (default: True).",
    )
    p.add_argument(
        "--no-regen-dashboard",
        dest="regen_dashboard",
        action="store_false",
        help="Skip regenerating benchmarks/index.html.",
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing snapshot if present.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        print(f"[promote] ERROR: missing {meta_path}", file=sys.stderr)
        return EXIT_FAIL

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    version_slug = slugify(str(meta.get("version") or "unknown"))
    machine_slug = slugify(
        str(meta.get("machine", {}).get("slug") or meta.get("machine", {}).get("label") or "machine")
    )
    sha = slugify(str(meta.get("git", {}).get("sha") or "unknown"))
    run_id = slugify(str(meta.get("run_id") or run_dir.name))

    dest_dir = args.out_history / version_slug
    dest_path = dest_dir / f"{machine_slug}_{sha}_{run_id}.json"
    if dest_path.exists() and not args.force:
        print(
            f"[promote] ERROR: snapshot already exists: {dest_path} (use --force to overwrite)",
            file=sys.stderr,
        )
        return EXIT_FAIL

    snapshot: dict[str, Any] = {"meta": dict(meta)}
    snapshot["meta"]["promoted"] = True

    included: list[str] = []
    for key in SUITE_KEYS:
        src = run_dir / f"{key}.json"
        if not src.is_file():
            continue
        data = json.loads(src.read_text(encoding="utf-8"))
        if key == "fidelity" and isinstance(data, dict):
            data = _compact_fidelity(data)
        snapshot[key] = data
        included.append(key)

    write_json_atomic(dest_path, snapshot)
    meta["promoted"] = True
    write_json_atomic(meta_path, meta)
    print(f"[promote] wrote {dest_path} (suites={','.join(included) or 'none'})")

    if args.regen_dashboard:
        report_script = BENCH_DIR / "report_html.py"
        if report_script.is_file():
            cmd = [
                sys.executable,
                str(report_script),
                "--history-dir",
                str(args.out_history),
                "--out",
                str(DASHBOARD_DEFAULT_OUT),
            ]
            res = subprocess.run(cmd, cwd=REPO_ROOT)
            if res.returncode != 0:
                print(f"[promote] WARNING: report_html.py exited with {res.returncode}")
                return int(res.returncode)
            print(f"[promote] regenerated {DASHBOARD_DEFAULT_OUT}")
        else:
            print(f"[promote] NOTE: {report_script} not found; skipping dashboard regen.")

    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
