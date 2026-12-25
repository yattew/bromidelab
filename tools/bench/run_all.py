#!/usr/bin/env python3
"""Manual-only unified orchestrator for BromideLab benchmark suites.

Creates a new immutable run directory per invocation (never overwrites past runs),
runs each requested suite in an isolated subprocess, builds dashboard.html, and
updates .bench/latest_dashboard.html (copy only).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import webbrowser

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from common import (
    BENCH_DATA_DIR,
    EXIT_FAIL,
    EXIT_PASS,
    EXIT_WARN,
    init_run_meta,
    make_run_dir,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all BromideLab benchmark suites.")
    p.add_argument("--tier", choices=["core", "ultra", "all"], default="core")
    p.add_argument("--run-cpu", action="store_true", help="Run CPU backend suites.")
    p.add_argument("--run-gpu", action="store_true", help="Run WGPU backend suites.")
    p.add_argument(
        "--suites",
        type=str,
        default="live,export_cli,export_ui,fidelity",
        help="Comma-separated suites: live,export_cli,export_ui,fidelity",
    )
    p.add_argument("--machine-label", type=str, default="")
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--baseline-json", type=Path, default=None)
    p.add_argument("--version-override", type=str, default=None, help="Override version label (e.g. v0.1-beta).")
    p.add_argument("--src-root", type=Path, default=None, help="Optional checkout src/ path for benchmarking another revision.")
    p.add_argument("--open", action="store_true", help="Open dashboard in Chrome/browser.")
    p.add_argument("--keep-outputs", action="store_true")
    return p.parse_args()


def _run_step(
    name: str,
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, int, float]:
    print(f"\n=== [{name}] {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=cwd or REPO_ROOT, env=env)
        rc = int(proc.returncode)
    except FileNotFoundError as exc:
        print(f"[{name}] executable missing: {exc}", flush=True)
        rc = EXIT_FAIL
    elapsed = time.perf_counter() - t0
    status = "PASS" if rc == EXIT_PASS else ("WARN" if rc == EXIT_WARN else "FAIL")
    print(f"=== [{name}] {status} (rc={rc}, {elapsed:.1f}s) ===", flush=True)
    return name, rc, elapsed


def _open_dashboard(path: Path) -> None:
    if sys.platform == "darwin":
        res = subprocess.run(["open", "-a", "Google Chrome", str(path)], check=False)
        if res.returncode == 0:
            return
    webbrowser.open(path.resolve().as_uri())


def main() -> int:
    args = parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    run_cpu = args.run_cpu
    run_gpu = args.run_gpu
    if not run_cpu and not run_gpu:
        run_cpu = True
        run_gpu = True

    backends: list[str] = []
    if run_cpu:
        backends.append("cpu")
    if run_gpu:
        backends.append("wgpu")

    run_dir, version, run_id = make_run_dir(version=args.version_override)
    meta = init_run_meta(
        run_dir,
        run_id=run_id,
        version=version,
        tier=args.tier,
        machine_label=args.machine_label,
        notes=args.notes,
    )

    py_env: dict[str, str] | None = None
    ui_env: dict[str, str] | None = None
    target_cwd: Path = REPO_ROOT
    if args.src_root is not None:
        src_root = args.src_root.expanduser().resolve()
        target_cwd = src_root.parent if src_root.name == "src" else src_root
        py_env = dict(os.environ)
        existing_pp = py_env.get("PYTHONPATH", "")
        py_env["PYTHONPATH"] = (
            f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else str(src_root)
        )
        ui_env = dict(os.environ)
        ui_env["BROMIDELAB_REPO_ROOT"] = str(target_cwd)
        print(f"[run_all] src_root={src_root} cwd={target_cwd}")

    print(f"[run_all] version={version} run_id={run_id} dir={run_dir}")
    print(f"[run_all] machine={meta.get('machine', {}).get('label', 'unknown')}")

    results: list[tuple[str, int, float]] = []

    if "live" in suites:
        script = BENCH_DIR / "suite_live.py"
        if script.is_file():
            prejpeg_dir = run_dir / "_live_prejpeg_cpu"
            cpu_live_json = run_dir / "live_cpu.json"
            for be in backends:
                cmd = [
                    sys.executable,
                    str(script),
                    "--run-dir",
                    str(run_dir),
                    "--backend",
                    be,
                ]
                if be == "cpu" and "wgpu" in backends:
                    cmd.extend(["--save-prejpeg-dir", str(prejpeg_dir)])
                elif be == "wgpu" and cpu_live_json.is_file():
                    cmd.extend(["--compare-cpu-json", str(cpu_live_json)])
                    if prejpeg_dir.is_dir():
                        cmd.extend(["--compare-prejpeg-dir", str(prejpeg_dir)])
                results.append(_run_step(f"live_{be}", cmd, cwd=target_cwd, env=py_env))
        else:
            results.append(("live (missing suite_live.py)", EXIT_WARN, 0.0))

    cli_json_by_be: dict[str, Path] = {}
    if "export_cli" in suites:
        script = BENCH_DIR / "suite_export_cli.py"
        if script.is_file():
            for be in backends:
                out_json = run_dir / f"export_cli_{be}.json"
                cli_json_by_be[be] = out_json
                cmd = [
                    sys.executable,
                    str(script),
                    "--run-dir",
                    str(run_dir),
                    "--backend",
                    be,
                    "--tier",
                    args.tier,
                    "--formats",
                ]
                if args.keep_outputs or "export_ui" in suites:
                    cmd.append("--keep-outputs")
                results.append(_run_step(f"export_cli_{be}", cmd, cwd=target_cwd, env=py_env))
        else:
            results.append(("export_cli (missing suite_export_cli.py)", EXIT_WARN, 0.0))

    if "export_ui" in suites:
        script = BENCH_DIR / "suite_export_ui.mjs"
        if script.is_file():
            for be in backends:
                cmd = [
                    "node",
                    str(script),
                    "--run-dir",
                    str(run_dir),
                    "--backend",
                    be,
                    "--tier",
                    args.tier,
                ]
                cli_json = cli_json_by_be.get(be) or (run_dir / f"export_cli_{be}.json")
                if cli_json.is_file():
                    cmd.extend(["--cli-json", str(cli_json)])
                results.append(_run_step(f"export_ui_{be}", cmd, cwd=target_cwd, env=ui_env))
        else:
            results.append(("export_ui (missing suite_export_ui.mjs)", EXIT_WARN, 0.0))

    if "fidelity" in suites:
        script = BENCH_DIR / "suite_fidelity.py"
        if script.is_file():
            cmd = [
                sys.executable,
                str(script),
                "--run-dir",
                str(run_dir),
                "--tier",
                args.tier,
            ]
            if args.baseline_json is not None:
                cmd.extend(["--baseline-json", str(args.baseline_json)])
            results.append(_run_step("fidelity", cmd, cwd=target_cwd, env=py_env))
        else:
            results.append(("fidelity (missing suite_fidelity.py)", EXIT_WARN, 0.0))

    dashboard_path = run_dir / "dashboard.html"
    latest_dashboard = BENCH_DATA_DIR / "latest_dashboard.html"
    report_script = BENCH_DIR / "report_html.py"
    if report_script.is_file():
        rep_cmd = [
            sys.executable,
            str(report_script),
            "--run-dir",
            str(run_dir),
            "--out",
            str(dashboard_path),
        ]
        results.append(_run_step("report_html", rep_cmd))
        if dashboard_path.is_file():
            latest_dashboard.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dashboard_path, latest_dashboard)
            print(f"[run_all] updated {latest_dashboard}")
    else:
        results.append(("report_html (missing report_html.py)", EXIT_WARN, 0.0))

    print("\n--- Summary ---")
    print(f"{'Suite':<28} {'Status':<8} {'RC':<4} {'Elapsed':>8}")
    hard_fail = False
    for name, rc, elapsed in results:
        status = "PASS" if rc == EXIT_PASS else ("WARN" if rc == EXIT_WARN else "FAIL")
        if rc == EXIT_FAIL:
            hard_fail = True
        print(f"{name:<28} {status:<8} {rc:<4} {elapsed:>7.1f}s")
    print(f"Run dir: {run_dir}")

    if args.open and dashboard_path.is_file():
        _open_dashboard(dashboard_path)

    return EXIT_FAIL if hard_fail else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
