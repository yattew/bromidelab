#!/usr/bin/env python3
"""Generate a self-contained offline HTML benchmark dashboard for BromideLab.

Strictly OSI open-source / Python stdlib only. Zero external CDN dependencies.

Usage:
  uv run python tools/bench/report_html.py \
    --run-dir .bench/runs/v0-2-beta/20261225T083642Z_6012981 \
    --runs-root .bench/runs \
    --history-dir benchmarks/history \
    --out benchmarks/index.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = REPO_ROOT / ".bench" / "runs"
DEFAULT_HISTORY_DIR = REPO_ROOT / "benchmarks" / "history"

RUN_FILES = {
    "meta": "meta.json",
    "live_cpu": "live_cpu.json",
    "live_wgpu": "live_wgpu.json",
    "export_cli_cpu": "export_cli_cpu.json",
    "export_cli_wgpu": "export_cli_wgpu.json",
    "export_ui_cpu": "export_ui_cpu.json",
    "export_ui_wgpu": "export_ui_wgpu.json",
    "fidelity": "fidelity.json",
}


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    try:
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _pick_first(mapping: dict[str, Any] | None, *keys: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _version_sort_key(version: str) -> tuple[int, int, int, int, int, str]:
    s = str(version or "").strip()
    if s.startswith(("v", "V")):
        s = s[1:]
    m = re.match(r"^(\d+)[.\-_](\d+)(?:[.\-_](\d+))?(.*)$", s)
    if not m:
        return (999999, 999999, 999999, 9, 0, str(version or ""))
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3)) if m.group(3) is not None else 0
    rest = (m.group(4) or "").lower()
    if "alpha" in rest:
        pre_rank = 1
    elif "beta" in rest:
        pre_rank = 2
    elif "rc" in rest:
        pre_rank = 3
    elif rest.strip(".-_"):
        pre_rank = 0
    else:
        pre_rank = 4
    pm = re.search(r"(\d+)", rest)
    pre_num = int(pm.group(1)) if pm else 0
    return (major, minor, patch, pre_rank, pre_num, str(version or ""))


def _extract_stat_val(val: Any, stat: str = "median") -> float | None:
    direct = _safe_float(val)
    if direct is not None:
        return direct
    if isinstance(val, dict):
        return _safe_float(
            _pick_first(val, stat, "median", "p50", "mean", "p95", "min", "max")
        )
    return None


def _median(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


def _extract_live_summary(data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    p50 = _safe_float(_pick_first(summary, "p50_ms", "median_p50_ms", "median_ms"))
    p95 = _safe_float(_pick_first(summary, "p95_ms", "median_p95_ms"))
    scenarios_raw = data.get("scenarios") or data.get("results") or data.get("cases") or []
    scenarios: list[dict[str, Any]]
    if isinstance(scenarios_raw, dict):
        scenarios = [
            {"name": k, **(v if isinstance(v, dict) else {"p50_ms": v})}
            for k, v in scenarios_raw.items()
        ]
    elif isinstance(scenarios_raw, list):
        scenarios = [s for s in scenarios_raw if isinstance(s, dict)]
    else:
        scenarios = []
    if p50 is None and scenarios:
        vals = [_safe_float(_pick_first(s, "p50_ms", "p50", "median_ms")) for s in scenarios]
        p50 = _median([v for v in vals if v is not None])
    if p95 is None and scenarios:
        vals = [_safe_float(_pick_first(s, "p95_ms", "p95")) for s in scenarios]
        p95 = _median([v for v in vals if v is not None])
    return {
        "p50_ms": p50,
        "p95_ms": p95,
        "scenario_count": len(scenarios),
    }


def _extract_export_summary(
    data: dict[str, Any] | None,
    preset_key: str | None = None,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    presets = data.get("presets") if isinstance(data.get("presets"), dict) else {}
    if preset_key is not None:
        if preset_key in presets and isinstance(presets[preset_key], dict):
            src = presets[preset_key]
        else:
            return {}
    elif "summary" not in data and presets:
        src = presets.get("p1_fast_gold") or next(iter(presets.values())) or {}
    else:
        src = data
    if not isinstance(src, dict):
        return {}
    summary = src.get("summary") if isinstance(src.get("summary"), dict) else src
    photos = src.get("photos") or src.get("items") or src.get("results") or src.get("files") or []
    avg_s = _safe_float(
        _pick_first(summary, "mean_s", "avg_s_per_photo", "mean_wall_s", "s_per_photo")
    )
    total_s = _safe_float(_pick_first(summary, "total_wall_s", "total_s", "wall_s"))
    ppm = _safe_float(_pick_first(summary, "photos_per_min", "throughput_ppm", "ppm"))
    mp_s = _safe_float(_pick_first(summary, "mp_per_s", "throughput_mp_s"))
    if avg_s is None and isinstance(photos, list):
        vals = [
            _safe_float(_pick_first(p, "wall_s", "elapsed_s", "duration_s", "total_s"))
            for p in photos
            if isinstance(p, dict)
        ]
        vals = [v for v in vals if v is not None and v > 0]
        if vals:
            avg_s = sum(vals) / len(vals)
            total_s = total_s if total_s is not None else sum(vals)
    if ppm is None and avg_s and avg_s > 0:
        ppm = 60.0 / avg_s
    return {
        "avg_s": avg_s,
        "total_s": total_s,
        "photos_per_min": ppm,
        "mp_per_s": mp_s,
        "photo_count": len(photos) if isinstance(photos, list) else 0,
    }


def _extract_fidelity_status(data: dict[str, Any] | None) -> str:
    if not isinstance(data, dict):
        return "MISSING"
    status = _pick_first(data, "overall_status", "status", "verdict")
    if isinstance(status, str) and status.strip():
        return status.strip().upper()
    rc = data.get("exit_code")
    if rc == 0:
        return "PASS"
    if rc == 2:
        return "WARN"
    if rc == 1:
        return "FAIL"
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    status = _pick_first(summary, "overall_status", "status", "verdict")
    if isinstance(status, str) and status.strip():
        return status.strip().upper()
    return "UNKNOWN"


def _extract_fidelity_kpis(data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    modes = data.get("modes") if isinstance(data.get("modes"), dict) else {}
    mode_a_sum = (
        data.get("mode_a_summary")
        if isinstance(data.get("mode_a_summary"), dict)
        else (
            (modes.get("gpu_vs_cpu") or {}).get("summary")
            if isinstance(modes.get("gpu_vs_cpu"), dict)
            else {}
        )
    )
    mode_b_sum = (
        data.get("mode_b_summary")
        if isinstance(data.get("mode_b_summary"), dict)
        else (
            (modes.get("rcd_vs_libraw") or {}).get("summary")
            if isinstance(modes.get("rcd_vs_libraw"), dict)
            else {}
        )
    )
    mode_b_rcd_sum = (
        data.get("mode_b_summary_rcd_only")
        if isinstance(data.get("mode_b_summary_rcd_only"), dict)
        else {}
    )

    mode_a_items = data.get("mode_a_gpu_vs_cpu") if isinstance(data.get("mode_a_gpu_vs_cpu"), list) else []
    mode_b_items = data.get("mode_b_rcd_vs_libraw") if isinstance(data.get("mode_b_rcd_vs_libraw"), list) else []
    used_gpu_demosaic_count = 0
    total_demosaic_tracked = 0
    for item in mode_a_items + mode_b_items:
        if isinstance(item, dict) and "used_gpu_demosaic" in item and isinstance(item["used_gpu_demosaic"], bool):
            total_demosaic_tracked += 1
            if item["used_gpu_demosaic"]:
                used_gpu_demosaic_count += 1

    wgpu_info = data.get("wgpu") if isinstance(data.get("wgpu"), dict) else {}
    return {
        "fid_mode_a_psnr_median": _extract_stat_val(
            _pick_first(mode_a_sum, "psnr_db", "median_psnr_db", "psnr"), "median"
        ),
        "fid_mode_a_de00_median": _extract_stat_val(
            _pick_first(mode_a_sum, "de00", "delta_e00", "median_delta_e00"), "median"
        ),
        "fid_mode_a_de00_p95": _extract_stat_val(
            _pick_first(mode_a_sum, "de00", "delta_e00"), "p95"
        ),
        "fid_mode_b_psnr_median": _extract_stat_val(
            _pick_first(mode_b_sum, "psnr_db", "median_psnr_db", "psnr"), "median"
        ),
        "fid_mode_b_de00_median": _extract_stat_val(
            _pick_first(mode_b_sum, "de00", "delta_e00", "median_delta_e00"), "median"
        ),
        "fid_mode_b_de00_p95": _extract_stat_val(
            _pick_first(mode_b_sum, "de00", "delta_e00"), "p95"
        ),
        "fid_mode_b_rcd_only_psnr_median": _extract_stat_val(
            _pick_first(mode_b_rcd_sum, "psnr_db", "median_psnr_db", "psnr"), "median"
        ),
        "fid_mode_b_rcd_only_de00_median": _extract_stat_val(
            _pick_first(mode_b_rcd_sum, "de00", "delta_e00", "median_delta_e00"), "median"
        ),
        "fid_used_gpu_demosaic_count": used_gpu_demosaic_count if total_demosaic_tracked else None,
        "fid_total_demosaic_tracked": total_demosaic_tracked if total_demosaic_tracked else None,
        "fid_wgpu_available": wgpu_info.get("available") if isinstance(wgpu_info.get("available"), bool) else None,
    }


def _compute_speedup(cpu_val: float | None, gpu_val: float | None) -> float | None:
    if cpu_val is None or gpu_val is None or gpu_val <= 0:
        return None
    return cpu_val / gpu_val


def load_single_run(run_dir: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = {"_dir": str(run_dir)}
    for key, filename in RUN_FILES.items():
        bundle[key] = _load_json(run_dir / filename)
    return bundle


def _compact_history_row(
    *,
    source: str,
    path: str,
    meta: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    machine = meta.get("machine") if isinstance(meta.get("machine"), dict) else {}
    git = meta.get("git") if isinstance(meta.get("git"), dict) else {}

    live_cpu = _extract_live_summary(bundle.get("live_cpu"))
    live_gpu = _extract_live_summary(bundle.get("live_wgpu"))
    exp_cpu = _extract_export_summary(bundle.get("export_cli_cpu"))
    exp_gpu = _extract_export_summary(bundle.get("export_cli_wgpu"))
    exp_p2_cpu = _extract_export_summary(bundle.get("export_cli_cpu"), preset_key="p2_heavy_modern_nr")
    exp_p2_gpu = _extract_export_summary(bundle.get("export_cli_wgpu"), preset_key="p2_heavy_modern_nr")
    ui_gpu = _extract_export_summary(bundle.get("export_ui_wgpu"))
    ui_cpu = _extract_export_summary(bundle.get("export_ui_cpu"))

    live_speedup = _compute_speedup(live_cpu.get("p50_ms"), live_gpu.get("p50_ms"))
    export_speedup = _compute_speedup(exp_cpu.get("avg_s"), exp_gpu.get("avg_s"))
    ui_speedup = _compute_speedup(ui_cpu.get("avg_s"), ui_gpu.get("avg_s"))
    fid_raw = bundle.get("fidelity")
    fidelity_status = _extract_fidelity_status(fid_raw)
    fid_kpis = _extract_fidelity_kpis(fid_raw)

    missing_suites: list[str] = []
    for k in ("live_cpu", "live_wgpu", "export_cli_cpu", "export_cli_wgpu", "export_ui_cpu", "export_ui_wgpu", "fidelity"):
        if not isinstance(bundle.get(k), dict):
            missing_suites.append(k)
    if fid_kpis.get("fid_total_demosaic_tracked") is None and isinstance(fid_raw, dict):
        # Older runs may not record per-photo used_gpu_demosaic flag.
        missing_suites.append("gpu_demosaic_flag")

    return {
        "source": source,
        "path": path,
        "version": str(meta.get("version") or "unknown"),
        "run_id": str(meta.get("run_id") or Path(path).parent.name),
        "timestamp_utc": str(meta.get("timestamp_utc") or ""),
        "git_sha": str(git.get("sha") or "unknown"),
        "git_branch": str(git.get("branch") or "unknown"),
        "git_dirty": bool(git.get("dirty", False)),
        "tier": str(meta.get("tier") or ""),
        "machine_label": str(machine.get("label") or machine.get("model") or "Unknown Machine"),
        "machine_slug": str(machine.get("slug") or ""),
        "gpu_adapter": str(machine.get("gpu_adapter") or ""),
        "ram_gb": _safe_float(machine.get("ram_gb")),
        "disk_total_gb": _safe_float(machine.get("disk_total_gb")),
        "live_cpu_p50_ms": live_cpu.get("p50_ms"),
        "live_gpu_p50_ms": live_gpu.get("p50_ms"),
        "live_cpu_p95_ms": live_cpu.get("p95_ms"),
        "live_gpu_p95_ms": live_gpu.get("p95_ms"),
        "live_speedup": live_speedup,
        "export_cpu_s": exp_cpu.get("avg_s"),
        "export_gpu_s": exp_gpu.get("avg_s"),
        "export_cpu_ppm": exp_cpu.get("photos_per_min"),
        "export_gpu_ppm": exp_gpu.get("photos_per_min"),
        "export_p2_cpu_s": exp_p2_cpu.get("avg_s"),
        "export_p2_gpu_s": exp_p2_gpu.get("avg_s"),
        "export_speedup": export_speedup,
        "ui_cpu_s": ui_cpu.get("avg_s"),
        "ui_gpu_s": ui_gpu.get("avg_s"),
        "ui_cpu_ppm": ui_cpu.get("photos_per_min"),
        "ui_gpu_ppm": ui_gpu.get("photos_per_min"),
        "ui_speedup": ui_speedup,
        "fidelity_status": fidelity_status,
        **fid_kpis,
        "missing_suites": missing_suites,
        "promoted": bool(meta.get("promoted", source == "history")),
    }


def collect_history(runs_root: Path, history_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    if history_dir.is_dir():
        for snap_path in sorted(history_dir.rglob("*.json"), reverse=True):
            data = _load_json(snap_path)
            if not isinstance(data, dict):
                continue
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else data
            row = _compact_history_row(
                source="history",
                path=str(snap_path),
                meta=meta,
                bundle=data,
            )
            key = (row["version"], row["run_id"], row["machine_label"])
            seen_keys.add(key)
            rows.append(row)

    if runs_root.is_dir():
        for meta_path in sorted(runs_root.glob("*/*/meta.json"), reverse=True):
            run_dir = meta_path.parent
            bundle = load_single_run(run_dir)
            meta = bundle.get("meta") if isinstance(bundle.get("meta"), dict) else {}
            row = _compact_history_row(
                source="local_run",
                path=str(run_dir),
                meta=meta,
                bundle=bundle,
            )
            key = (row["version"], row["run_id"], row["machine_label"])
            if key in seen_keys:
                continue
            rows.append(row)

    rows.sort(key=lambda r: (r.get("timestamp_utc") or "", r.get("run_id") or ""), reverse=True)
    return rows


def choose_active_bundle(
    run_dir: Path | None,
    runs_root: Path,
    history_dir: Path,
) -> dict[str, Any]:
    if run_dir is not None and run_dir.is_dir():
        return load_single_run(run_dir)

    if runs_root.is_dir():
        metas = sorted(runs_root.glob("*/*/meta.json"), reverse=True)
        if metas:
            return load_single_run(metas[0].parent)

    if history_dir.is_dir():
        snaps = sorted(history_dir.rglob("*.json"), reverse=True)
        for snap in snaps:
            data = _load_json(snap)
            if isinstance(data, dict):
                data.setdefault("_dir", str(snap))
                return data

    return {
        "_dir": str(run_dir) if run_dir else "",
        "meta": None,
        "live_cpu": None,
        "live_wgpu": None,
        "export_cli_cpu": None,
        "export_cli_wgpu": None,
        "export_ui_cpu": None,
        "export_ui_wgpu": None,
        "fidelity": None,
    }


def _build_html(title: str, payload: dict[str, Any]) -> str:
    esc_title = html.escape(title, quote=True)
    embedded_json = _safe_json_for_script(payload)

    meta = (payload.get("run") or {}).get("meta") or {}
    machine = meta.get("machine") if isinstance(meta.get("machine"), dict) else {}
    git = meta.get("git") if isinstance(meta.get("git"), dict) else {}

    version_txt = html.escape(str(meta.get("version") or "—"))
    run_id_txt = html.escape(str(meta.get("run_id") or "—"))
    sha_txt = html.escape(str(git.get("sha") or "—"))
    branch_txt = html.escape(str(git.get("branch") or "—"))
    dirty_bool = bool(git.get("dirty", False))
    dirty_badge = (
        '<span class="badge warn">dirty</span>'
        if dirty_bool
        else '<span class="badge pass">clean</span>'
    )
    ts_txt = html.escape(str(meta.get("timestamp_utc") or "No run loaded"))
    machine_label = html.escape(
        str(machine.get("label") or machine.get("model") or "Machine not yet recorded")
    )
    tier_txt = html.escape(str(meta.get("tier") or "—"))
    os_txt = html.escape(str(machine.get("os") or "—"))
    cores_txt = html.escape(str(machine.get("cpu_cores") or "—"))
    gpu_txt = html.escape(str(machine.get("gpu_adapter") or "—"))
    ram_txt = html.escape(f"{machine.get('ram_gb')} GB" if machine.get("ram_gb") else "—")
    disk_txt = html.escape(
        f"{int(round(machine.get('disk_total_gb')))} GB"
        if isinstance(machine.get("disk_total_gb"), (int, float))
        and machine.get("disk_total_gb")
        else "—"
    )
    py_txt = html.escape(str(machine.get("python") or "—"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc_title}</title>
<style>
  :root {{
    --bg: #0a0e13;
    --card: #131b24;
    --card-2: #18222e;
    --border: #24303e;
    --text: #e6edf5;
    --muted: #8b9bb0;
    --amber: #e8a849;
    --teal: #4fd1c5;
    --emerald: #58d68d;
    --coral: #ff6b81;
    --violet: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.45; }}
  .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 20px 24px 64px; }}

  header.topbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; }}
  .brand {{ display: flex; align-items: center; gap: 12px; }}
  .brand-mark {{ width: 34px; height: 34px; border-radius: 8px; background: linear-gradient(135deg, #2a1f10, #12282a); border: 1px solid #3c3426; display: grid; place-items: center; color: var(--amber); font-weight: 700; font-family: var(--mono); }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 12px; }}

  .banner {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; margin-bottom: 18px; display: grid; grid-template-columns: 1.4fr 2fr; gap: 16px; }}
  @media (max-width: 900px) {{ .banner {{ grid-template-columns: 1fr; }} }}
  .banner-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 4px; }}
  .machine-name {{ font-size: 16px; font-weight: 700; color: var(--amber); margin-bottom: 4px; }}
  .banner-meta {{ display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12px; color: var(--muted); }}
  .banner-meta b {{ color: var(--text); font-weight: 600; }}
  .specs-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 8px 14px; font-size: 12px; }}
  .spec-item span {{ display: block; color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .spec-item strong {{ color: var(--text); font-family: var(--mono); font-size: 12px; word-break: break-word; }}

  .badge {{ display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; font-family: var(--mono); text-transform: uppercase; letter-spacing: 0.03em; border: 1px solid transparent; white-space: nowrap; }}
  .badge.pass {{ background: rgba(88, 214, 141, 0.14); color: var(--emerald); border-color: rgba(88, 214, 141, 0.35); }}
  .badge.warn {{ background: rgba(232, 168, 73, 0.14); color: var(--amber); border-color: rgba(232, 168, 73, 0.35); }}
  .badge.fail {{ background: rgba(255, 107, 129, 0.14); color: var(--coral); border-color: rgba(255, 107, 129, 0.35); }}
  .badge.gpu {{ background: rgba(79, 209, 197, 0.14); color: var(--teal); border-color: rgba(79, 209, 197, 0.35); }}
  .badge.neutral {{ background: rgba(139, 155, 176, 0.12); color: var(--muted); border-color: var(--border); }}

  nav.tabs {{ display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 18px; padding-bottom: 0; }}
  nav.tabs button {{ appearance: none; background: transparent; border: none; border-bottom: 2px solid transparent; color: var(--muted); padding: 10px 14px; font-size: 13px; font-weight: 600; cursor: pointer; transition: color .15s, border-color .15s; }}
  nav.tabs button:hover {{ color: var(--text); }}
  nav.tabs button.active {{ color: var(--amber); border-bottom-color: var(--amber); }}

  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  .grid-4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }}
  @media (max-width: 1100px) {{ .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .grid-3 {{ grid-template-columns: 1fr; }} }}
  @media (max-width: 820px) {{ .grid-4, .grid-2 {{ grid-template-columns: 1fr; }} }}

  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 14px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .card h3 {{ margin: 0 0 8px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin-bottom: 6px; }}
  .kpi .value {{ font-size: 26px; font-weight: 700; font-family: var(--mono); font-variant-numeric: tabular-nums; line-height: 1.15; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .amber {{ color: var(--amber); }}
  .teal {{ color: var(--teal); }}
  .emerald {{ color: var(--emerald); }}
  .coral {{ color: var(--coral); }}

  .section-head {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 18px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }}
  .section-head h2 {{ margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }}
  .chip-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}

  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .btn {{ background: var(--card-2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .btn:hover {{ border-color: var(--muted); }}
  .btn.active {{ background: rgba(232, 168, 73, 0.16); color: var(--amber); border-color: var(--amber); }}
  .btn.teal.active {{ background: rgba(79, 209, 197, 0.16); color: var(--teal); border-color: var(--teal); }}
  select.ctrl {{ background: var(--card-2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; font-size: 12px; }}

  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; text-transform: uppercase; font-size: 10px; letter-spacing: 0.06em; background: rgba(10, 14, 19, 0.35); position: sticky; top: 0; }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  tbody tr:hover {{ background: rgba(255,255,255,0.025); }}

  .empty {{ padding: 20px; text-align: center; color: var(--muted); background: rgba(10, 14, 19, 0.35); border: 1px dashed var(--border); border-radius: 10px; font-size: 13px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: var(--muted); margin-bottom: 8px; }}
  .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
  svg.chart {{ width: 100%; height: auto; display: block; }}

  .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .kv {{ background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .kv .k {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 3px; }}
  .kv .v {{ font-size: 15px; font-weight: 700; font-family: var(--mono); }}

  .qa-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
  .qa-stage {{ position: relative; background: #06090c; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: grid; place-items: center; min-height: 260px; }}
  .qa-wipe-wrap {{ position: relative; display: inline-block; max-width: 100%; line-height: 0; }}
  .qa-wipe-wrap img {{ display: block; max-width: 100%; max-height: 460px; width: auto; height: auto; image-rendering: pixelated; }}
  .qa-wipe-top {{ position: absolute; inset: 0; overflow: hidden; width: 50%; }}
  .qa-wipe-line {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: var(--amber); box-shadow: 0 0 8px rgba(0,0,0,0.8); pointer-events: none; }}
  .qa-canvas {{ max-width: 100%; max-height: 460px; image-rendering: pixelated; display: none; }}
  .qa-label-pill {{ position: absolute; top: 10px; background: rgba(10,14,19,0.82); border: 1px solid var(--border); color: var(--text); font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 6px; pointer-events: none; }}
  .qa-label-pill.left {{ left: 10px; color: var(--amber); }}
  .qa-label-pill.right {{ right: 10px; color: var(--teal); }}
  .qa-toolbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }}
  .qa-slider {{ width: 100%; accent-color: var(--amber); margin-top: 8px; }}
  footer {{ margin-top: 28px; color: var(--muted); font-size: 11px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; border-top: 1px solid var(--border); padding-top: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">BL</div>
      <div>
        <h1>{esc_title}</h1>
        <div class="subtitle">100% offline self-contained darkroom report &middot; zero external CDN dependencies</div>
      </div>
    </div>
    <div class="controls">
      <span class="badge neutral">{version_txt}</span>
      <span class="badge neutral">{tier_txt}</span>
      {dirty_badge}
    </div>
  </header>

  <section class="banner">
    <div>
      <div class="banner-title">Active Machine &amp; Build</div>
      <div class="machine-name">{machine_label}</div>
      <div class="banner-meta mono">
        <span>Version: <b>{version_txt}</b></span>
        <span>Run: <b>{run_id_txt}</b></span>
        <span>Git: <b>{sha_txt}</b> ({branch_txt})</span>
        <span>UTC: <b>{ts_txt}</b></span>
      </div>
    </div>
    <div class="specs-grid">
      <div class="spec-item"><span>OS</span><strong>{os_txt}</strong></div>
      <div class="spec-item"><span>CPU Cores</span><strong>{cores_txt}</strong></div>
      <div class="spec-item"><span>GPU Adapter</span><strong>{gpu_txt}</strong></div>
      <div class="spec-item"><span>Memory</span><strong>{ram_txt}</strong></div>
      <div class="spec-item"><span>Disk</span><strong>{disk_txt}</strong></div>
      <div class="spec-item"><span>Python</span><strong>{py_txt}</strong></div>
    </div>
  </section>

  <nav class="tabs" role="tablist">
    <button class="active" data-tab="overview" role="tab">Overview</button>
    <button data-tab="live" role="tab">Suite 1 &middot; Live Render (CPU vs GPU)</button>
    <button data-tab="export" role="tab">Suite 2 &middot; Export (CLI + UI)</button>
    <button data-tab="fidelity" role="tab">Suite 3 &middot; Fidelity &amp; Visual QA</button>
    <button data-tab="history" role="tab">Version &amp; Machine History</button>
  </nav>

  <section id="tab-overview" class="tab-panel active"></section>
  <section id="tab-live" class="tab-panel"></section>
  <section id="tab-export" class="tab-panel"></section>
  <section id="tab-fidelity" class="tab-panel"></section>
  <section id="tab-history" class="tab-panel"></section>

  <footer>
    <span>Generated by <span class="mono">tools/bench/report_html.py</span></span>
    <span>Local runs: <span class="mono">{html.escape(str(payload.get("runs_root", "")))}</span> &middot; History: <span class="mono">{html.escape(str(payload.get("history_dir", "")))}</span></span>
  </footer>
</div>

<script id="bench-data" type="application/json">{embedded_json}</script>
<script>
(function () {{
  "use strict";
  const DATA = JSON.parse(document.getElementById("bench-data").textContent || "{{}}");
  const RUN = DATA.run || {{}};
  const HISTORY = Array.isArray(DATA.history) ? DATA.history : [];

  const COLORS = {{
    cpu: "#e8a849",
    gpu: "#4fd1c5",
    emerald: "#58d68d",
    coral: "#ff6b81",
    violet: "#a78bfa",
    muted: "#8b9bb0",
    grid: "#24303e",
    text: "#e6edf5",
    stages: ["#e8a849", "#4fd1c5", "#58d68d", "#a78bfa", "#ff6b81", "#60a5fa", "#f472b6", "#34d399", "#fbbf24"]
  }};

  const KEY_LIVE_SCENARIOS = [
    "decode_full_cold",
    "decode_full_warm",
    "film_gold_negative_24t",
    "nr_cold_92_42_24t",
    "nr_cached_stock_swap_24t",
    "nr_slider_tweak_60_20_24t",
    "clarity_pos_28_24t"
  ];

  function esc(v) {{
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function num(v) {{
    if (v === null || v === undefined || typeof v === "boolean") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }}

  function pick(obj, keys) {{
    if (!obj || typeof obj !== "object") return undefined;
    for (const k of keys) {{
      if (obj[k] !== undefined && obj[k] !== null) return obj[k];
    }}
    return undefined;
  }}

  function statVal(obj, key = "median") {{
    const direct = num(obj);
    if (direct !== null) return direct;
    if (obj && typeof obj === "object") {{
      return num(pick(obj, [key, "median", "p50", "mean", "p95", "min", "max"]));
    }}
    return null;
  }}

  function fmt(v, d = 1, suffix = "") {{
    const n = num(v);
    return n === null ? "N/A" : n.toFixed(d) + suffix;
  }}

  function fmtSpeedup(cpuVal, gpuVal) {{
    const c = num(cpuVal), g = num(gpuVal);
    if (c === null || g === null || g <= 0) return null;
    return c / g;
  }}

  function statusBadge(status) {{
    const s = String(status || "MISSING").toUpperCase();
    let cls = "neutral";
    if (s === "PASS" || s === "OK" || s === "TRUE" || s === "HEALTHY" || s === "CLEAN" || s === "SAFE") cls = "pass";
    else if (s === "WARN" || s === "WARNING" || s === "PARTIAL") cls = "warn";
    else if (s === "FAIL" || s === "ERROR" || s === "FALSE" || s === "UNSAFE" || s === "STUCK") cls = "fail";
    else if (s === "GPU" || s === "RCD_GPU") cls = "gpu";
    return `<span class="badge ${{cls}}">${{esc(s)}}</span>`;
  }}

  function speedupBadge(sp) {{
    const n = num(sp);
    if (n === null) return '<span class="badge neutral">N/A</span>';
    const cls = n >= 1.5 ? "gpu" : n >= 1.0 ? "pass" : "fail";
    return `<span class="badge ${{cls}}">${{n.toFixed(2)}}x</span>`;
  }}

  function boolBadge(v, okLabel = "OK", failLabel = "FAIL") {{
    if (v === true) return `<span class="badge pass">${{esc(okLabel)}}</span>`;
    if (v === false) return `<span class="badge fail">${{esc(failLabel)}}</span>`;
    return '<span class="badge neutral">N/A</span>';
  }}

  function demosaicBadge(item) {{
    if (!item || typeof item !== "object") return '<span class="badge neutral">N/A</span>';
    if (item.used_gpu_demosaic === true) return '<span class="badge gpu">GPU demosaic</span>';
    if (item.used_gpu_demosaic === false) return '<span class="badge warn">LibRaw fallback</span>';
    if (item.fallback_parity_check === true) return '<span class="badge warn">LibRaw fallback</span>';
    if (num(item.linear_psnr_db) !== null && num(item.linear_psnr_db) >= 119) return '<span class="badge warn">LibRaw fallback</span>';
    if (item.expect_gpu_demosaic === false) return '<span class="badge neutral">Non-Bayer</span>';
    return '<span class="badge neutral">untracked</span>';
  }}

  function median(arr) {{
    const vals = arr.map(num).filter((x) => x !== null).sort((a, b) => a - b);
    if (!vals.length) return null;
    const m = Math.floor(vals.length / 2);
    return vals.length % 2 ? vals[m] : (vals[m - 1] + vals[m]) / 2;
  }}

  function mean(arr) {{
    const vals = arr.map(num).filter((x) => x !== null);
    if (!vals.length) return null;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  }}

  function parseSemver(v) {{
    let s = String(v || "").trim();
    if (s.startsWith("v") || s.startsWith("V")) s = s.slice(1);
    const m = s.match(/^(\\d+)[.\\-_](\\d+)(?:[.\\-_](\\d+))?(.*)$/);
    if (!m) return [999999, 999999, 999999, 9, 0, String(v || "")];
    const major = Number(m[1]);
    const minor = Number(m[2]);
    const patch = m[3] !== undefined ? Number(m[3]) : 0;
    const rest = (m[4] || "").toLowerCase();
    let preRank = 4;
    if (rest.includes("alpha")) preRank = 1;
    else if (rest.includes("beta")) preRank = 2;
    else if (rest.includes("rc")) preRank = 3;
    else if (rest.replace(/[.\\-_]/g, "").length) preRank = 0;
    const pm = rest.match(/(\\d+)/);
    const preNum = pm ? Number(pm[1]) : 0;
    return [major, minor, patch, preRank, preNum, String(v || "")];
  }}

  function compareVersions(a, b) {{
    const ka = parseSemver(a), kb = parseSemver(b);
    for (let i = 0; i < 5; i++) {{
      if (ka[i] !== kb[i]) return ka[i] - kb[i];
    }}
    return String(ka[5]).localeCompare(String(kb[5]));
  }}

  function getLiveScenariosMap(obj) {{
    const map = new Map();
    if (!obj || typeof obj !== "object") return map;
    const raw = pick(obj, ["scenarios", "results", "cases"]);
    if (Array.isArray(raw)) {{
      raw.forEach((r, i) => {{
        if (!r || typeof r !== "object") return;
        const k = String(pick(r, ["id", "name", "scenario"]) || `scenario_${{i}}`);
        map.set(k, r);
      }});
    }} else if (raw && typeof raw === "object") {{
      Object.entries(raw).forEach(([k, v]) => {{
        map.set(k, Object.assign({{ id: k, name: k }}, v && typeof v === "object" ? v : {{ p50_ms: v }}));
      }});
    }}
    return map;
  }}

  function getLiveScenarios(obj) {{
    return Array.from(getLiveScenariosMap(obj).values());
  }}

  function getLiveStat(obj, metric) {{
    if (!obj || typeof obj !== "object") return null;
    const s = obj.summary || {{}};
    const direct = metric === "p95"
      ? pick(s, ["p95_ms", "median_p95_ms"])
      : pick(s, ["p50_ms", "median_p50_ms", "median_ms"]);
    if (num(direct) !== null) return num(direct);
    const key = metric === "p95" ? ["p95_ms", "p95"] : ["p50_ms", "p50", "median_ms"];
    return median(getLiveScenarios(obj).map((r) => pick(r, key)));
  }}

  function getExportPreset(obj, presetKey) {{
    if (!obj || typeof obj !== "object") return {{}};
    if (obj.presets && typeof obj.presets === "object") {{
      if (presetKey) return obj.presets[presetKey] || null;
      return obj.presets.p1_fast_gold || Object.values(obj.presets)[0] || {{}};
    }}
    return presetKey ? null : obj;
  }}

  function getExportPhotos(obj, presetKey) {{
    const src = getExportPreset(obj, presetKey) || {{}};
    const list = pick(src, ["photos", "items", "results", "files"]);
    return Array.isArray(list) ? list : [];
  }}

  function getExportAvgS(obj, presetKey) {{
    const src = getExportPreset(obj, presetKey);
    if (!src) return null;
    const s = src.summary || src;
    const direct = pick(s, ["mean_s", "avg_s_per_photo", "mean_wall_s", "s_per_photo"]);
    if (num(direct) !== null) return num(direct);
    return mean(getExportPhotos(obj, presetKey).map((p) => pick(p, ["wall_s", "elapsed_s", "duration_s", "total_s"])));
  }}

  function getExportPpm(obj, presetKey) {{
    const src = getExportPreset(obj, presetKey);
    if (!src) return null;
    const s = src.summary || src;
    const direct = pick(s, ["photos_per_min", "throughput_ppm", "ppm"]);
    if (num(direct) !== null) return num(direct);
    const avg = getExportAvgS(obj, presetKey);
    return avg && avg > 0 ? 60.0 / avg : null;
  }}

  function getStageTotals(obj, presetKey) {{
    const stageKeys = ["decode", "analyze", "roi_quality", "denoise", "tone_color", "optics", "film_sim", "final_crop", "encode"];
    if (!obj || typeof obj !== "object") return null;
    const src = getExportPreset(obj, presetKey) || obj;
    const summaryStages = pick(src.summary || {{}}, ["stage_ms", "stages", "stage_breakdown"]);
    if (summaryStages && typeof summaryStages === "object") {{
      const out = {{}};
      for (const k of stageKeys) {{
        const v = num(pick(summaryStages, [k, k + "_ms", k + "_s"]));
        if (v !== null) out[k] = v;
      }}
      if (Object.keys(out).length) return out;
    }}
    const photos = getExportPhotos(obj, presetKey);
    if (!photos.length) return null;
    const sums = {{}};
    const counts = {{}};
    for (const p of photos) {{
      const st = pick(p, ["stage_ms", "stages", "stage_s", "timings", "breakdown"]);
      if (!st || typeof st !== "object") continue;
      for (const k of stageKeys) {{
        const v = num(pick(st, [k, k + "_ms", k + "_s"]));
        if (v !== null) {{
          sums[k] = (sums[k] || 0) + v;
          counts[k] = (counts[k] || 0) + 1;
        }}
      }}
    }}
    const out = {{}};
    for (const k of stageKeys) {{
      if (counts[k]) out[k] = sums[k] / counts[k];
    }}
    return Object.keys(out).length ? out : null;
  }}

  /* ---------------- Fidelity Normalization ---------------- */
  function extractItemPsnr(item) {{
    if (!item || typeof item !== "object") return null;
    return num(
      pick(item, ["psnr_rgb_db", "psnr_db", "psnr"]) ??
      pick(item.metrics && item.metrics.tier1_srgb, ["psnr_rgb_db", "psnr_y_db"]) ??
      pick(item.metrics, ["psnr_rgb_db", "psnr_db"])
    );
  }}

  function extractItemDe00P95(item) {{
    if (!item || typeof item !== "object") return null;
    const direct = pick(item, ["de00_p95", "delta_e00_p95"]);
    if (num(direct) !== null) return num(direct);
    const t2 = item.metrics && item.metrics.tier2_color;
    if (t2 && t2.de00) return num(pick(t2.de00, ["p95", "median", "mean"]));
    return statVal(pick(item, ["de00", "delta_e00"]), "p95");
  }}

  function extractItemOklabP95(item) {{
    if (!item || typeof item !== "object") return null;
    const t2 = item.metrics && item.metrics.tier2_color;
    if (t2 && t2.oklab_de) return num(pick(t2.oklab_de, ["p95", "median", "mean"]));
    return statVal(pick(item, ["oklab_de"]), "p95");
  }}

  function getFidelityNormalized(f) {{
    if (!f || typeof f !== "object") return null;
    const rawModes = f.modes && typeof f.modes === "object" ? f.modes : {{}};
    const modeAItems = Array.isArray(f.mode_a_gpu_vs_cpu)
      ? f.mode_a_gpu_vs_cpu
      : (rawModes.gpu_vs_cpu && Array.isArray(rawModes.gpu_vs_cpu.items) ? rawModes.gpu_vs_cpu.items : []);
    const modeBItems = Array.isArray(f.mode_b_rcd_vs_libraw)
      ? f.mode_b_rcd_vs_libraw
      : (rawModes.rcd_vs_libraw && Array.isArray(rawModes.rcd_vs_libraw.items) ? rawModes.rcd_vs_libraw.items : []);
    const modeASum = (f.mode_a_summary && typeof f.mode_a_summary === "object")
      ? f.mode_a_summary
      : ((rawModes.gpu_vs_cpu && rawModes.gpu_vs_cpu.summary) || {{}});
    const modeBSum = (f.mode_b_summary && typeof f.mode_b_summary === "object")
      ? f.mode_b_summary
      : ((rawModes.rcd_vs_libraw && rawModes.rcd_vs_libraw.summary) || {{}});
    const modeBRcdSum = (f.mode_b_summary_rcd_only && typeof f.mode_b_summary_rcd_only === "object")
      ? f.mode_b_summary_rcd_only
      : null;
    const modeAStrata = f.mode_a_by_stratum || (rawModes.gpu_vs_cpu && rawModes.gpu_vs_cpu.strata) || f.strata || {{}};
    const modeBStrata = f.mode_b_by_stratum || (rawModes.rcd_vs_libraw && rawModes.rcd_vs_libraw.strata) || {{}};
    const modeC = f.mode_c_roundtrip || (rawModes.format_roundtrip && (rawModes.format_roundtrip.summary || rawModes.format_roundtrip)) || null;
    const verdict = (() => {{
      const s = pick(f, ["overall_status", "status", "verdict"]) || pick(f.summary || {{}}, ["overall_status", "status", "verdict"]);
      if (typeof s === "string" && s.trim()) return s.toUpperCase();
      if (f.exit_code === 0) return "PASS";
      if (f.exit_code === 2) return "WARN";
      if (f.exit_code === 1) return "FAIL";
      return "UNKNOWN";
    }})();
    const synTargets = Array.isArray(f.synthetic_targets)
      ? f.synthetic_targets
      : (f.synthetic && f.synthetic.targets && typeof f.synthetic.targets === "object"
        ? Object.entries(f.synthetic.targets).map(([k, v]) => {{
            const san = (v && v.sanity) || {{}};
            const det = (v && v.detectors) || {{}};
            const ndet = (v && v.noisy_detectors) || {{}};
            const hasNan = (num(san.nan_count) || 0) > 0 || (num(san.inf_count) || 0) > 0;
            return {{
              target: k,
              metric: ndet.pdaf_fpn
                ? `row_fpn=${{fmt(ndet.pdaf_fpn.row_fpn_ratio, 2)}}`
                : (det.tile_seams ? `seam=${{fmt(det.tile_seams.seam_ratio, 3)}}` : (det.mazing ? `nyquist=${{fmt(det.mazing.nyquist_mid_ratio, 4)}}` : "sanity")),
              value: (v && v.noisy_pair && v.noisy_pair.tier1_srgb)
                ? num(v.noisy_pair.tier1_srgb.psnr_rgb_db)
                : (det.mazing ? num(det.mazing.nyquist_mid_ratio) : null),
              threshold: hasNan ? "NaN/Inf>0" : "NaN=0",
              status: hasNan ? "FAIL" : "PASS",
            }};
          }})
        : []);
    return {{
      verdict,
      exitCode: f.exit_code,
      modeAItems,
      modeBItems,
      modeASum,
      modeBSum,
      modeBRcdSum,
      modeAStrata,
      modeBStrata,
      modeC,
      synTargets,
      wgpu: f.wgpu || {{}},
      gate: f.baseline_comparison || f.regression_gate || f.vs_baseline || f.wilcoxon || f.stats || {{}},
      optionalMetrics: f.optional_metrics || {{}},
      tier3Installed: Array.isArray(f.tier3_installed)
        ? f.tier3_installed
        : Object.entries(f.optional_metrics || {{}}).filter(([, v]) => Boolean(v)).map(([k]) => k),
      worstPatches: Array.isArray(f.worst_patches) ? f.worst_patches.filter((p) => p && (p.a_b64 || p.b_b64)) : [],
    }};
  }}

  /* ---------------- Reusable SVG Charts ---------------- */
  function renderGroupedHorizBars(items, defaultUnit, emptyMsg, higherIsBetter = false) {{
    if (!items.length) return `<div class="empty">${{esc(emptyMsg)}}</div>`;
    const maxVal = Math.max(...items.flatMap((d) => [num(d.cpu) || 0, num(d.gpu) || 0]), 1e-6);
    const labelW = 215;
    const barMaxW = 360;
    const rightW = 115;
    const rowH = 34;
    const topPad = 10;
    const width = labelW + barMaxW + rightW;
    const height = topPad + items.length * rowH + 10;

    let body = "";
    items.forEach((d, idx) => {{
      const y = topPad + idx * rowH;
      const u = d.unit !== undefined ? d.unit : defaultUnit;
      const prec = d.digits !== undefined ? d.digits : 1;
      const cVal = num(d.cpu);
      const gVal = num(d.gpu);
      const cw = cVal !== null ? Math.max(2, (cVal / maxVal) * barMaxW) : 0;
      const gw = gVal !== null ? Math.max(2, (gVal / maxVal) * barMaxW) : 0;
      const hib = d.higherIsBetter !== undefined ? d.higherIsBetter : higherIsBetter;
      const sp = (cVal !== null && gVal !== null && cVal > 0 && gVal > 0)
        ? (hib ? gVal / cVal : cVal / gVal)
        : null;
      const lbl = String(d.label || "");
      body += `<line x1="${{labelW}}" y1="${{y + rowH - 3}}" x2="${{labelW + barMaxW}}" y2="${{y + rowH - 3}}" stroke="${{COLORS.grid}}" stroke-width="0.7" />`;
      body += `<text x="${{labelW - 8}}" y="${{y + 18}}" fill="${{COLORS.text}}" font-size="10.5" font-family="var(--mono)" text-anchor="end">${{esc(lbl.length > 29 ? lbl.slice(0, 28) + "…" : lbl)}}<title>${{esc(lbl)}}</title></text>`;
      if (cVal !== null) {{
        body += `<rect x="${{labelW}}" y="${{y + 3}}" width="${{cw.toFixed(1)}}" height="10" rx="3" fill="${{COLORS.cpu}}" />`;
        body += `<text x="${{(labelW + cw + 5).toFixed(1)}}" y="${{y + 11}}" fill="${{COLORS.cpu}}" font-size="9.5" font-family="var(--mono)">${{fmt(cVal, prec, u)}}</text>`;
      }} else {{
        body += `<text x="${{labelW + 4}}" y="${{y + 11}}" fill="${{COLORS.muted}}" font-size="9" font-family="var(--mono)">CPU N/A</text>`;
      }}
      if (gVal !== null) {{
        body += `<rect x="${{labelW}}" y="${{y + 16}}" width="${{gw.toFixed(1)}}" height="10" rx="3" fill="${{COLORS.gpu}}" />`;
        body += `<text x="${{(labelW + gw + 5).toFixed(1)}}" y="${{y + 24}}" fill="${{COLORS.gpu}}" font-size="9.5" font-family="var(--mono)">${{fmt(gVal, prec, u)}}</text>`;
      }} else {{
        body += `<text x="${{labelW + 4}}" y="${{y + 24}}" fill="${{COLORS.muted}}" font-size="9" font-family="var(--mono)">GPU N/A</text>`;
      }}
      if (sp !== null) {{
        const spCol = sp >= 1.5 ? COLORS.gpu : sp >= 1.0 ? COLORS.emerald : COLORS.coral;
        body += `<text x="${{width - 6}}" y="${{y + 18}}" fill="${{spCol}}" font-size="10.5" font-weight="700" font-family="var(--mono)" text-anchor="end">${{sp.toFixed(2)}}x</text>`;
      }} else {{
        body += `<text x="${{width - 6}}" y="${{y + 18}}" fill="${{COLORS.muted}}" font-size="9.5" font-family="var(--mono)" text-anchor="end">N/A</text>`;
      }}
    }});

    return `<div class="legend"><span><i style="background:${{COLORS.cpu}}"></i>CPU</span><span><i style="background:${{COLORS.gpu}}"></i>GPU (wgpu)</span></div>
      <svg class="chart" viewBox="0 0 ${{width}} ${{height}}" role="img" aria-label="CPU vs GPU comparison">${{body}}</svg>`;
  }}

  function renderPerPhotoBarChart(items, valueKey, color, unit, opts = {{}}) {{
    const rows = items
      .map((it) => ({{ label: String(pick(it, ["id", "model", "name"]) || "?"), preset: it.preset || "", val: num(it[valueKey]), item: it }}))
      .filter((r) => r.val !== null);
    if (!rows.length) return `<div class="empty">${{esc(opts.emptyMsg || "No per-photo fidelity metrics recorded.")}}</div>`;
    const maxVal = Math.max(...rows.map((r) => r.val), opts.minMax || 1e-6) * 1.1;
    const labelW = 190;
    const barMaxW = 310;
    const rightW = 120;
    const rowH = 22;
    const topPad = 8;
    const width = labelW + barMaxW + rightW;
    const height = topPad + rows.length * rowH + 10;

    let body = "";
    if (opts.threshold !== undefined && opts.threshold !== null && opts.threshold <= maxVal) {{
      const tx = labelW + (opts.threshold / maxVal) * barMaxW;
      body += `<line x1="${{tx.toFixed(1)}}" y1="${{topPad}}" x2="${{tx.toFixed(1)}}" y2="${{height - 6}}" stroke="${{COLORS.amber}}" stroke-dasharray="4 3" stroke-width="1" />`;
    }}
    rows.forEach((r, i) => {{
      const y = topPad + i * rowH;
      const bw = Math.max(2, (r.val / maxVal) * barMaxW);
      const isFallback = r.item.used_gpu_demosaic === false || r.item.fallback_parity_check === true || (num(r.item.linear_psnr_db) !== null && num(r.item.linear_psnr_db) >= 119);
      const fill = opts.colorFn ? opts.colorFn(r.val, isFallback) : (isFallback ? COLORS.cpu : color);
      const shortLbl = r.label.replace(/_(dng|nef|arw|cr3|cr2|raf|orf|jpg|jpeg)$/i, "").slice(0, 22);
      const tag = isFallback ? " FB" : (r.item.used_gpu_demosaic === true ? " GPU" : "");
      const presetTag = r.preset && r.preset !== "neutral" && r.preset !== "rcd_vs_libraw" ? ` [${{r.preset.slice(0, 6)}}]` : "";
      body += `<text x="${{labelW - 8}}" y="${{y + 14}}" fill="${{COLORS.text}}" font-size="9.5" font-family="var(--mono)" text-anchor="end">${{esc(shortLbl + presetTag)}}<title>${{esc(r.label)}} (${{esc(r.preset)}})</title></text>`;
      body += `<rect x="${{labelW}}" y="${{y + 4}}" width="${{bw.toFixed(1)}}" height="13" rx="3" fill="${{fill}}"><title>${{esc(r.label)}}: ${{r.val.toFixed(opts.digits ?? 2)}}${{unit}}${{tag ? " (" + tag.trim() + ")" : ""}}</title></rect>`;
      body += `<text x="${{(labelW + bw + 5).toFixed(1)}}" y="${{y + 14}}" fill="${{fill}}" font-size="9.5" font-family="var(--mono)">${{r.val.toFixed(opts.digits ?? 2)}}${{unit}}</text>`;
      if (tag) {{
        body += `<text x="${{width - 6}}" y="${{y + 14}}" fill="${{isFallback ? COLORS.cpu : COLORS.gpu}}" font-size="8.5" font-weight="700" font-family="var(--mono)" text-anchor="end">${{tag.trim()}}</text>`;
      }}
    }});
    return `<svg class="chart" viewBox="0 0 ${{width}} ${{height}}">${{body}}</svg>`;
  }}

  function renderStackedStageBars(cpuStages, gpuStages) {{
    const rows = [];
    if (cpuStages) rows.push({{ name: "CPU", stages: cpuStages }});
    if (gpuStages) rows.push({{ name: "GPU (wgpu)", stages: gpuStages }});
    if (!rows.length) return '<div class="empty">No per-stage export breakdown recorded in this run.</div>';

    const keys = ["decode", "analyze", "roi_quality", "denoise", "tone_color", "optics", "film_sim", "final_crop", "encode"]
      .filter((k) => rows.some((r) => (num(r.stages[k]) || 0) > 0));
    if (!keys.length) return '<div class="empty">No positive per-stage durations recorded.</div>';
    const totals = rows.map((r) => keys.reduce((a, k) => a + (num(r.stages[k]) || 0), 0));
    const maxTotal = Math.max(...totals, 1e-6);
    const width = 820, labelW = 110, barW = 590, height = rows.length * 46 + 24;

    let body = "";
    rows.forEach((r, i) => {{
      const y = 12 + i * 46;
      let x = labelW;
      const total = totals[i];
      body += `<text x="${{labelW - 12}}" y="${{y + 20}}" fill="${{COLORS.text}}" font-size="12" font-weight="600" text-anchor="end">${{esc(r.name)}}</text>`;
      keys.forEach((k, ki) => {{
        const v = num(r.stages[k]) || 0;
        if (v <= 0) return;
        const w = (v / maxTotal) * barW;
        body += `<rect x="${{x.toFixed(1)}}" y="${{y + 4}}" width="${{Math.max(1.5, w).toFixed(1)}}" height="24" fill="${{COLORS.stages[ki % COLORS.stages.length]}}" stroke="#0a0e13" stroke-width="0.6"><title>${{esc(k)}}: ${{v.toFixed(1)}} ms</title></rect>`;
        x += w;
      }});
      body += `<text x="${{(labelW + (total / maxTotal) * barW + 8).toFixed(1)}}" y="${{y + 20}}" fill="${{COLORS.muted}}" font-size="11" font-family="var(--mono)">${{(total / 1000).toFixed(2)}} s</text>`;
    }});

    const legend = keys.map((k, i) => `<span><i style="background:${{COLORS.stages[i % COLORS.stages.length]}}"></i>${{esc(k)}}</span>`).join("");
    return `<div class="legend">${{legend}}</div><svg class="chart" viewBox="0 0 ${{width}} ${{height}}">${{body}}</svg>`;
  }}

  /* ---------------- History Graph Builders (Shared Overview + History Tab) ---------------- */
  function getSortedVersions() {{
    const activeVer = RUN.meta && RUN.meta.version ? String(RUN.meta.version) : null;
    const set = new Set(HISTORY.map((r) => String(r.version || "unknown")));
    if (activeVer) set.add(activeVer);
    return Array.from(set).sort(compareVersions);
  }}

  function getDefaultHistoryVersion() {{
    const versions = getSortedVersions();
    const activeVer = RUN.meta && RUN.meta.version ? String(RUN.meta.version) : null;
    if (activeVer && versions.includes(activeVer)) return activeVer;
    return versions.length ? versions[versions.length - 1] : "unknown";
  }}

  function getRunsForVersion(version) {{
    return HISTORY
      .filter((r) => String(r.version || "unknown") === String(version))
      .slice()
      .sort((a, b) => String(a.timestamp_utc || a.run_id || "").localeCompare(String(b.timestamp_utc || b.run_id || "")));
  }}

  function getLatestRunPerVersion() {{
    const byVer = new Map();
    for (const r of HISTORY) {{
      const v = String(r.version || "unknown");
      const cur = byVer.get(v);
      const ts = String(r.timestamp_utc || r.run_id || "");
      const curTs = cur ? String(cur.timestamp_utc || cur.run_id || "") : "";
      if (!cur || ts > curTs) byVer.set(v, r);
    }}
    return Array.from(byVer.entries())
      .sort((a, b) => compareVersions(a[0], b[0]))
      .map(([, row]) => row);
  }}

  function renderMultiSeriesLineChart(rows, series, opts = {{}}) {{
    const activeSeries = series.filter((s) => rows.some((r) => num(r[s.field]) !== null));
    if (!rows.length || !activeSeries.length) {{
      return `<div class="empty">${{esc(opts.emptyMsg || "No data recorded for this metric yet.")}}</div>`;
    }}
    const w = opts.width || 620;
    const h = opts.height || 185;
    const padL = 48, padR = 18, padT = 16, padB = 38;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const allVals = rows.flatMap((r) => activeSeries.map((s) => num(r[s.field])).filter((v) => v !== null));
    const rawMax = Math.max(...allVals, opts.minMax || 1);
    const maxV = rawMax * 1.15;
    const minV = opts.zeroBase === false ? Math.max(0, Math.min(...allVals) * 0.9) : 0;
    const span = Math.max(maxV - minV, 1e-6);

    const xOf = (i) => rows.length === 1 ? padL + plotW / 2 : padL + (i / (rows.length - 1)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minV) / span) * plotH;

    let grid = "";
    for (let t = 0; t <= 3; t++) {{
      const val = minV + (span / 3) * t;
      const y = yOf(val);
      grid += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{w - padR}}" y2="${{y.toFixed(1)}}" stroke="${{COLORS.grid}}" stroke-width="0.9" />`;
      grid += `<text x="${{padL - 6}}" y="${{(y + 3.5).toFixed(1)}}" fill="${{COLORS.muted}}" font-size="9" font-family="var(--mono)" text-anchor="end">${{val.toFixed(opts.digits ?? 1)}}</text>`;
    }}

    let lines = "";
    for (const s of activeSeries) {{
      const pts = rows.map((r, i) => num(r[s.field]) !== null ? [xOf(i), yOf(num(r[s.field])), r, num(r[s.field])] : null).filter(Boolean);
      if (pts.length > 1) {{
        lines += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2" points="${{pts.map((p) => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" ")}}" />`;
      }}
      pts.forEach((p) => {{
        const title = `${{opts.labelFn ? opts.labelFn(p[2]) : p[2].run_id}} · ${{s.label}}: ${{p[3].toFixed(s.digits ?? opts.digits ?? 2)}}${{s.unit || ""}}`;
        lines += `<circle cx="${{p[0].toFixed(1)}}" cy="${{p[1].toFixed(1)}}" r="3.8" fill="${{s.color}}" stroke="#0a0e13" stroke-width="1"><title>${{esc(title)}}</title></circle>`;
      }});
    }}

    let xLabels = "";
    const step = Math.max(1, Math.ceil(rows.length / 8));
    rows.forEach((r, i) => {{
      if (i % step !== 0 && i !== rows.length - 1) return;
      const lbl = opts.labelFn ? opts.labelFn(r) : String(r.run_id || "").slice(0, 10);
      xLabels += `<text x="${{xOf(i).toFixed(1)}}" y="${{h - 14}}" fill="${{COLORS.muted}}" font-size="9" font-family="var(--mono)" text-anchor="middle">${{esc(lbl)}}</text>`;
    }});

    const legend = activeSeries.map((s) => `<span><i style="background:${{s.color}}"></i>${{esc(s.label)}}</span>`).join("");
    return `<div class="legend">${{legend}}</div><svg class="chart" viewBox="0 0 ${{w}} ${{h}}">${{grid}}${{lines}}${{xLabels}}</svg>`;
  }}

  function renderVersionBarLineChart(rows, bars, lineField, opts = {{}}) {{
    if (!rows.length) return `<div class="empty">${{esc(opts.emptyMsg || "No versions found.")}}</div>`;
    const activeBars = bars.filter((b) => rows.some((r) => num(r[b.field]) !== null));
    if (!activeBars.length) return `<div class="empty">${{esc(opts.emptyMsg || "No version metrics available.")}}</div>`;
    const w = opts.width || 620;
    const h = opts.height || 195;
    const padL = 48, padR = 44, padT = 18, padB = 40;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const barVals = rows.flatMap((r) => activeBars.map((b) => num(r[b.field])).filter((v) => v !== null));
    const maxBar = Math.max(...barVals, 1) * 1.15;
    const yBar = (v) => padT + plotH - (v / maxBar) * plotH;

    let grid = "";
    for (let t = 0; t <= 3; t++) {{
      const val = (maxBar / 3) * t;
      const y = yBar(val);
      grid += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{w - padR}}" y2="${{y.toFixed(1)}}" stroke="${{COLORS.grid}}" stroke-width="0.9" />`;
      grid += `<text x="${{padL - 6}}" y="${{(y + 3.5).toFixed(1)}}" fill="${{COLORS.muted}}" font-size="9" font-family="var(--mono)" text-anchor="end">${{val.toFixed(opts.digits ?? 1)}}</text>`;
    }}

    const groupW = plotW / rows.length;
    const innerW = Math.min(groupW * 0.72, 92);
    const barW = Math.max(8, (innerW - (activeBars.length - 1) * 4) / activeBars.length);
    let body = "";
    const linePts = [];

    rows.forEach((r, i) => {{
      const cx = padL + groupW * i + groupW / 2;
      const startX = cx - (activeBars.length * barW + (activeBars.length - 1) * 4) / 2;
      activeBars.forEach((b, bi) => {{
        const v = num(r[b.field]);
        if (v === null) return;
        const x = startX + bi * (barW + 4);
        const y = yBar(v);
        const bh = Math.max(2, padT + plotH - y);
        body += `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="2.5" fill="${{b.color}}"><title>${{esc(r.version)}} · ${{esc(b.label)}}: ${{v.toFixed(b.digits ?? 2)}}${{b.unit || ""}}</title></rect>`;
      }});
      const hasPartial = Array.isArray(r.missing_suites) && r.missing_suites.length > 0;
      body += `<text x="${{cx.toFixed(1)}}" y="${{h - 14}}" fill="${{COLORS.text}}" font-size="9.5" font-family="var(--mono)" text-anchor="middle">${{esc(r.version)}}${{hasPartial ? "*" : ""}}</text>`;
      if (lineField && num(r[lineField]) !== null) linePts.push([cx, num(r[lineField]), r]);
    }});

    if (linePts.length) {{
      const maxL = Math.max(...linePts.map((p) => p[1]), 1) * 1.15;
      const yL = (v) => padT + plotH - (v / maxL) * plotH;
      if (linePts.length > 1) {{
        body += `<polyline fill="none" stroke="${{COLORS.emerald}}" stroke-width="2" stroke-dasharray="4 3" points="${{linePts.map((p) => `${{p[0].toFixed(1)}},${{yL(p[1]).toFixed(1)}}`).join(" ")}}" />`;
      }}
      linePts.forEach((p) => {{
        body += `<circle cx="${{p[0].toFixed(1)}}" cy="${{yL(p[1]).toFixed(1)}}" r="3.5" fill="${{COLORS.emerald}}"><title>${{esc(p[2].version)}} · ${{esc(opts.lineLabel || lineField)}}: ${{p[1].toFixed(2)}}${{opts.lineUnit || ""}}</title></circle>`;
      }});
      body += `<text x="${{w - padR + 4}}" y="${{padT + 8}}" fill="${{COLORS.emerald}}" font-size="8.5" font-family="var(--mono)">${{maxL.toFixed(1)}}${{opts.lineUnit || ""}}</text>`;
    }}

    const legend = activeBars.map((b) => `<span><i style="background:${{b.color}}"></i>${{esc(b.label)}}</span>`).join("")
      + (linePts.length ? `<span><i style="background:${{COLORS.emerald}}"></i>${{esc(opts.lineLabel || lineField)}}</span>` : "");
    return `<div class="legend">${{legend}}</div><svg class="chart" viewBox="0 0 ${{w}} ${{h}}">${{grid}}${{body}}</svg>`;
  }}

  function buildHistoryPanelsHtml(selectedVersion, compact = false) {{
    const versions = getSortedVersions();
    const verRuns = getRunsForVersion(selectedVersion);
    const latestPerVer = getLatestRunPerVersion();
    const partialNotes = latestPerVer
      .filter((r) => Array.isArray(r.missing_suites) && r.missing_suites.length > 0)
      .map((r) => `${{r.version}}*: missing ${{r.missing_suites.join(", ")}}`);

    const chH = compact ? 165 : 210;
    const chW = compact ? 600 : 640;
    const shortRunLbl = (r) => {{
      const s = String(r.run_id || "");
      const m = s.match(/(\\d{{2}})(\\d{{2}})Z/);
      return m ? `${{m[1]}}:${{m[2]}}Z` : s.slice(-7);
    }};

    const perVerPerf = renderMultiSeriesLineChart(verRuns, [
      {{ field: "live_cpu_p50_ms", label: "Live CPU p50 ms", color: COLORS.cpu, unit: " ms" }},
      {{ field: "live_gpu_p50_ms", label: "Live GPU p50 ms", color: COLORS.gpu, unit: " ms" }},
      {{ field: "export_cpu_s", label: "CLI CPU s/photo", color: "#fbbf24", unit: " s", digits: 2 }},
      {{ field: "export_gpu_s", label: "CLI GPU s/photo", color: "#34d399", unit: " s", digits: 2 }},
      {{ field: "ui_gpu_s", label: "UI GPU s/photo", color: COLORS.violet, unit: " s", digits: 2 }}
    ], {{ width: chW, height: chH, digits: 1, labelFn: shortRunLbl, emptyMsg: `No perf runs recorded for ${{selectedVersion}}.` }});

    const perVerFid = renderMultiSeriesLineChart(verRuns, [
      {{ field: "fid_mode_a_psnr_median", label: "Mode A PSNR (dB)", color: COLORS.gpu, unit: " dB", digits: 2 }},
      {{ field: "fid_mode_b_psnr_median", label: "Mode B PSNR (dB)", color: COLORS.cpu, unit: " dB", digits: 2 }},
      {{ field: "fid_mode_a_de00_median", label: "Mode A ΔE00", color: COLORS.emerald, unit: "", digits: 3 }},
      {{ field: "fid_mode_b_de00_median", label: "Mode B ΔE00", color: COLORS.coral, unit: "", digits: 3 }}
    ], {{ width: chW, height: chH, digits: 1, labelFn: shortRunLbl, emptyMsg: `No fidelity runs recorded for ${{selectedVersion}}.` }});

    const verByVerPerf = renderVersionBarLineChart(latestPerVer, [
      {{ field: "live_cpu_p50_ms", label: "Live CPU p50 ms", color: COLORS.cpu, unit: " ms" }},
      {{ field: "live_gpu_p50_ms", label: "Live GPU p50 ms", color: COLORS.gpu, unit: " ms" }}
    ], "live_speedup", {{ width: chW, height: chH, digits: 0, lineLabel: "Speedup", lineUnit: "x", emptyMsg: "No version history yet." }});

    const verByVerFid = renderVersionBarLineChart(latestPerVer, [
      {{ field: "fid_mode_a_psnr_median", label: "Mode A PSNR (dB)", color: COLORS.gpu, unit: " dB" }},
      {{ field: "fid_mode_b_psnr_median", label: "Mode B PSNR (dB)", color: COLORS.cpu, unit: " dB" }}
    ], "export_speedup", {{ width: chW, height: chH, digits: 0, lineLabel: "Export Speedup", lineUnit: "x", emptyMsg: "No fidelity history yet." }});

    const selectId = compact ? "ov-hist-version" : "hist-version-select";
    return `
      <div class="grid-2">
        <div class="card">
          <h2>
            <span>Per-Version History (${{verRuns.length}} run${{verRuns.length === 1 ? "" : "s"}})</span>
            <select id="${{selectId}}" class="ctrl" data-ver-select="1">
              ${{versions.map((v) => `<option value="${{esc(v)}}" ${{v === selectedVersion ? "selected" : ""}}>${{esc(v)}}</option>`).join("")}}
            </select>
          </h2>
          <h3>CPU vs GPU Live &amp; Export (Chronological)</h3>
          ${{perVerPerf}}
          <h3 style="margin-top:10px;">Fidelity Mode A/B PSNR &amp; &Delta;E00</h3>
          ${{perVerFid}}
        </div>

        <div class="card">
          <h2>
            <span>Version-by-Version Comparison (${{latestPerVer.length}} version${{latestPerVer.length === 1 ? "" : "s"}})</span>
            <span class="badge neutral">latest run / version</span>
          </h2>
          <h3>Live Render CPU vs GPU (p50 ms) &amp; Speedup</h3>
          ${{verByVerPerf}}
          <h3 style="margin-top:10px;">Fidelity Mode A/B PSNR (dB) &amp; Export Speedup</h3>
          ${{verByVerFid}}
          ${{partialNotes.length ? `<div class="subtitle" style="margin-top:8px;">* Partial suites: ${{esc(partialNotes.join(" · "))}}</div>` : ""}}
        </div>
      </div>
    `;
  }}

  let selectedHistVersion = getDefaultHistoryVersion();

  function bindVersionSelectors() {{
    document.querySelectorAll("[data-ver-select]").forEach((sel) => {{
      sel.addEventListener("change", () => {{
        selectedHistVersion = sel.value;
        renderOverview();
        renderHistory();
      }});
    }});
  }}

  /* ---------------- Tab 1: Overview ---------------- */
  function renderOverview() {{
    const el = document.getElementById("tab-overview");
    const lCpu50 = getLiveStat(RUN.live_cpu, "p50");
    const lGpu50 = getLiveStat(RUN.live_wgpu, "p50");
    const lSp = fmtSpeedup(lCpu50, lGpu50);

    const eCpuP1S = getExportAvgS(RUN.export_cli_cpu, "p1_fast_gold") ?? getExportAvgS(RUN.export_cli_cpu);
    const eGpuP1S = getExportAvgS(RUN.export_cli_wgpu, "p1_fast_gold") ?? getExportAvgS(RUN.export_cli_wgpu);
    const eCpuP2S = getExportAvgS(RUN.export_cli_cpu, "p2_heavy_modern_nr");
    const eGpuP2S = getExportAvgS(RUN.export_cli_wgpu, "p2_heavy_modern_nr");
    const eCpuP1Ppm = getExportPpm(RUN.export_cli_cpu, "p1_fast_gold") ?? getExportPpm(RUN.export_cli_cpu);
    const eGpuP1Ppm = getExportPpm(RUN.export_cli_wgpu, "p1_fast_gold") ?? getExportPpm(RUN.export_cli_wgpu);
    const eSp = fmtSpeedup(eCpuP1S, eGpuP1S);

    const uiCpuS = getExportAvgS(RUN.export_ui_cpu);
    const uiGpuS = getExportAvgS(RUN.export_ui_wgpu);
    const uiCpuPpm = getExportPpm(RUN.export_ui_cpu);
    const uiGpuPpm = getExportPpm(RUN.export_ui_wgpu);
    const uiObj = RUN.export_ui_wgpu || RUN.export_ui_cpu;
    const uiHealth = pick(uiObj || {{}}, ["health", "ui_health"]) || uiObj || {{}};
    const uiStatus = uiObj ? (uiObj.ok === true ? "PASS" : (pick(uiHealth, ["status", "verdict"]) || "RECORDED")) : "MISSING";

    const fid = getFidelityNormalized(RUN.fidelity);
    const fidStatus = fid ? fid.verdict : "MISSING";
    const fidAPsnr = fid ? statVal(fid.modeASum.psnr_db, "median") : null;
    const fidBPsnr = fid ? statVal(fid.modeBSum.psnr_db, "median") : null;

    // Key Live Render scenarios
    const cpuLiveMap = getLiveScenariosMap(RUN.live_cpu);
    const gpuLiveMap = getLiveScenariosMap(RUN.live_wgpu);
    const keyLiveItems = KEY_LIVE_SCENARIOS.map((k) => {{
      const c = cpuLiveMap.get(k);
      const g = gpuLiveMap.get(k);
      return {{
        label: k,
        cpu: c ? pick(c, ["p50_ms", "p50", "median_ms"]) : null,
        gpu: g ? pick(g, ["p50_ms", "p50", "median_ms"]) : null,
        unit: " ms",
        digits: 1
      }};
    }});

    // Export throughput items
    const exportOverviewItems = [
      {{ label: "CLI p1 s/photo", cpu: eCpuP1S, gpu: eGpuP1S, unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "CLI p2 s/photo", cpu: eCpuP2S, gpu: eGpuP2S, unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "UI s/photo", cpu: uiCpuS, gpu: uiGpuS, unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "CLI p1 photos/min", cpu: eCpuP1Ppm, gpu: eGpuP1Ppm, unit: "/m", digits: 1, higherIsBetter: true }},
      {{ label: "UI photos/min", cpu: uiCpuPpm, gpu: uiGpuPpm, unit: "/m", digits: 1, higherIsBetter: true }}
    ];

    // Fidelity Overview data
    const modeARows = fid ? fid.modeAItems.map((it) => ({{
      ...it,
      _psnr: extractItemPsnr(it),
      _de00: extractItemDe00P95(it),
      _oklab: extractItemOklabP95(it),
    }})) : [];
    const modeBRows = fid ? fid.modeBItems.map((it) => ({{
      ...it,
      _psnr: extractItemPsnr(it),
      _de00: extractItemDe00P95(it),
      _oklab: extractItemOklabP95(it),
    }})) : [];
    const gpuDemosaicCount = fid ? fid.modeAItems.concat(fid.modeBItems).filter((x) => x && x.used_gpu_demosaic === true).length : 0;
    const fallbackCount = fid ? fid.modeAItems.concat(fid.modeBItems).filter((x) => x && (x.used_gpu_demosaic === false || x.fallback_parity_check === true || (num(x.linear_psnr_db) !== null && num(x.linear_psnr_db) >= 119))).length : 0;

    const synBadges = fid && fid.synTargets.length
      ? fid.synTargets.map((t) => `<span class="badge ${{t.status === "PASS" ? "pass" : "fail"}}">${{esc(t.target)}}: ${{esc(t.status)}}</span>`).join("")
      : '<span class="badge neutral">no synthetic targets</span>';

    el.innerHTML = `
      <div class="grid-4">
        <div class="kpi">
          <div class="label">GPU Speedup &middot; Live</div>
          <div class="value teal">${{lSp !== null ? lSp.toFixed(2) + "x" : "N/A"}}</div>
          <div class="sub mono">CPU ${{fmt(lCpu50, 1, " ms")}} vs GPU ${{fmt(lGpu50, 1, " ms")}} (p50)</div>
        </div>
        <div class="kpi">
          <div class="label">GPU Speedup &middot; Export CLI p1</div>
          <div class="value teal">${{eSp !== null ? eSp.toFixed(2) + "x" : "N/A"}}</div>
          <div class="sub mono">CPU ${{fmt(eCpuP1S, 2, " s")}} vs GPU ${{fmt(eGpuP1S, 2, " s")}} &middot; ${{fmt(eGpuP1Ppm, 1, "/min")}}</div>
        </div>
        <div class="kpi">
          <div class="label">UI Export &amp; Health</div>
          <div class="value amber">${{uiGpuPpm !== null ? uiGpuPpm.toFixed(1) + " /min" : (uiCpuPpm !== null ? uiCpuPpm.toFixed(1) + " /min" : "N/A")}}</div>
          <div class="sub">${{statusBadge(uiStatus)}} ${{uiObj === RUN.export_ui_wgpu ? "GPU UI" : uiObj === RUN.export_ui_cpu ? "CPU UI" : "No UI export"}}</div>
        </div>
        <div class="kpi">
          <div class="label">Fidelity Overall</div>
          <div class="value ${{fidStatus === "PASS" ? "emerald" : fidStatus === "FAIL" ? "coral" : "amber"}}">${{esc(fidStatus)}}</div>
          <div class="sub mono">Mode A ${{fmt(fidAPsnr, 1, " dB")}} &middot; Mode B ${{fmt(fidBPsnr, 1, " dB")}}</div>
        </div>
      </div>

      <div class="section-head">
        <h2>CPU vs GPU Performance</h2>
        <span class="subtitle">Side-by-side Live Render (p50 ms) &amp; Export Throughput (s/photo &amp; photos/min)</span>
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Key Live Render Scenarios <span class="badge neutral">lower is faster</span></h2>
          ${{renderGroupedHorizBars(keyLiveItems, " ms", "No live_cpu.json / live_wgpu.json data available.")}}
        </div>
        <div class="card">
          <h2>Export Throughput (CLI + UI) <span class="badge neutral">s/photo lower &middot; /min higher</span></h2>
          ${{renderGroupedHorizBars(exportOverviewItems, "", "No export_cli_*.json / export_ui_*.json data available.")}}
        </div>
      </div>

      <div class="section-head">
        <h2>Fidelity Summary &middot; Mode A (GPU vs CPU) &amp; Mode B (RCD vs LibRaw)</h2>
        <div class="controls">
          ${{fid ? `<span class="badge gpu">GPU demosaic: ${{gpuDemosaicCount}}</span>` : ""}}
          ${{fid ? `<span class="badge warn">LibRaw fallback: ${{fallbackCount}}</span>` : ""}}
          ${{fid && fid.wgpu ? statusBadge(fid.wgpu.available ? "WGPU OK" : "WGPU FALLBACK") : ""}}
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Mode A &middot; Per-Photo PSNR (dB) <span class="badge neutral">higher is better</span></h2>
          ${{renderPerPhotoBarChart(modeARows, "_psnr", COLORS.gpu, " dB", {{ digits: 1, minMax: 50, emptyMsg: "No Mode A fidelity items recorded." }})}}
        </div>
        <div class="card">
          <h2>Mode A &middot; Per-Photo &Delta;E00 p95 <span class="badge neutral">lower is better</span></h2>
          ${{renderPerPhotoBarChart(modeARows, "_de00", COLORS.emerald, "", {{ digits: 3, minMax: 1.5, threshold: 1.0, emptyMsg: "No Mode A ΔE00 data recorded.", colorFn: (v) => v <= 1.0 ? COLORS.emerald : (v <= 2.0 ? COLORS.amber : COLORS.coral) }})}}
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Mode B &middot; RCD vs LibRaw PSNR (dB) <span class="badge neutral">FB = LibRaw fallback</span></h2>
          ${{renderPerPhotoBarChart(modeBRows, "_psnr", COLORS.gpu, " dB", {{ digits: 1, minMax: 60, emptyMsg: "No Mode B fidelity items recorded." }})}}
        </div>
        <div class="card">
          <h2>Mode B &middot; &Delta;E00 p95 <span class="badge neutral">lower is better</span></h2>
          ${{renderPerPhotoBarChart(modeBRows, "_de00", COLORS.amber, "", {{ digits: 3, minMax: 2.0, threshold: 1.0, emptyMsg: "No Mode B ΔE00 data recorded.", colorFn: (v, fb) => fb ? COLORS.muted : (v <= 1.0 ? COLORS.emerald : (v <= 2.5 ? COLORS.amber : COLORS.coral)) }})}}
        </div>
      </div>
      <div class="card">
        <h2>Synthetic Targets &amp; Artifact Sanity</h2>
        <div class="chip-row">${{synBadges}}</div>
      </div>

      <div class="section-head">
        <h2>Benchmark History &middot; Per-Version &amp; Version-by-Version</h2>
        <span class="subtitle">${{HISTORY.length}} run${{HISTORY.length === 1 ? "" : "s"}} loaded across ${{getSortedVersions().length}} version${{getSortedVersions().length === 1 ? "" : "s"}}</span>
      </div>
      ${{buildHistoryPanelsHtml(selectedHistVersion, true)}}
    `;
    bindVersionSelectors();
  }}

  /* ---------------- Tab 2: Live Render ---------------- */
  let liveMetric = "p50";
  function renderLive() {{
    const el = document.getElementById("tab-live");
    const cpuList = getLiveScenarios(RUN.live_cpu);
    const gpuList = getLiveScenarios(RUN.live_wgpu);

    const byName = new Map();
    const keyOf = (r, i) => String(pick(r, ["id", "name", "scenario"]) || `scenario_${{i}}`);
    cpuList.forEach((r, i) => {{
      const k = keyOf(r, i);
      if (!byName.has(k)) byName.set(k, {{ id: k, cpu: null, gpu: null }});
      byName.get(k).cpu = r;
    }});
    gpuList.forEach((r, i) => {{
      const k = keyOf(r, i);
      if (!byName.has(k)) byName.set(k, {{ id: k, cpu: null, gpu: null }});
      byName.get(k).gpu = r;
    }});
    const merged = Array.from(byName.values());

    const chartItems = merged.map((m) => ({{
      label: String(pick(m.gpu || m.cpu, ["label", "name", "id", "scenario"]) || m.id),
      cpu: m.cpu ? pick(m.cpu, liveMetric === "p95" ? ["p95_ms", "p95"] : ["p50_ms", "p50", "median_ms"]) : null,
      gpu: m.gpu ? pick(m.gpu, liveMetric === "p95" ? ["p95_ms", "p95"] : ["p50_ms", "p50", "median_ms"]) : null
    }}));

    const scrubCpu = pick(RUN.live_cpu || {{}}, ["scrub_burst", "scrub"]) || null;
    const scrubGpu = pick(RUN.live_wgpu || {{}}, ["scrub_burst", "scrub"]) || null;
    const parityGpu = (RUN.live_wgpu && RUN.live_wgpu.parity_vs_cpu) || {{}};

    const rowsHtml = merged.map((m) => {{
      const ref = m.gpu || m.cpu || {{}};
      const c50 = m.cpu ? pick(m.cpu, ["p50_ms", "p50", "median_ms"]) : null;
      const g50 = m.gpu ? pick(m.gpu, ["p50_ms", "p50", "median_ms"]) : null;
      const c95 = m.cpu ? pick(m.cpu, ["p95_ms", "p95"]) : null;
      const g95 = m.gpu ? pick(m.gpu, ["p95_ms", "p95"]) : null;
      const sp = fmtSpeedup(c50, g50);
      const stages = pick(ref, ["stage_ms", "stages", "timings"]);
      const stageTxt = stages && typeof stages === "object"
        ? Object.entries(stages).map(([k, v]) => `${{k}}:${{fmt(v, 1)}}`).join(" ")
        : "N/A";
      const par = parityGpu[m.id] || {{}};
      const prePsnr = pick(par, ["pre_jpeg_psnr_db", "psnr_db"]) ?? pick(ref, ["pre_jpeg_psnr_db", "pre_jpeg_psnr", "parity_pre_jpeg_psnr"]);
      const jpgPsnr = pick(par, ["jpeg_psnr_db"]) ?? pick(ref, ["jpeg_psnr_db", "jpeg_psnr", "parity_jpeg_psnr"]);
      return `<tr>
        <td class="mono">${{esc(pick(ref, ["label", "name", "id", "scenario"]) || m.id)}}</td>
        <td>${{esc(pick(ref, ["notes", "category", "group", "stage"]) || "—")}}</td>
        <td class="num amber">${{fmt(c50, 2)}}</td>
        <td class="num teal">${{fmt(g50, 2)}}</td>
        <td class="num amber">${{fmt(c95, 2)}}</td>
        <td class="num teal">${{fmt(g95, 2)}}</td>
        <td class="num">${{speedupBadge(sp)}}</td>
        <td class="mono" style="color:var(--muted);">${{esc(stageTxt)}}</td>
        <td class="num">${{fmt(prePsnr, 1, " dB")}}</td>
        <td class="num">${{fmt(jpgPsnr, 1, " dB")}}</td>
      </tr>`;
    }}).join("");

    el.innerHTML = `
      <div class="grid-3">
        <div class="kpi">
          <div class="label">Live Scenarios</div>
          <div class="value">${{merged.length || "N/A"}}</div>
          <div class="sub">CPU: ${{cpuList.length}} &middot; GPU: ${{gpuList.length}}</div>
        </div>
        <div class="kpi">
          <div class="label">Scrub Burst FPS (CPU)</div>
          <div class="value amber">${{fmt(pick(scrubCpu, ["fps", "effective_fps"]), 1, " fps")}}</div>
          <div class="sub mono">frame p50: ${{fmt(pick(scrubCpu, ["frame_p50_ms", "p50_ms"]), 1, " ms")}} &middot; drops: ${{esc(pick(scrubCpu, ["dropped_frames", "drops"]) ?? "N/A")}}</div>
        </div>
        <div class="kpi">
          <div class="label">Scrub Burst FPS (GPU)</div>
          <div class="value teal">${{fmt(pick(scrubGpu, ["fps", "effective_fps"]), 1, " fps")}}</div>
          <div class="sub mono">frame p50: ${{fmt(pick(scrubGpu, ["frame_p50_ms", "p50_ms"]), 1, " ms")}} &middot; drops: ${{esc(pick(scrubGpu, ["dropped_frames", "drops"]) ?? "N/A")}}</div>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>Scenario Latency &middot; CPU vs GPU (${{liveMetric.toUpperCase()}} ms)</span>
          <span class="controls">
            <button class="btn ${{liveMetric === "p50" ? "active" : ""}}" data-live-metric="p50">p50 ms</button>
            <button class="btn ${{liveMetric === "p95" ? "active" : ""}}" data-live-metric="p95">p95 ms</button>
          </span>
        </h2>
        ${{renderGroupedHorizBars(chartItems, " ms", "No live_cpu.json or live_wgpu.json data available.")}}
      </div>

      <div class="card">
        <h2>Full Scenario Breakdown</h2>
        ${{merged.length ? `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Scenario</th><th>Notes</th>
                <th class="num">CPU p50 (ms)</th><th class="num">GPU p50 (ms)</th>
                <th class="num">CPU p95 (ms)</th><th class="num">GPU p95 (ms)</th>
                <th class="num">Speedup</th><th>Stage Breakdown</th>
                <th class="num">Pre-JPEG PSNR</th><th class="num">JPEG PSNR</th>
              </tr>
            </thead>
            <tbody>${{rowsHtml}}</tbody>
          </table>
        </div>` : '<div class="empty">No live scenario table available.</div>'}}
      </div>
    `;

    el.querySelectorAll("[data-live-metric]").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        liveMetric = btn.getAttribute("data-live-metric") || "p50";
        renderLive();
      }});
    }});
  }}

  /* ---------------- Tab 3: Export (CLI + UI) ---------------- */
  function renderExport() {{
    const el = document.getElementById("tab-export");
    const cCli = RUN.export_cli_cpu;
    const gCli = RUN.export_cli_wgpu;
    const cUi = RUN.export_ui_cpu;
    const gUi = RUN.export_ui_wgpu;

    const compItems = [
      {{ label: "CLI p1 avg s/photo", cpu: getExportAvgS(cCli, "p1_fast_gold") ?? getExportAvgS(cCli), gpu: getExportAvgS(gCli, "p1_fast_gold") ?? getExportAvgS(gCli), unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "CLI p2 avg s/photo", cpu: getExportAvgS(cCli, "p2_heavy_modern_nr"), gpu: getExportAvgS(gCli, "p2_heavy_modern_nr"), unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "CLI p1 photos/min", cpu: getExportPpm(cCli, "p1_fast_gold") ?? getExportPpm(cCli), gpu: getExportPpm(gCli, "p1_fast_gold") ?? getExportPpm(gCli), unit: "/m", digits: 1, higherIsBetter: true }},
      {{ label: "UI avg s/photo", cpu: getExportAvgS(cUi), gpu: getExportAvgS(gUi), unit: " s", digits: 2, higherIsBetter: false }},
      {{ label: "UI photos/min", cpu: getExportPpm(cUi), gpu: getExportPpm(gUi), unit: "/m", digits: 1, higherIsBetter: true }}
    ];

    const cpuPhotos = getExportPhotos(cCli, "p1_fast_gold").length ? getExportPhotos(cCli, "p1_fast_gold") : getExportPhotos(cCli);
    const gpuPhotos = getExportPhotos(gCli, "p1_fast_gold").length ? getExportPhotos(gCli, "p1_fast_gold") : getExportPhotos(gCli);
    const photoMap = new Map();
    const pKey = (p, i) => String(pick(p, ["id", "filename", "file", "name"]) || `photo_${{i}}`);
    cpuPhotos.forEach((p, i) => {{ const k = pKey(p, i); photoMap.set(k, {{ id: k, cpu: p, gpu: null }}); }});
    gpuPhotos.forEach((p, i) => {{ const k = pKey(p, i); const cur = photoMap.get(k) || {{ id: k, cpu: null, gpu: null }}; cur.gpu = p; photoMap.set(k, cur); }});
    const photos = Array.from(photoMap.values());

    const photoRows = photos.map((m) => {{
      const ref = m.gpu || m.cpu || {{}};
      const cS = m.cpu ? pick(m.cpu, ["wall_s", "elapsed_s", "duration_s", "total_s"]) : null;
      const gS = m.gpu ? pick(m.gpu, ["wall_s", "elapsed_s", "duration_s", "total_s"]) : null;
      return `<tr>
        <td class="mono">${{esc(pick(ref, ["id", "filename"]) || m.id)}}</td>
        <td>${{esc(pick(ref, ["brand"]) || "—")}}</td>
        <td>${{esc(pick(ref, ["model"]) || "—")}}</td>
        <td class="mono">${{esc(String(pick(ref, ["format"]) || "—").toUpperCase())}}</td>
        <td class="num">${{fmt(pick(ref, ["mp", "megapixels"]), 1)}}</td>
        <td class="num amber">${{fmt(cS, 2, " s")}}</td>
        <td class="num teal">${{fmt(gS, 2, " s")}}</td>
        <td class="num">${{speedupBadge(fmtSpeedup(cS, gS))}}</td>
        <td>${{boolBadge(pick(ref, ["exif_ok", "exif_preserved"]))}}</td>
        <td>${{boolBadge(pick(ref, ["tmp_clean", "temp_clean"]))}}</td>
      </tr>`;
    }}).join("");

    const uiActive = gUi || cUi || null;
    const uiHealth = uiActive ? (pick(uiActive, ["ui_health", "health"]) || uiActive) : {{}};
    const rss = pick(uiHealth, ["rss_mb", "rss"]) || {{}};
    const cancelTest = pick(uiHealth, ["cancel_test"]);
    const cancelOk = cancelTest && typeof cancelTest === "object" ? cancelTest.ok : pick(uiHealth, ["cancel_safe", "cancel_safety"]);
    const leftoverTmp = cancelTest && typeof cancelTest === "object" ? cancelTest.leftover_tmp : null;
    const parityRows = (uiActive && Array.isArray(pick(uiActive, ["cli_ui_parity", "parity"])))
      ? pick(uiActive, ["cli_ui_parity", "parity"])
      : [];

    el.innerHTML = `
      <div class="grid-2">
        <div class="card">
          <h2>Export Throughput &amp; Latency (CPU vs GPU)</h2>
          ${{renderGroupedHorizBars(compItems, "", "No export_cli_*.json or export_ui_*.json data available.")}}
        </div>
        <div class="card">
          <h2>Stacked Stage Breakdown (p1 avg per photo)</h2>
          ${{renderStackedStageBars(getStageTotals(cCli, "p1_fast_gold") || getStageTotals(cCli), getStageTotals(gCli, "p1_fast_gold") || getStageTotals(gCli))}}
        </div>
      </div>

      <div class="card">
        <h2>Suite 2B &middot; Electron/CDP UI Health ${{statusBadge(uiActive ? (uiActive.ok === true ? "PASS" : pick(uiHealth, ["status", "verdict"]) || "RECORDED") : "MISSING")}}</h2>
        <div class="kv-grid">
          <div class="kv"><div class="k">Broken Thumbs</div><div class="v">${{esc(pick(uiHealth, ["broken_thumbs", "broken_thumbnails"]) ?? "N/A")}}</div></div>
          <div class="kv"><div class="k">fgBusy Stuck</div><div class="v">${{boolBadge(pick(uiHealth, ["fg_busy_stuck", "fgBusy_stuck"]) === undefined ? undefined : !pick(uiHealth, ["fg_busy_stuck", "fgBusy_stuck"]), "NO", "STUCK")}}</div></div>
          <div class="kv"><div class="k">Max Longtask (ms)</div><div class="v">${{fmt(pick(uiHealth, ["max_longtask_ms", "max_long_task_ms"]), 1)}}</div></div>
          <div class="kv"><div class="k">SSE Monotonic</div><div class="v">${{boolBadge(pick(uiHealth, ["sse_monotonic"]), "OK", "ORDER ERR")}}</div></div>
          <div class="kv"><div class="k">Cancel Test</div><div class="v">${{boolBadge(cancelOk, "SAFE", "UNSAFE")}} ${{leftoverTmp !== null && leftoverTmp !== undefined ? `<span class="subtitle mono">tmp:${{esc(leftoverTmp)}}</span>` : ""}}</div></div>
          <div class="kv"><div class="k">RSS Before / Peak / After</div><div class="v" style="font-size:12px;">${{fmt(pick(rss, ["before", "before_mb"]), 0)}} / ${{fmt(pick(rss, ["peak", "peak_mb"]), 0)}} / ${{fmt(pick(rss, ["after", "after_mb"]), 0)}} MB</div></div>
        </div>
        ${{parityRows.length ? `
          <h3 style="margin-top:14px;">CLI &equiv; UI Parity</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Photo / Case</th><th class="num">PSNR (dB)</th><th class="num">Delta E00</th><th class="num">Byte Diff</th><th>Status</th></tr></thead>
              <tbody>${{parityRows.map((p) => `<tr>
                <td class="mono">${{esc(pick(p, ["id", "filename", "name"]) || "—")}}</td>
                <td class="num">${{fmt(pick(p, ["psnr_db", "psnr"]), 2)}}</td>
                <td class="num">${{fmt(pick(p, ["delta_e00", "de00"]), 3)}}</td>
                <td class="num">${{esc(pick(p, ["byte_diff", "size_diff_bytes"]) ?? "N/A")}}</td>
                <td>${{statusBadge(pick(p, ["status", "verdict"]) || (p.match ? "PASS" : "UNKNOWN"))}}</td>
              </tr>`).join("")}}</tbody>
            </table>
          </div>` : '<div class="subtitle" style="margin-top:12px;">No CLI &equiv; UI parity entries recorded in this run.</div>'}}
      </div>

      <div class="card">
        <h2>Per-Photo Export Table (Core + Ultra Cameras)</h2>
        ${{photos.length ? `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th><th>Brand</th><th>Model</th><th>Format</th>
                <th class="num">MP</th><th class="num">CPU wall_s</th><th class="num">GPU wall_s</th>
                <th class="num">Speedup</th><th>EXIF OK</th><th>tmp Clean</th>
              </tr>
            </thead>
            <tbody>${{photoRows}}</tbody>
          </table>
        </div>` : '<div class="empty">No per-photo export data recorded.</div>'}}
      </div>
    `;
  }}

  /* ---------------- Tab 4: Fidelity & Visual QA ---------------- */
  let qaPatchIdx = 0;
  let qaMode = "wipe";
  let qaGain = 4;
  let qaFlickerA = true;
  let qaPatches = [];
  let qaImgA = null;
  let qaImgB = null;

  function drawQaCanvas() {{
    const canvas = document.getElementById("qa-canvas");
    if (!canvas || !qaImgA || !qaImgB || (qaMode !== "bipolar" && qaMode !== "heatmap")) return;
    const w = Math.min(qaImgA.naturalWidth, qaImgB.naturalWidth);
    const h = Math.min(qaImgA.naturalHeight, qaImgB.naturalHeight);
    if (!w || !h) return;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const offA = document.createElement("canvas");
    const offB = document.createElement("canvas");
    offA.width = offB.width = w;
    offA.height = offB.height = h;
    const ctxA = offA.getContext("2d");
    const ctxB = offB.getContext("2d");
    ctxA.drawImage(qaImgA, 0, 0, w, h);
    ctxB.drawImage(qaImgB, 0, 0, w, h);
    const dA = ctxA.getImageData(0, 0, w, h).data;
    const dB = ctxB.getImageData(0, 0, w, h).data;
    const out = ctx.createImageData(w, h);
    const dst = out.data;

    for (let i = 0; i < dA.length; i += 4) {{
      const lumA = 0.2126 * dA[i] + 0.7152 * dA[i + 1] + 0.0722 * dA[i + 2];
      const lumB = 0.2126 * dB[i] + 0.7152 * dB[i + 1] + 0.0722 * dB[i + 2];
      if (qaMode === "bipolar") {{
        const diff = (lumB - lumA) * qaGain;
        dst[i] = diff > 0 ? Math.min(255, Math.round(diff * 1.15)) : 12;
        dst[i + 1] = 16;
        dst[i + 2] = diff < 0 ? Math.min(255, Math.round(-diff * 1.15)) : 18;
        dst[i + 3] = 255;
      }} else {{
        const dr = Math.abs(dB[i] - dA[i]);
        const dg = Math.abs(dB[i + 1] - dA[i + 1]);
        const db = Math.abs(dB[i + 2] - dA[i + 2]);
        const mag = Math.min(1, (((dr + dg + db) / 3) * qaGain) / 255);
        if (mag < 0.33) {{
          const t = mag / 0.33;
          dst[i] = Math.round(10 + t * 69);
          dst[i + 1] = Math.round(14 + t * 195);
          dst[i + 2] = Math.round(24 + t * 173);
        }} else if (mag < 0.66) {{
          const t = (mag - 0.33) / 0.33;
          dst[i] = Math.round(79 + t * 153);
          dst[i + 1] = Math.round(209 - t * 41);
          dst[i + 2] = Math.round(197 - t * 124);
        }} else {{
          const t = (mag - 0.66) / 0.34;
          dst[i] = Math.round(232 + t * 23);
          dst[i + 1] = Math.round(168 - t * 61);
          dst[i + 2] = Math.round(73 + t * 56);
        }}
        dst[i + 3] = 255;
      }}
    }}
    ctx.putImageData(out, 0, 0);
  }}

  function updateQaView() {{
    const wipeWrap = document.getElementById("qa-wipe-wrap");
    const wipeTop = document.getElementById("qa-wipe-top");
    const wipeLine = document.getElementById("qa-wipe-line");
    const slider = document.getElementById("qa-slider");
    const canvas = document.getElementById("qa-canvas");
    const pillL = document.getElementById("qa-pill-l");
    const pillR = document.getElementById("qa-pill-r");
    if (!wipeWrap || !canvas) return;

    const showWipe = qaMode === "wipe" || qaMode === "flicker";
    wipeWrap.style.display = showWipe ? "inline-block" : "none";
    canvas.style.display = showWipe ? "none" : "block";
    if (slider) slider.style.display = qaMode === "wipe" ? "block" : "none";

    if (qaMode === "wipe") {{
      const pct = slider ? Number(slider.value) : 50;
      if (wipeTop) wipeTop.style.width = pct + "%";
      if (wipeLine) {{ wipeLine.style.display = "block"; wipeLine.style.left = pct + "%"; }}
      if (pillL) pillL.textContent = "A (Ref)";
      if (pillR) {{ pillR.style.display = "block"; pillR.textContent = "B (Cand)"; }}
    }} else if (qaMode === "flicker") {{
      if (wipeTop) wipeTop.style.width = qaFlickerA ? "100%" : "0%";
      if (wipeLine) wipeLine.style.display = "none";
      if (pillL) pillL.textContent = qaFlickerA ? "FLICKER: A (Ref) [Space]" : "FLICKER: B (Cand) [Space]";
      if (pillR) pillR.style.display = "none";
    }} else {{
      if (pillL) pillL.textContent = `${{qaMode.toUpperCase()}} (${{qaGain}}x gain)`;
      if (pillR) pillR.style.display = "none";
      drawQaCanvas();
    }}
  }}

  function loadQaPatch(idx) {{
    if (!qaPatches.length) return;
    qaPatchIdx = Math.max(0, Math.min(qaPatches.length - 1, idx));
    const p = qaPatches[qaPatchIdx];
    const aUri = String(p.a_b64 || "").startsWith("data:") ? p.a_b64 : (p.a_b64 ? "data:image/png;base64," + p.a_b64 : "");
    const bUri = String(p.b_b64 || "").startsWith("data:") ? p.b_b64 : (p.b_b64 ? "data:image/png;base64," + p.b_b64 : "");

    const elA = document.getElementById("qa-img-a");
    const elB = document.getElementById("qa-img-b");
    const metaEl = document.getElementById("qa-patch-meta");
    if (elA && aUri) elA.src = aUri;
    if (elB && bUri) elB.src = bUri;
    if (metaEl) {{
      metaEl.textContent = `${{pick(p, ["id", "label", "photo", "name"]) || "patch"}} | mode=${{pick(p, ["mode"]) || "—"}} | preset=${{pick(p, ["preset"]) || "—"}} | score=${{fmt(pick(p, ["score", "value", "max_delta", "de00"]), 3)}}`;
    }}
    qaImgA = new Image();
    qaImgB = new Image();
    let loaded = 0;
    const onLoad = () => {{ loaded += 1; if (loaded === 2) updateQaView(); }};
    qaImgA.onload = onLoad;
    qaImgB.onload = onLoad;
    if (aUri) qaImgA.src = aUri;
    if (bUri) qaImgB.src = bUri;

    document.querySelectorAll("[data-qa-idx]").forEach((chip) => {{
      chip.classList.toggle("active", Number(chip.getAttribute("data-qa-idx")) === qaPatchIdx);
    }});
  }}

  function renderFidelityTable(items) {{
    if (!items.length) return '<div class="empty">No per-photo fidelity items recorded.</div>';
    return `<div class="table-wrap"><table>
      <thead>
        <tr>
          <th>ID</th><th>Model</th><th>Stratum</th><th>Preset</th>
          <th class="num">PSNR (dB)</th><th class="num">&Delta;E00 p95</th><th class="num">Oklab p95</th>
          <th class="num">CPU ms</th><th class="num">GPU ms</th><th>Demosaic</th><th>Status</th>
        </tr>
      </thead>
      <tbody>${{items.map((it) => `<tr>
        <td class="mono">${{esc(pick(it, ["id", "name"]) || "—")}}</td>
        <td>${{esc(it.model || "—")}}</td>
        <td class="mono">${{esc(it.stratum || "—")}}</td>
        <td class="mono">${{esc(it.preset || "—")}}</td>
        <td class="num">${{fmt(extractItemPsnr(it), 2)}}</td>
        <td class="num">${{fmt(extractItemDe00P95(it), 4)}}</td>
        <td class="num">${{fmt(extractItemOklabP95(it), 4)}}</td>
        <td class="num">${{fmt(it.cpu_ms, 1)}}</td>
        <td class="num">${{fmt(it.gpu_ms, 1)}}</td>
        <td>${{demosaicBadge(it)}}</td>
        <td>${{statusBadge(it.status || "OK")}}</td>
      </tr>`).join("")}}</tbody>
    </table></div>`;
  }}

  function renderFidelity() {{
    const el = document.getElementById("tab-fidelity");
    const fid = getFidelityNormalized(RUN.fidelity);
    if (!fid) {{
      el.innerHTML = '<div class="empty">No <span class="mono">fidelity.json</span> found for this run. Run Suite 3 to populate fidelity gates and the Visual QA Diff Inspector.</div>';
      return;
    }}

    const modeCSumVariants = fid.modeC && fid.modeC.variants && typeof fid.modeC.variants === "object"
      ? Object.entries(fid.modeC.variants)
      : [];

    const strata = Array.isArray(fid.modeAStrata)
      ? fid.modeAStrata
      : Object.entries(fid.modeAStrata || {{}}).map(([k, v]) => Object.assign({{ stratum: k }}, v));

    qaPatches = fid.worstPatches;

    el.innerHTML = `
      <div class="grid-3">
        <div class="kpi">
          <div class="label">Mode A &middot; GPU vs CPU</div>
          <div style="margin-bottom:6px;">${{statusBadge(fid.verdict)}}</div>
          <div class="sub mono">PSNR med: ${{fmt(statVal(fid.modeASum.psnr_db, "median"), 2, " dB")}} &middot; &Delta;E00 p95: ${{fmt(statVal(fid.modeASum.de00, "p95"), 3)}}</div>
        </div>
        <div class="kpi">
          <div class="label">Mode B &middot; RCD vs LibRaw</div>
          <div style="margin-bottom:6px;">${{statusBadge(fid.modeBSum.n_ok > 0 ? "PASS" : "MISSING")}}</div>
          <div class="sub mono">PSNR med: ${{fmt(statVal(fid.modeBSum.psnr_db, "median"), 2, " dB")}} &middot; &Delta;E00 p95: ${{fmt(statVal(fid.modeBSum.de00, "p95"), 3)}}</div>
          ${{fid.modeBRcdSum ? `<div class="sub mono">RCD-only PSNR: ${{fmt(statVal(fid.modeBRcdSum.psnr_db, "median"), 2, " dB")}}</div>` : ""}}
        </div>
        <div class="kpi">
          <div class="label">Mode C &middot; Format Roundtrip</div>
          <div style="margin-bottom:6px;">${{statusBadge(fid.modeC ? (fid.modeC.status || "PASS") : "MISSING")}}</div>
          <div class="sub mono">${{fid.modeC ? esc(fid.modeC.id || fid.modeC.model || "recorded") : "No roundtrip data"}} (${{modeCSumVariants.length}} variants)</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Per-Stratum Fidelity (Mode A)</h2>
          ${{strata.length ? `
          <div class="table-wrap"><table>
            <thead><tr><th>Stratum</th><th class="num">N</th><th class="num">&Delta;E00 med</th><th class="num">PSNR med (dB)</th><th class="num">Oklab med</th><th>Status</th></tr></thead>
            <tbody>${{strata.map((s) => `<tr>
              <td class="mono">${{esc(pick(s, ["stratum", "name", "id"]) || "—")}}</td>
              <td class="num">${{esc(pick(s, ["count", "n", "n_ok", "n_total"]) ?? "N/A")}}</td>
              <td class="num">${{fmt(statVal(pick(s, ["de00", "delta_e00"]), "median"), 4)}}</td>
              <td class="num">${{fmt(statVal(pick(s, ["psnr_db", "psnr"]), "median"), 2)}}</td>
              <td class="num">${{fmt(statVal(pick(s, ["oklab_de"]), "median"), 4)}}</td>
              <td>${{statusBadge(pick(s, ["status", "verdict"]) || (s.n_ok > 0 ? "PASS" : "MISSING"))}}</td>
            </tr>`).join("")}}</tbody>
          </table></div>` : '<div class="empty">No stratum breakdown recorded.</div>'}}
        </div>

        <div class="card">
          <h2>Optional OSI Metrics &amp; Regression Gate</h2>
          <div class="kv-grid" style="margin-bottom:10px;">
            <div class="kv"><div class="k">WGPU Available</div><div class="v">${{boolBadge(fid.wgpu && typeof fid.wgpu.available === "boolean" ? fid.wgpu.available : undefined, "YES", "NO")}}</div></div>
            <div class="kv"><div class="k">Tier 3 Installed</div><div class="v">${{fid.tier3Installed.length ? fid.tier3Installed.map((t) => `<span class="badge gpu">${{esc(t)}}</span>`).join(" ") : '<span class="badge neutral">not installed</span>'}}</div></div>
          </div>
          <h3>Paired Wilcoxon &amp; Bootstrap 95% CI</h3>
          <div class="kv-grid">
            <div class="kv"><div class="k">Gate Verdict</div><div class="v">${{statusBadge(pick(fid.gate, ["status", "verdict"]) || "MISSING")}}</div></div>
            <div class="kv"><div class="k">p-value</div><div class="v">${{fmt(pick(fid.gate, ["p_value", "wilcoxon_p"]), 4)}}</div></div>
            <div class="kv"><div class="k">Median &Delta;</div><div class="v">${{fmt(pick(fid.gate, ["median_diff", "delta_median"]), 4)}}</div></div>
            <div class="kv"><div class="k">95% CI</div><div class="v" style="font-size:12px;">${{Array.isArray(fid.gate.ci_95) ? `[${{fmt(fid.gate.ci_95[0], 3)}}, ${{fmt(fid.gate.ci_95[1], 3)}}]` : "N/A"}}</div></div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Mode A &middot; Per-Photo GPU vs CPU (${{fid.modeAItems.length}})</h2>
        ${{renderFidelityTable(fid.modeAItems)}}
      </div>

      <div class="card">
        <h2>Mode B &middot; Per-Photo RCD vs LibRaw (${{fid.modeBItems.length}})</h2>
        ${{renderFidelityTable(fid.modeBItems)}}
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Mode C &middot; Format Roundtrip Variants</h2>
          ${{modeCSumVariants.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Variant</th><th class="num">Size (MB)</th><th class="num">Ratio vs PNG</th><th class="num">PSNR (dB)</th><th class="num">&Delta;E00 p95</th></tr></thead>
            <tbody>${{modeCSumVariants.map(([k, v]) => `<tr>
              <td class="mono">${{esc(k)}}</td>
              <td class="num">${{num(v.bytes) !== null ? (num(v.bytes) / 1048576).toFixed(2) : "N/A"}}</td>
              <td class="num">${{fmt(v.ratio_vs_png, 3)}}</td>
              <td class="num">${{fmt(extractItemPsnr(v), 2)}}</td>
              <td class="num">${{fmt(extractItemDe00P95(v), 4)}}</td>
            </tr>`).join("")}}</tbody>
          </table></div>` : '<div class="empty">No Mode C roundtrip variants recorded.</div>'}}
        </div>

        <div class="card">
          <h2>Synthetic Targets</h2>
          ${{fid.synTargets.length ? `
          <div class="table-wrap"><table>
            <thead><tr><th>Target</th><th>Detector / Metric</th><th class="num">Measured</th><th class="num">Threshold</th><th>Status</th></tr></thead>
            <tbody>${{fid.synTargets.map((t) => `<tr>
              <td class="mono">${{esc(pick(t, ["target", "name", "id"]) || "—")}}</td>
              <td>${{esc(pick(t, ["metric", "detector"]) || "—")}}</td>
              <td class="num">${{fmt(pick(t, ["value", "measured"]), 4)}}</td>
              <td class="num">${{esc(pick(t, ["threshold", "limit"]) ?? "N/A")}}</td>
              <td>${{statusBadge(pick(t, ["status", "verdict"]))}}</td>
            </tr>`).join("")}}</tbody>
          </table></div>` : '<div class="empty">No synthetic target entries recorded.</div>'}}
        </div>
      </div>

      <div class="card">
        <h2>Interactive Visual QA Diff Inspector <span class="badge neutral">Spacebar = Flicker A/B</span></h2>
        ${{qaPatches.length ? `
          <div class="qa-chips">${{qaPatches.map((p, i) => `<button class="btn ${{i === 0 ? "active" : ""}}" data-qa-idx="${{i}}">#${{i + 1}} ${{esc(pick(p, ["id", "label", "photo"]) || "patch")}}</button>`).join("")}}</div>
          <div class="qa-toolbar">
            <div class="controls">
              <button class="btn active" data-qa-mode="wipe">Split Wipe</button>
              <button class="btn" data-qa-mode="flicker">Flicker A/B</button>
              <button class="btn" data-qa-mode="bipolar">Bipolar Diff</button>
              <button class="btn" data-qa-mode="heatmap">Heatmap</button>
            </div>
            <div class="controls">
              <span class="subtitle">Diff Gain:</span>
              ${{[2, 4, 8, 16].map((g) => `<button class="btn teal ${{g === 4 ? "active" : ""}}" data-qa-gain="${{g}}">${{g}}&times;</button>`).join("")}}
            </div>
          </div>
          <div id="qa-patch-meta" class="subtitle mono" style="margin-bottom:8px;"></div>
          <div class="qa-stage">
            <div id="qa-wipe-wrap" class="qa-wipe-wrap">
              <img id="qa-img-b" alt="Candidate B" />
              <div id="qa-wipe-top" class="qa-wipe-top"><img id="qa-img-a" alt="Reference A" /></div>
              <div id="qa-wipe-line" class="qa-wipe-line"></div>
            </div>
            <canvas id="qa-canvas" class="qa-canvas"></canvas>
            <div id="qa-pill-l" class="qa-label-pill left">A (Ref)</div>
            <div id="qa-pill-r" class="qa-label-pill right">B (Cand)</div>
          </div>
          <input id="qa-slider" class="qa-slider" type="range" min="0" max="100" value="50" />
        ` : '<div class="empty">No <span class="mono">worst_patches</span> PNG payloads embedded in <span class="mono">fidelity.json</span>.</div>'}}
      </div>
    `;

    if (qaPatches.length) {{
      el.querySelectorAll("[data-qa-idx]").forEach((btn) => btn.addEventListener("click", () => loadQaPatch(Number(btn.getAttribute("data-qa-idx")))));
      el.querySelectorAll("[data-qa-mode]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          qaMode = btn.getAttribute("data-qa-mode") || "wipe";
          el.querySelectorAll("[data-qa-mode]").forEach((b) => b.classList.toggle("active", b === btn));
          updateQaView();
        }});
      }});
      el.querySelectorAll("[data-qa-gain]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          qaGain = Number(btn.getAttribute("data-qa-gain") || 4);
          el.querySelectorAll("[data-qa-gain]").forEach((b) => b.classList.toggle("active", b === btn));
          updateQaView();
        }});
      }});
      const slider = document.getElementById("qa-slider");
      if (slider) slider.addEventListener("input", updateQaView);
      loadQaPatch(0);
    }}
  }}

  /* ---------------- Tab 5: Version & Machine History ---------------- */
  let histSourceFilter = "all";
  let histMachineFilter = "all";

  function renderHistory() {{
    const el = document.getElementById("tab-history");
    const machines = Array.from(new Set(HISTORY.map((r) => r.machine_label))).sort();
    const filtered = HISTORY.filter((r) => {{
      if (histSourceFilter !== "all" && r.source !== histSourceFilter) return false;
      if (histMachineFilter !== "all" && r.machine_label !== histMachineFilter) return false;
      return true;
    }});

    const rowsHtml = filtered.map((r) => `<tr>
      <td>${{r.source === "history" ? '<span class="badge pass">promoted</span>' : '<span class="badge neutral">local</span>'}}</td>
      <td class="mono">${{esc(r.version)}}</td>
      <td class="mono">${{esc(r.run_id)}}</td>
      <td class="mono">${{esc(r.git_sha)}}${{r.git_dirty ? "*" : ""}}</td>
      <td>${{esc(r.machine_label)}}</td>
      <td class="num">${{fmt(r.live_cpu_p50_ms, 1)}}</td>
      <td class="num teal">${{fmt(r.live_gpu_p50_ms, 1)}}</td>
      <td class="num">${{speedupBadge(r.live_speedup)}}</td>
      <td class="num">${{fmt(r.export_cpu_s, 2)}}</td>
      <td class="num teal">${{fmt(r.export_gpu_s, 2)}}</td>
      <td class="num">${{speedupBadge(r.export_speedup)}}</td>
      <td class="num">${{fmt(r.ui_gpu_s, 2)}}</td>
      <td class="num">${{fmt(r.fid_mode_a_psnr_median, 1)}}</td>
      <td class="num">${{fmt(r.fid_mode_b_psnr_median, 1)}}</td>
      <td>${{statusBadge(r.fidelity_status)}}</td>
    </tr>`).join("");

    el.innerHTML = `
      ${{buildHistoryPanelsHtml(selectedHistVersion, false)}}

      <div class="card">
        <h2>
          <span>All Runs &amp; Promoted Snapshots (${{filtered.length}})</span>
          <span class="controls">
            <button class="btn ${{histSourceFilter === "all" ? "active" : ""}}" data-hs="all">All</button>
            <button class="btn ${{histSourceFilter === "history" ? "active" : ""}}" data-hs="history">Promoted</button>
            <button class="btn ${{histSourceFilter === "local_run" ? "active" : ""}}" data-hs="local_run">Local Runs</button>
            <select id="hist-machine" class="ctrl">
              <option value="all">All machines (${{machines.length}})</option>
              ${{machines.map((m) => `<option value="${{esc(m)}}" ${{histMachineFilter === m ? "selected" : ""}}>${{esc(m)}}</option>`).join("")}}
            </select>
          </span>
        </h2>
        ${{filtered.length ? `
        <div class="table-wrap"><table>
          <thead>
            <tr>
              <th>Source</th><th>Version</th><th>Run ID</th><th>Git</th><th>Machine</th>
              <th class="num">Live CPU p50</th><th class="num">Live GPU p50</th><th class="num">Live Spd</th>
              <th class="num">CLI CPU s</th><th class="num">CLI GPU s</th><th class="num">CLI Spd</th>
              <th class="num">UI GPU s</th>
              <th class="num">Mode A dB</th><th class="num">Mode B dB</th>
              <th>Fidelity</th>
            </tr>
          </thead>
          <tbody>${{rowsHtml}}</tbody>
        </table></div>` : '<div class="empty">No matching benchmark runs or promoted history snapshots.</div>'}}
      </div>
    `;

    bindVersionSelectors();
    el.querySelectorAll("[data-hs]").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        histSourceFilter = btn.getAttribute("data-hs") || "all";
        renderHistory();
      }});
    }});
    const sel = document.getElementById("hist-machine");
    if (sel) sel.addEventListener("change", () => {{ histMachineFilter = sel.value; renderHistory(); }});
  }}

  /* ---------------- Tabs & Global Shortcuts ---------------- */
  document.querySelectorAll("nav.tabs button").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const tab = btn.getAttribute("data-tab");
      document.querySelectorAll("nav.tabs button").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tab));
    }});
  }});

  window.addEventListener("keydown", (ev) => {{
    const fidActive = document.getElementById("tab-fidelity").classList.contains("active");
    if (!fidActive || !qaPatches.length) return;
    if (ev.code === "Space" && qaMode === "flicker") {{
      ev.preventDefault();
      qaFlickerA = !qaFlickerA;
      updateQaView();
    }}
  }});

  renderOverview();
  renderLive();
  renderExport();
  renderFidelity();
  renderHistory();
}})();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate self-contained offline HTML benchmark dashboard for BromideLab."
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional single run directory containing meta.json and suite JSON outputs.",
    )
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help="Root directory of immutable local intermediate runs (default: .bench/runs).",
    )
    ap.add_argument(
        "--history-dir",
        type=Path,
        default=DEFAULT_HISTORY_DIR,
        help="Directory of promoted release snapshots (default: benchmarks/history).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Required output HTML file path.",
    )
    ap.add_argument(
        "--title",
        default="BromideLab Benchmark Report",
        help="Optional report title.",
    )
    args = ap.parse_args()

    active_run = choose_active_bundle(args.run_dir, args.runs_root, args.history_dir)
    history_rows = collect_history(args.runs_root, args.history_dir)

    payload: dict[str, Any] = {
        "title": args.title,
        "runs_root": str(args.runs_root),
        "history_dir": str(args.history_dir),
        "run": active_run,
        "history": history_rows,
    }

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = _build_html(args.title, payload)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"Wrote benchmark report: {out_path} ({len(history_rows)} history rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
