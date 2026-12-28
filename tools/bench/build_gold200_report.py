#!/usr/bin/env python3
"""Build self-contained HTML report for Kodak Gold 200 Hybrid Physics smoketest.

Reads `.bench/gold200_smoketest/smoketest_results.json`, embeds all 24 x 5
side-by-side panels as base64 JPEGs (max_edge=480, quality=74), and writes a
styled, accessible light/dark HTML document with inline SVG charts and
interactive client-side filters ordered BEST -> WORST by Physics Fitted pΔE.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPO_ROOT / ".bench" / "gold200_smoketest" / "smoketest_results.json"
DEFAULT_OUT = Path(
    "/Users/yattew/.gemini/antigravity-cli/brain/abb9136f-35a5-4b0f-93b1-5ac1d046744c/gold200-physics-smoketest.html"
)


def _encode_jpeg_b64(path: str | Path, max_edge: int = 480, quality: int = 74) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_edge:
            s = max_edge / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=1)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _short_source(url: str) -> str:
    if "reddit.com" in url:
        parts = [p for p in url.split("/") if p]
        if "comments" in parts:
            idx = parts.index("comments")
            return f"r/{parts[idx-1]} ({parts[idx+1]})"
    if "pixls.us" in url:
        parts = [p for p in url.split("/") if p and not p.startswith("http")]
        return "discuss.pixls.us/" + "/".join(parts[-2:])
    for host in ("analoge-fotografie.net", "phillipreeve.net", "note.com"):
        if host in url:
            return host
    return url[:48]


def _delta_badge(delta_vs_ref: float, label: str = "vs v5.6.0") -> str:
    # Negative delta means LOWER ΔE00 (closer to real film = BETTER).
    if delta_vs_ref < -0.5:
        return f'<span class="badge b-ok">✓ {delta_vs_ref:+.2f} {label}</span>'
    if delta_vs_ref <= 0.5:
        return f'<span class="badge b-mild">• {delta_vs_ref:+.2f} {label}</span>'
    return f'<span class="badge b-crit">✕ {delta_vs_ref:+.2f} {label}</span>'


def _de_tier_badge(de: float) -> str:
    if de < 6.0:
        return f'<span class="badge b-ok">✓ {de:.2f}</span>'
    if de < 10.0:
        return f'<span class="badge b-mild">• {de:.2f}</span>'
    if de < 15.0:
        return f'<span class="badge b-warn">▲ {de:.2f}</span>'
    return f'<span class="badge b-crit">✕ {de:.2f}</span>'


def _build_bar_svg(ranked: list[dict[str, Any]]) -> str:
    bar_h = 24
    pad_top = 42
    pad_bot = 28
    left_w = 248
    plot_w = 640
    right_w = 132
    total_w = left_w + plot_w + right_w
    total_h = pad_top + len(ranked) * bar_h + pad_bot
    max_val = max(
        max(r["v560"]["paired_zone_de"], r["phys_fit"]["paired_zone_de"], r["phys_0fit"]["paired_zone_de"])
        for r in ranked
    )
    x_max = float(int(np.ceil(max_val / 5.0)) * 5)

    def _sx(v: float) -> float:
        return left_w + (v / x_max) * plot_w

    grid_lines = []
    for tick in np.arange(0.0, x_max + 0.1, 5.0):
        x = _sx(float(tick))
        grid_lines.append(
            f'<line x1="{x:.1f}" y1="{pad_top - 6}" x2="{x:.1f}" y2="{total_h - pad_bot}" class="svg-grid"/>'
            f'<text x="{x:.1f}" y="{total_h - 10}" text-anchor="middle" class="svg-tick">{tick:.0f}</text>'
        )

    rows = []
    for i, r in enumerate(ranked):
        y = pad_top + i * bar_h
        v_de = float(r["v560"]["paired_zone_de"])
        f_de = float(r["phys_fit"]["paired_zone_de"])
        z_de = float(r["phys_0fit"]["paired_zone_de"])
        dv = f_de - v_de
        short_id = r["pair_id"]
        if len(short_id) > 28:
            short_id = short_id[:26] + "…"
        label_cls = "svg-label" if r["qa_group"] == "clean" else "svg-label svg-flagged"
        flag_mark = "" if r["qa_group"] == "clean" else " [F]"
        dv_cls = "svg-val-ok" if dv < -0.5 else ("svg-val-crit" if dv > 0.5 else "svg-val-flat")
        rows.append(
            f'<text x="{left_w - 8}" y="{y + 15}" text-anchor="end" class="{label_cls}">#{i+1} {_esc(short_id)}{flag_mark}</text>'
            f'<rect x="{left_w}" y="{y + 3}" width="{max(2.0, _sx(v_de) - left_w):.1f}" height="7" rx="2" class="bar-v560"/>'
            f'<rect x="{left_w}" y="{y + 11}" width="{max(2.0, _sx(f_de) - left_w):.1f}" height="7" rx="2" class="bar-fit"/>'
            f'<line x1="{_sx(z_de):.1f}" y1="{y + 2}" x2="{_sx(z_de):.1f}" y2="{y + 19}" class="tick-0fit"/>'
            f'<text x="{left_w + plot_w + 8}" y="{y + 15}" class="{dv_cls}">{f_de:.2f} ({dv:+.2f})</text>'
        )

    return f"""<svg viewBox="0 0 {total_w} {total_h}" class="chart-svg" role="img" aria-label="Per-pair paired zone Delta E 2000 comparing v5.6.0 against Physics Fitted and Physics 0-Fit, ordered best to worst">
      <text x="{left_w}" y="16" class="svg-legend-title">Paired-Zone ΔE00 (lower is closer to real Kodak Gold 200 scan)</text>
      <rect x="{left_w}" y="24" width="12" height="7" rx="1" class="bar-v560"/>
      <text x="{left_w + 17}" y="31" class="svg-legend">v5.6.0</text>
      <rect x="{left_w + 74}" y="24" width="12" height="7" rx="1" class="bar-fit"/>
      <text x="{left_w + 91}" y="31" class="svg-legend">Physics Fitted</text>
      <line x1="{left_w + 186}" y1="22" x2="{left_w + 186}" y2="33" class="tick-0fit"/>
      <text x="{left_w + 193}" y="31" class="svg-legend">0-Fit marker</text>
      <text x="{left_w + 292}" y="31" class="svg-legend">[F] = flagged caveat pair</text>
      {"".join(grid_lines)}
      {"".join(rows)}
      <text x="{left_w + plot_w / 2:.1f}" y="{total_h - 1}" text-anchor="middle" class="svg-axis-label">paired_zone_de (CIEDE2000)</text>
    </svg>"""


def _build_dr_svg(dr: dict[str, Any]) -> str:
    evs = dr["curve_ev"]
    p_srgb = dr["curve_print_srgb"]
    b_srgb = dr["curve_base_srgb"]
    w, h = 680, 250
    pl, pr, pt, pb = 54, 24, 26, 40
    pw, ph = w - pl - pr, h - pt - pb
    y_max = max(1.3, max(b_srgb) + 0.08)

    def _sx(ev: float) -> float:
        return pl + ((ev - (-6.0)) / 10.0) * pw

    def _sy(val: float) -> float:
        return pt + ph - (val / y_max) * ph

    p_pts = " ".join(f"{_sx(e):.1f},{_sy(v):.1f}" for e, v in zip(evs, p_srgb))
    b_pts = " ".join(f"{_sx(e):.1f},{_sy(v):.1f}" for e, v in zip(evs, b_srgb))

    gx = []
    for e in range(-6, 5, 2):
        x = _sx(float(e))
        gx.append(
            f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" class="svg-grid"/>'
            f'<text x="{x:.1f}" y="{pt+ph+16}" text-anchor="middle" class="svg-tick">{e:+d} EV</text>'
        )
    gy = []
    for v in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        if v > y_max:
            continue
        y = _sy(v)
        cls = "svg-grid-ref" if abs(v - 1.0) < 1e-6 else "svg-grid"
        gy.append(
            f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" class="{cls}"/>'
            f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" class="svg-tick">{v:.2f}</text>'
        )
    return f"""<svg viewBox="0 0 {w} {h}" class="chart-svg chart-svg-narrow" role="img" aria-label="Dynamic range neutral step wedge comparing print sRGB output against HDR film base output from -6 to +4 EV">
      {"".join(gx)}{"".join(gy)}
      <line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" class="svg-axis"/>
      <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" class="svg-axis"/>
      <polyline points="{p_pts}" fill="none" class="line-print"/>
      <polyline points="{b_pts}" fill="none" class="line-base"/>
      <text x="{pl + 12}" y="{pt + 14}" class="svg-legend">── Print mode (film_base=False, clamped [0..1])</text>
      <text x="{pl + 12}" y="{pt + 30}" class="svg-legend">┈┈ Film-base HDR (film_base=True, extended superwhites)</text>
      <text x="{pl + pw/2:.1f}" y="{h - 4}" text-anchor="middle" class="svg-axis-label">Exposure relative to 0.18 mid-gray (EV)</text>
      <text x="14" y="{pt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 14 {pt+ph/2:.1f})" class="svg-axis-label">Mean sRGB value</text>
    </svg>"""


def _pair_card(rec: dict[str, Any], rank: int | None, is_excluded: bool = False) -> str:
    pid = rec["pair_id"]
    c = rec["cache"]
    dig_b64 = _encode_jpeg_b64(c["digital_disp_jpg"])
    v5_b64 = _encode_jpeg_b64(c["v560_disp_jpg"])
    p0_b64 = _encode_jpeg_b64(c["phys_0fit_disp_jpg"])
    pf_b64 = _encode_jpeg_b64(c["phys_fit_disp_jpg"])
    fm_b64 = _encode_jpeg_b64(c["film_disp_jpg"])

    dm, vm, zm, fm = rec["digital"], rec["v560"], rec["phys_0fit"], rec["phys_fit"]
    lm = rec.get("phys_loocv")
    dv = float(rec["delta_fit_vs_v560"])
    dd = float(rec["delta_fit_vs_raw_dig"])
    status_cat = "improved" if dv < -0.5 else ("regressed" if dv > 0.5 else "flat")
    grp = "excluded" if is_excluded else rec["qa_group"]
    rank_label = "EXCLUDED" if is_excluded else f"#{rank}"

    flags_html = " ".join(
        f'<span class="tag">{_esc(fl)}</span>' for fl in rec["flags"][:6]
    )
    if len(rec["flags"]) > 6:
        flags_html += f' <span class="tag">+{len(rec["flags"])-6} more</span>'
    buckets_html = ", ".join(_esc(b) for b in rec["scene_bucket"])
    src_url = rec["source_page"]
    src_label = _short_source(src_url)
    loocv_line = (
        f'<span>LOOCV pΔE <strong>{lm["paired_zone_de"]:.2f}</strong> ({lm["paired_zone_de"] - vm["paired_zone_de"]:+.2f})</span>'
        if lm
        else "<span>LOOCV: excluded</span>"
    )
    excl_note = (
        f'<div class="excl-callout"><strong>⚠ Excluded from all scoring &amp; fitting:</strong> {_esc(rec.get("unusable_reason", ""))}</div>'
        if is_excluded
        else ""
    )

    def _metrics_row(m: dict[str, Any], extra: str = "") -> str:
        return (
            f'<div class="pm">'
            f'<span>pΔE <strong>{m["paired_zone_de"]:.2f}</strong></span>'
            f'<span>evΔE <strong>{m["ev_aligned_de"]:.2f}</strong></span>'
            f'<span>cΔE {m["chroma_de"]:.2f}</span>'
            f'<span>dL* {m["dL"]:+.1f}</span>'
            f'{extra}'
            f'</div>'
        )

    qa_badge = (
        '<span class="badge b-warn">▲ excluded</span>'
        if is_excluded
        else (
            '<span class="badge b-ok">✓ clean</span>'
            if rec["qa_group"] == "clean"
            else '<span class="badge b-warn">▲ flagged</span>'
        )
    )

    return f"""<article class="pair-card{' is-excluded' if is_excluded else ''}" data-group="{grp}" data-status="{status_cat}" id="pair-{_esc(pid)}">
      <div class="pair-top">
        <div class="pair-title-wrap">
          <span class="rank-pill">{rank_label}</span>
          <h3>{_esc(pid)}</h3>
          {qa_badge}
          {_delta_badge(dv, "vs v5.6.0") if not is_excluded else ""}
          {_delta_badge(dd, "vs RawDig") if not is_excluded else ""}
        </div>
        <div class="pair-submeta">
          <span>QA: <code>{_esc(rec['qa_status'])}</code></span>
          <span>Bucket: <code>{buckets_html}</code></span>
          <span>Align: <code>{_esc(rec['alignment'])}</code></span>
          <span>Source: <a href="{_esc(src_url)}" target="_blank" rel="noopener noreferrer">{_esc(src_label)}</a> ({_esc(rec['credit'])})</span>
        </div>
        <div class="pair-scene">{_esc(rec['scene'])}</div>
        {excl_note}
      </div>
      <div class="panel-grid">
        <figure class="panel">
          <img src="{dig_b64}" alt="{_esc(pid)} Digital input" loading="lazy">
          <figcaption><strong>1. Digital Input</strong>{_metrics_row(dm)}</figcaption>
        </figure>
        <figure class="panel">
          <img src="{v5_b64}" alt="{_esc(pid)} Current v5.6.0 simulation" loading="lazy">
          <figcaption><strong>2. Current v5.6.0</strong>{_metrics_row(vm)}</figcaption>
        </figure>
        <figure class="panel">
          <img src="{p0_b64}" alt="{_esc(pid)} Physics 0-Fit simulation" loading="lazy">
          <figcaption><strong>3. Physics 0-Fit</strong>{_metrics_row(zm, f'<span>{zm["paired_zone_de"] - vm["paired_zone_de"]:+.2f} vs v5.6</span>')}</figcaption>
        </figure>
        <figure class="panel panel-highlight">
          <img src="{pf_b64}" alt="{_esc(pid)} Physics Fitted simulation" loading="lazy">
          <figcaption><strong>4. Physics Fitted</strong>{_metrics_row(fm, loocv_line)}</figcaption>
        </figure>
        <figure class="panel">
          <img src="{fm_b64}" alt="{_esc(pid)} Real Kodak Gold 200 scan" loading="lazy">
          <figcaption><strong>5. Real Film Scan</strong><div class="pm"><span>Target reference</span><span>Kodak Gold 200</span></div></figcaption>
        </figure>
      </div>
      <div class="pair-foot">
        <span class="mono">dL*/da*/db* — v5.6.0: ({vm['dL']:+.1f}, {vm['da']:+.1f}, {vm['db']:+.1f}) · 0-Fit: ({zm['dL']:+.1f}, {zm['da']:+.1f}, {zm['db']:+.1f}) · Fitted: ({fm['dL']:+.1f}, {fm['da']:+.1f}, {fm['db']:+.1f}) · evShift {fm['ev_shift_stops']:+.2f} EV</span>
        <div class="flag-row">{flags_html}</div>
      </div>
    </article>"""


def build_report(data: dict[str, Any], out_path: Path) -> None:
    u = data["summary"]["all_scorable_unweighted"]
    w = data["summary"]["all_scorable_weighted"]
    cl = data["summary"]["clean_only"]
    fl = data["summary"]["flagged_only"]
    p0 = data["parity_and_timings"][0]
    p1 = data["parity_and_timings"][1]
    dr = data["dr_wedge"]
    fp = data["fitted_params"]
    diag = data["calibration_diagnostics"]
    folds = data["loocv_folds"]

    scorable = [p for p in data["pairs"] if p["usable_for_scoring"]]
    excluded = [p for p in data["pairs"] if not p["usable_for_scoring"]]
    ranked = sorted(scorable, key=lambda r: float(r["phys_fit"]["paired_zone_de"]))

    # Param LOOCV ranges
    param_ranges: dict[str, tuple[float, float]] = {}
    for spec in data["param_specs"]:
        nm = spec["name"]
        vals = [float(fd["params"][nm]) for fd in folds]
        param_ranges[nm] = (min(vals), max(vals))

    bar_svg = _build_bar_svg(ranked)
    dr_svg = _build_dr_svg(dr)

    # KPI bar values
    raw_u = u["raw_digital"]["paired_zone_de"]
    v5_u = u["v560"]["paired_zone_de"]
    z0_u = u["phys_0fit"]["paired_zone_de"]
    pf_u = u["phys_fit"]["paired_zone_de"]
    cv_u = u["phys_loocv"]["paired_zone_de"]
    fit_vs_v5 = u["phys_fit"]["vs_v560"]
    fit_vs_dig = u["phys_fit"]["vs_raw_digital"]
    cv_vs_v5 = u["phys_loocv"]["vs_v560"]
    z0_vs_v5 = u["phys_0fit"]["vs_v560"]

    # Paper sweep rows
    win_paper_key = f"{data['winning_optical_paper']['paper_name']}:{data['winning_optical_paper']['paper_blend']:.2f}"
    sweep_trs = []
    for row in data["paper_sweep"]:
        key = f"{row['paper_name']}:{row['paper_blend']:.2f}"
        note = ""
        if row["label"] == data["best_zero_fit_label"]:
            note = ' <span class="badge b-ok">✓ Best 0-Fit</span>'
        elif key == win_paper_key:
            note = ' <span class="badge b-mild">• Best Optical Paper</span>'
        rw, ru = row["weighted"], row["unweighted"]
        sweep_trs.append(
            f"""<tr>
              <th scope="row"><code>{_esc(row['label'])}</code>{note}</th>
              <td class="num">{rw['paired_zone_de']:.3f}</td>
              <td class="num">{ru['paired_zone_de']:.3f}</td>
              <td class="num">{rw['ev_aligned_de']:.3f}</td>
              <td class="num">{rw['chroma_de']:.3f}</td>
              <td class="num mono">{rw['dL']:+.2f}</td>
              <td class="num mono">{rw['da']:+.2f} / {rw['db']:+.2f}</td>
              <td class="num">{rw['vs_v560']['improved']}W / {rw['vs_v560']['flat']}F / {rw['vs_v560']['regressed']}L</td>
            </tr>"""
        )

    # Fitted 9 params table
    param_notes = {
        "ev_offset": "Global camera/print exposure offset (+0.59 EV compensates dark digital vs overexposed film scans, especially wedding shoot).",
        "wb_shift_r_log": "Tiny red-channel log exposure trim (−0.07 stops eq.); datasheet spectral color is already nearly balanced.",
        "wb_shift_b_log": "Negligible blue-channel log exposure trim (+0.04 stops eq.).",
        "dir_strength": "Reduced from 0.25 default to soften DIR interlayer chroma boost / shadow separation.",
        "dir_green_to_red": "Mild shift away from magenta-red cross-inhibition; helps red cliffs & skin.",
        "paper_blend": "Dropped from 0.60 default to 27% Crystal Archive DP II + 73% Status M scanner inversion.",
        "paper_gamma": "Dropped close to lower bound (0.80) — softens print contrast to match flat lab scans; visually slightly milky on punchy shots.",
        "neg_gamma_scale": "Stayed almost exactly at datasheet 1.0 (0.981) — real Gold 200 H&D slope is already right!",
        "dmin_shadow_floor": "Halved from 0.015 to 0.0075 (nearly zero artificial lift; note high EV+low gamma still raises -6 EV floor).",
    }
    param_trs = []
    for spec in data["param_specs"]:
        nm = spec["name"]
        val = float(fp[nm])
        lo, hi = float(spec["lo"]), float(spec["hi"])
        df = float(spec["default"])
        r_lo, r_hi = param_ranges[nm]
        near = ""
        if abs(val - lo) < 0.03 * (hi - lo):
            near = ' <span class="badge b-warn">▲ near lo</span>'
        elif abs(val - hi) < 0.03 * (hi - lo):
            near = ' <span class="badge b-warn">▲ near hi</span>'
        param_trs.append(
            f"""<tr>
              <th scope="row"><code>{_esc(nm)}</code>{near}</th>
              <td class="num mono"><strong>{val:+.4f}</strong></td>
              <td class="num mono">{df:+.3f}</td>
              <td class="num mono">[{lo:+.2f}, {hi:+.2f}]</td>
              <td class="num mono">[{r_lo:+.3f}, {r_hi:+.3f}]</td>
              <td>{_esc(param_notes[nm])}</td>
            </tr>"""
        )

    # LOOCV folds table
    fold_trs = []
    for fd in folds:
        pf_f = fd["params"]
        fold_trs.append(
            f"""<tr>
              <th scope="row">Fold {fd['fold']} (n={fd['held_out_count']})</th>
              <td><a href="{_esc(fd['source_page'])}" target="_blank" rel="noopener noreferrer">{_esc(_short_source(fd['source_page']))}</a></td>
              <td class="num">{fd['held_out_paired_zone_de']:.2f}</td>
              <td class="num">{fd['held_out_v560_paired_zone_de']:.2f}</td>
              <td>{_delta_badge(fd['delta_vs_v560'], '')}</td>
              <td class="num mono">{pf_f['ev_offset']:+.2f}</td>
              <td class="num mono">{pf_f['paper_blend']:.2f}</td>
              <td class="num mono">{pf_f['dir_strength']:.2f}</td>
              <td class="num mono">{pf_f['paper_gamma']:.2f}</td>
            </tr>"""
        )

    # Parity rows
    parity_trs = []
    for pr in data["parity_and_timings"]:
        tm = pr["timings_ms"]
        pa = pr["parity"]
        de_vs = pr["paired_zone_de_vs_film"]
        parity_trs.append(
            f"""<tr>
              <th scope="row"><code>{_esc(pr['pair_id'])}</code><div class="row-sub">{pr['shape'][1]}×{pr['shape'][0]} ({pr['pixels']:,} px)</div></th>
              <td class="num mono">{tm['wgpu_direct']:.2f} ms<div class="row-sub">CPU: {tm['cpu_direct']:.0f} ms ({tm['speedup_wgpu_vs_cpu_direct']:.0f}× slower)</div></td>
              <td class="num mono">{tm['wgpu_bake_33']:.2f} + {tm['wgpu_apply_33']:.2f} ms<div class="row-sub">~{tm['est_24mp_apply33_ms']:.0f} ms @24 MP</div></td>
              <td class="num mono">{tm['wgpu_bake_65']:.2f} + {tm['wgpu_apply_65']:.2f} ms</td>
              <td class="num mono">{pa['lut33_vs_wgpu_direct']['de_mean']:.4f} / {pa['lut33_vs_wgpu_direct']['de_max']:.3f}<div class="row-sub">rgb max {pa['lut33_vs_wgpu_direct']['rgb_max_abs']:.5f}</div></td>
              <td class="num mono">{pa['lut65_vs_wgpu_direct']['de_mean']:.4f} / {pa['lut65_vs_wgpu_direct']['de_max']:.3f}<div class="row-sub">rgb max {pa['lut65_vs_wgpu_direct']['rgb_max_abs']:.5f}</div></td>
              <td class="num mono">{pa['cpu_vs_wgpu_direct']['de_mean']:.4f} / {pa['cpu_vs_wgpu_direct']['rgb_max_abs']:.5f}</td>
              <td class="num mono">{de_vs['direct']:.2f} / {de_vs['lut33']:.2f} / {de_vs['lut65']:.2f}</td>
            </tr>"""
        )

    # Per-source & per-bucket rows
    def _agg_trs(items: list[dict[str, Any]], is_url: bool = False) -> str:
        out = []
        for it in items:
            lbl = (
                f'<a href="{_esc(it["key"])}" target="_blank" rel="noopener noreferrer">{_esc(_short_source(it["key"]))}</a>'
                if is_url
                else f'<code>{_esc(it["key"])}</code>'
            )
            out.append(
                f"""<tr>
                  <th scope="row">{lbl}</th>
                  <td class="num">{it['count']}</td>
                  <td class="num">{it['raw_digital_de']:.2f}</td>
                  <td class="num">{it['v560_de']:.2f}</td>
                  <td class="num">{it['phys_0fit_de']:.2f}</td>
                  <td class="num"><strong>{it['phys_fit_de']:.2f}</strong></td>
                  <td class="num">{it['loocv_de']:.2f}</td>
                  <td>{_delta_badge(it['delta_vs_v560'], '')}</td>
                </tr>"""
            )
        return "".join(out)

    pair_cards_html = "\n".join(_pair_card(rec, i, False) for i, rec in enumerate(ranked, 1))
    excluded_cards_html = "\n".join(_pair_card(rec, None, True) for rec in excluded)

    diag_items = "".join(
        f"<tr><th scope='row'><code>{_esc(k)}</code></th><td class='mono'>{_esc(json.dumps(v) if isinstance(v, (list, dict)) else (f'{v:.6g}' if isinstance(v, float) else v))}</td></tr>"
        for k, v in diag.items()
    )

    # Count improved/regressed vs v5.6.0 across scorable pairs
    cnt_imp = sum(1 for r in scorable if r["delta_fit_vs_v560"] < -0.5)
    cnt_reg = sum(1 for r in scorable if r["delta_fit_vs_v560"] > 0.5)
    cnt_clean = sum(1 for r in scorable if r["qa_group"] == "clean")
    cnt_flagged = sum(1 for r in scorable if r["qa_group"] == "flagged")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Kodak Gold 200 — Hybrid Baked Physics Smoketest Report</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg-light: #f6f6f3; --bg-dark: #111317;
    --surf-light: #ffffff; --surf-dark: #181b21;
    --surf2-light: #ededE8; --surf2-dark: #22262e;
    --text-light: #16181d; --text-dark: #eceff4;
    --muted-light: #535865; --muted-dark: #a2a9b7;
    --border-light: #c8ccd4; --border-dark: #3a404c;
    --accent-light: #9a5b00; --accent-dark: #f5b942;
    --accent-text-light: #ffffff; --accent-text-dark: #111317;
    --ok-light: #166534; --ok-dark: #74dfa0;
    --ok-bg-light: #dcfce7; --ok-bg-dark: #143222;
    --mild-light: #1e40af; --mild-dark: #8ab4ff;
    --mild-bg-light: #dbeafe; --mild-bg-dark: #182746;
    --warn-light: #92400e; --warn-dark: #fbbf24;
    --warn-bg-light: #fef3c7; --warn-bg-dark: #3a2b10;
    --crit-light: #991b1b; --crit-dark: #f87171;
    --crit-bg-light: #fee2e2; --crit-bg-dark: #3c181a;
    --bar-v560-light: #7c8798; --bar-v560-dark: #7f8a9c;
    --bar-fit-light: #b46900; --bar-fit-dark: #f5b942;
    --tick-0f-light: #1d4ed8; --tick-0f-dark: #60a5fa;
    --sb-thumb-light: #69707d; --sb-thumb-dark: #858d9c;
    --sb-track-light: #e5e7eb; --sb-track-dark: #232730;

    --bg: var(--bg-light); --surf: var(--surf-light); --surf2: var(--surf2-light);
    --text: var(--text-light); --muted: var(--muted-light); --border: var(--border-light);
    --accent: var(--accent-light); --accent-text: var(--accent-text-light);
    --ok: var(--ok-light); --ok-bg: var(--ok-bg-light);
    --mild: var(--mild-light); --mild-bg: var(--mild-bg-light);
    --warn: var(--warn-light); --warn-bg: var(--warn-bg-light);
    --crit: var(--crit-light); --crit-bg: var(--crit-bg-light);
    --bar-v560: var(--bar-v560-light); --bar-fit: var(--bar-fit-light); --tick-0f: var(--tick-0f-light);
    --scrollbar-thumb: var(--sb-thumb-light); --scrollbar-track: var(--sb-track-light);
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: var(--bg-dark); --surf: var(--surf-dark); --surf2: var(--surf2-dark);
      --text: var(--text-dark); --muted: var(--muted-dark); --border: var(--border-dark);
      --accent: var(--accent-dark); --accent-text: var(--accent-text-dark);
      --ok: var(--ok-dark); --ok-bg: var(--ok-bg-dark);
      --mild: var(--mild-dark); --mild-bg: var(--mild-bg-dark);
      --warn: var(--warn-dark); --warn-bg: var(--warn-bg-dark);
      --crit: var(--crit-dark); --crit-bg: var(--crit-bg-dark);
      --bar-v560: var(--bar-v560-dark); --bar-fit: var(--bar-fit-dark); --tick-0f: var(--tick-0f-dark);
      --scrollbar-thumb: var(--sb-thumb-dark); --scrollbar-track: var(--sb-track-dark);
    }}
  }}
  @supports (color: light-dark(white, black)) {{
    :root {{
      --bg: light-dark(var(--bg-light), var(--bg-dark));
      --surf: light-dark(var(--surf-light), var(--surf-dark));
      --surf2: light-dark(var(--surf2-light), var(--surf2-dark));
      --text: light-dark(var(--text-light), var(--text-dark));
      --muted: light-dark(var(--muted-light), var(--muted-dark));
      --border: light-dark(var(--border-light), var(--border-dark));
      --accent: light-dark(var(--accent-light), var(--accent-dark));
      --accent-text: light-dark(var(--accent-text-light), var(--accent-text-dark));
      --ok: light-dark(var(--ok-light), var(--ok-dark));
      --ok-bg: light-dark(var(--ok-bg-light), var(--ok-bg-dark));
      --mild: light-dark(var(--mild-light), var(--mild-dark));
      --mild-bg: light-dark(var(--mild-bg-light), var(--mild-bg-dark));
      --warn: light-dark(var(--warn-light), var(--warn-dark));
      --warn-bg: light-dark(var(--warn-bg-light), var(--warn-bg-dark));
      --crit: light-dark(var(--crit-light), var(--crit-dark));
      --crit-bg: light-dark(var(--crit-bg-light), var(--crit-bg-dark));
      --bar-v560: light-dark(var(--bar-v560-light), var(--bar-v560-dark));
      --bar-fit: light-dark(var(--bar-fit-light), var(--bar-fit-dark));
      --tick-0f: light-dark(var(--tick-0f-light), var(--tick-0f-dark));
      --scrollbar-thumb: light-dark(var(--sb-thumb-light), var(--sb-thumb-dark));
      --scrollbar-track: light-dark(var(--sb-track-light), var(--sb-track-dark));
    }}
  }}
  @media (forced-colors: active) {{
    :root {{
      --bg: Canvas; --surf: Canvas; --surf2: Canvas;
      --text: CanvasText; --muted: GrayText; --border: ButtonText;
      --accent: Highlight;
      --ok: CanvasText; --ok-bg: Canvas;
      --mild: CanvasText; --mild-bg: Canvas;
      --warn: CanvasText; --warn-bg: Canvas;
      --crit: CanvasText; --crit-bg: Canvas;
    }}
    .badge, .kpi, .pair-card, .filter-btn, .panel-highlight {{ border: 1px solid ButtonText; }}
    .filter-btn[aria-pressed="true"] {{ outline: 2px solid Highlight; }}
  }}
  :root, .table-wrapper {{
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
    scrollbar-width: thin;
  }}
  @supports not (scrollbar-color: auto) {{
    :root, .table-wrapper {{ scrollbar-width: auto; }}
    :root::-webkit-scrollbar, .table-wrapper::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    :root::-webkit-scrollbar-thumb, .table-wrapper::-webkit-scrollbar-thumb {{ background: var(--scrollbar-thumb); }}
    :root::-webkit-scrollbar-track, .table-wrapper::-webkit-scrollbar-track {{ background: var(--scrollbar-track); }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 1.5rem clamp(0.85rem, 2.5vw, 2rem) 3.5rem;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.48;
  }}
  header, main {{ max-inline-size: 1460px; margin-inline: auto; }}
  h1 {{ margin: 0 0 0.35rem; font-size: clamp(1.45rem, 2.4vw, 2rem); letter-spacing: -0.02em; }}
  h2 {{ margin: 2rem 0 0.7rem; font-size: 1.2rem; border-block-end: 1px solid var(--border); padding-block-end: 0.35rem; }}
  h3 {{ margin: 0; font-size: 1rem; }}
  p {{ margin: 0.45rem 0; }}
  a {{ color: var(--mild); }}
  code, .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; }}
  .eyebrow {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); font-weight: 700; }}
  .lead {{ color: var(--muted); max-inline-size: 86ch; }}
  .meta-strip {{ display: flex; flex-wrap: wrap; gap: 0.5rem 1.25rem; margin-top: 0.75rem; font-size: 0.85rem; color: var(--muted); }}

  /* KPI Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 0.75rem;
    margin: 1.25rem 0;
  }}
  .kpi {{
    background: var(--surf);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
  }}
  .kpi-hi {{ border-color: var(--accent); border-width: 2px; }}
  .kpi-label {{ font-size: 0.76rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 750; margin: 0.15rem 0; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--muted); font-variant-numeric: tabular-nums; }}

  /* Badges */
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.14rem 0.48rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 650;
    border: 1px solid currentColor;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .b-ok {{ color: var(--ok); background: var(--ok-bg); }}
  .b-mild {{ color: var(--mild); background: var(--mild-bg); }}
  .b-warn {{ color: var(--warn); background: var(--warn-bg); }}
  .b-crit {{ color: var(--crit); background: var(--crit-bg); }}
  .tag {{
    display: inline-block;
    padding: 0.08rem 0.38rem;
    border-radius: 4px;
    font-size: 0.7rem;
    background: var(--surf2);
    color: var(--muted);
    border: 1px solid var(--border);
  }}

  /* Charts & Callouts */
  .card {{ background: var(--surf); border: 1px solid var(--border); border-radius: 10px; padding: 1rem; margin: 0.85rem 0; }}
  .callout {{
    background: var(--warn-bg);
    border: 1px solid var(--warn);
    border-inline-start-width: 4px;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin: 1rem 0;
  }}
  .callout-ok {{ background: var(--ok-bg); border-color: var(--ok); }}
  .callout strong {{ color: var(--text); }}
  .chart-svg {{ display: block; inline-size: 100%; block-size: auto; }}
  .chart-svg-narrow {{ max-inline-size: 720px; }}
  .svg-grid {{ stroke: var(--border); stroke-width: 1; opacity: 0.5; }}
  .svg-grid-ref {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }}
  .svg-axis {{ stroke: var(--text); stroke-width: 1.25; }}
  .svg-tick, .svg-legend {{ fill: var(--muted); font-size: 11px; }}
  .svg-legend-title {{ fill: var(--text); font-size: 12px; font-weight: 700; }}
  .svg-axis-label {{ fill: var(--text); font-size: 11.5px; font-weight: 600; }}
  .svg-label {{ fill: var(--text); font-size: 10.5px; font-family: ui-monospace, Menlo, monospace; }}
  .svg-flagged {{ fill: var(--warn); }}
  .bar-v560 {{ fill: var(--bar-v560); }}
  .bar-fit {{ fill: var(--bar-fit); }}
  .tick-0fit {{ stroke: var(--tick-0f); stroke-width: 2.2; }}
  .svg-val-ok {{ fill: var(--ok); font-size: 10.5px; font-weight: 700; font-family: ui-monospace, Menlo, monospace; }}
  .svg-val-crit {{ fill: var(--crit); font-size: 10.5px; font-weight: 700; font-family: ui-monospace, Menlo, monospace; }}
  .svg-val-flat {{ fill: var(--muted); font-size: 10.5px; font-family: ui-monospace, Menlo, monospace; }}
  .line-print {{ stroke: var(--bar-fit); stroke-width: 2.5; }}
  .line-base {{ stroke: var(--tick-0f); stroke-width: 2.5; stroke-dasharray: 6 4; }}

  /* Responsive Tables */
  .table-wrapper {{
    overflow: auto;
    max-inline-size: 100%;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surf);
    container-type: inline-size;
    margin: 0.65rem 0 1.2rem;
  }}
  table {{ inline-size: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.84rem; }}
  thead {{ position: sticky; inset-block-start: 0; z-index: 2; background: var(--surf2); }}
  th, td {{ padding: 0.5rem 0.65rem; border-block-end: 1px solid var(--border); text-align: start; vertical-align: top; }}
  thead th {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); white-space: nowrap; }}
  tbody th {{ position: sticky; inset-inline-start: 0; z-index: 1; background: var(--surf); font-weight: 600; }}
  tbody tr:last-child th, tbody tr:last-child td {{ border-block-end: 0; }}
  .num {{ text-align: end; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .row-sub {{ font-size: 0.73rem; color: var(--muted); font-weight: 400; }}
  @container (width < 680px) {{
    table, thead, tbody, tr, th, td {{ display: block; }}
    thead {{ display: none; }}
    tr {{ margin-block-end: 0.85rem; border: 1px solid var(--border); border-radius: 6px; padding: 0.3rem; }}
    tbody th {{ position: sticky; inset-block-start: 0; z-index: 2; background: var(--surf2); }}
    td {{ display: flex; justify-content: space-between; gap: 0.75rem; text-align: end; }}
    td::before {{ content: attr(data-label) ": "; font-weight: 600; color: var(--muted); text-align: start; }}
  }}

  /* Filter Toolbar */
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin: 0.85rem 0 1rem;
    padding: 0.65rem 0.8rem;
    background: var(--surf);
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  .filter-btn {{
    appearance: none;
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--surf2);
    color: var(--text);
    border-radius: 999px;
    padding: 0.34rem 0.78rem;
    font-size: 0.82rem;
    font-weight: 600;
  }}
  .filter-btn:hover {{ border-color: var(--accent); }}
  .filter-btn[aria-pressed="true"] {{ background: var(--accent); color: var(--accent-text); border-color: var(--accent); }}
  .filter-count {{ margin-inline-start: auto; font-size: 0.82rem; color: var(--muted); font-variant-numeric: tabular-nums; }}

  /* Pair Cards */
  .pair-card {{
    background: var(--surf);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem;
    margin-block-end: 1rem;
  }}
  .pair-card.is-excluded {{ border-color: var(--warn); border-style: dashed; border-width: 2px; }}
  .pair-card[hidden] {{ display: none; }}
  .pair-title-wrap {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; }}
  .rank-pill {{
    display: inline-block;
    padding: 0.14rem 0.5rem;
    border-radius: 6px;
    background: var(--surf2);
    border: 1px solid var(--border);
    font-weight: 800;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
  }}
  .pair-submeta {{ display: flex; flex-wrap: wrap; gap: 0.25rem 0.9rem; font-size: 0.78rem; color: var(--muted); margin-top: 0.35rem; }}
  .pair-scene {{ font-size: 0.84rem; color: var(--text); margin: 0.25rem 0 0.55rem; }}
  .excl-callout {{ background: var(--warn-bg); border: 1px solid var(--warn); border-radius: 6px; padding: 0.45rem 0.65rem; font-size: 0.82rem; margin-bottom: 0.55rem; }}
  .panel-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.45rem;
  }}
  @media (max-width: 1050px) {{
    .panel-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .panel {{
    margin: 0;
    background: var(--surf2);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .panel-highlight {{ border-color: var(--accent); border-width: 2px; }}
  .panel img {{
    display: block;
    inline-size: 100%;
    aspect-ratio: 4 / 3;
    object-fit: contain;
    background: #14161a;
  }}
  .panel figcaption {{ padding: 0.38rem 0.48rem 0.45rem; font-size: 0.74rem; line-height: 1.32; }}
  .panel figcaption strong {{ display: block; margin-bottom: 0.12rem; font-size: 0.76rem; }}
  .pm {{ display: flex; flex-wrap: wrap; gap: 0.1rem 0.5rem; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .pair-foot {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.35rem 0.8rem;
    margin-top: 0.5rem;
    padding-top: 0.45rem;
    border-top: 1px solid var(--border);
    font-size: 0.75rem;
    color: var(--muted);
  }}
  .flag-row {{ display: flex; flex-wrap: wrap; gap: 0.25rem; }}

  /* Native details accordions */
  details {{
    background: var(--surf);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    margin: 0.65rem 0;
  }}
  summary {{
    list-style: none;
    cursor: pointer;
    font-weight: 700;
    font-size: 0.92rem;
    display: flex;
    align-items: center;
    gap: 0.5ch;
  }}
  summary::-webkit-details-marker {{ display: none; }}
  summary::before {{
    content: "▾";
    display: inline-block;
    inline-size: 1.1em;
    text-align: center;
    transform: rotate(-90deg);
  }}
  details[open] > summary::before {{ transform: rotate(0deg); }}
  details::details-content {{ interpolate-size: allow-keywords; overflow: clip; contain: layout; }}
  details:not([open])::details-content {{ block-size: 0; }}
  @media (prefers-reduced-motion: no-preference) {{
    summary::before {{ transition: transform 0.18s ease; }}
    details::details-content {{
      transition: block-size 0.25s ease, content-visibility 0.25s allow-discrete, display 0.25s allow-discrete;
    }}
  }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 1rem; }}
</style>
</head>
<body>
<header>
  <div class="eyebrow">BromideLab · Hybrid Baked Physics Smoketest · Read-Only Live Tree</div>
  <h1>Kodak Gold 200 — Spectral Emulsion Calibration &amp; 24-Pair Visual Audit</h1>
  <p class="lead">
    Standalone 61-band photochemical model (<code>physics_emulsion.py</code>, Kodak E-7022 + RA-4 papers, CPU + WGPU) benchmarked against
    current <code>v5.6.0</code> across all 24 paired digital-vs-real-film examples (23 scorable across 12 <code>source_page</code> groups + 1 excluded RAW).
    No live app files or presets were modified.
  </p>
  <div class="meta-strip">
    <span>Generated: <code>{_esc(data['generated_at_utc'])}</code></span>
    <span>Baseline: <code>v{_esc(data['baseline_preset_version'])}</code></span>
    <span>Datasheet: <code>{_esc(data['stock_datasheet'])}</code></span>
    <span>Winning Optical Paper: <code>{_esc(data['winning_optical_paper']['paper_name'])}</code></span>
    <span>Best 0-Fit: <code>{_esc(data['best_zero_fit_label'])}</code></span>
    <span>Runtime: <code>{data['total_runtime_s']:.1f}s</code> (WGPU)</span>
  </div>
</header>

<main>
  <section aria-labelledby="kpi-heading">
    <h2 id="kpi-heading">Headline Metrics (23 Scorable Pairs · 12 Source Groups)</h2>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Raw Digital → Film</div>
        <div class="kpi-val">{raw_u:.3f}</div>
        <div class="kpi-sub">evΔE {u['raw_digital']['ev_aligned_de']:.2f} · cΔE {u['raw_digital']['chroma_de']:.2f} · dL* {u['raw_digital']['dL']:+.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Current v5.6.0</div>
        <div class="kpi-val">{v5_u:.3f}</div>
        <div class="kpi-sub">w={w['v560']['paired_zone_de']:.2f} · evΔE {u['v560']['ev_aligned_de']:.2f} · cΔE {u['v560']['chroma_de']:.2f} · dL* {u['v560']['dL']:+.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Physics 0-Fit (Scanner)</div>
        <div class="kpi-val">{z0_u:.3f}</div>
        <div class="kpi-sub">{z0_u - v5_u:+.2f} vs v5.6 · {z0_vs_v5['improved']}W/{z0_vs_v5['flat']}F/{z0_vs_v5['regressed']}L · dL* {u['phys_0fit']['dL']:+.2f}</div>
      </div>
      <div class="kpi kpi-hi">
        <div class="kpi-label">Physics Fitted (In-Sample)</div>
        <div class="kpi-val">{pf_u:.3f}</div>
        <div class="kpi-sub">{pf_u - v5_u:+.2f} vs v5.6 ({fit_vs_v5['improved']}W/{fit_vs_v5['flat']}F/{fit_vs_v5['regressed']}L) · {pf_u - raw_u:+.2f} vs RawDig</div>
      </div>
      <div class="kpi kpi-hi">
        <div class="kpi-label">12-Fold LOOCV (OOS)</div>
        <div class="kpi-val">{cv_u:.3f}</div>
        <div class="kpi-sub">{cv_u - v5_u:+.2f} vs v5.6 ({cv_vs_v5['improved']}W/{cv_vs_v5['flat']}F/{cv_vs_v5['regressed']}L) · {cv_u - raw_u:+.2f} vs RawDig</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">WGPU Speed &amp; 33³ Parity</div>
        <div class="kpi-val">{p0['timings_ms']['wgpu_direct']:.1f} ms</div>
        <div class="kpi-sub">bake33 {p0['timings_ms']['wgpu_bake_33']:.1f}ms · 33³ {p0['parity']['lut33_vs_wgpu_direct']['de_mean']:.3f} ΔE · 65³ {p0['parity']['lut65_vs_wgpu_direct']['de_mean']:.3f} ΔE</div>
      </div>
    </div>
    <p class="lead">
      <strong>vs Raw Digital (Fitted):</strong> {fit_vs_dig['improved']} improved / {fit_vs_dig['flat']} flat / {fit_vs_dig['regressed']} regressed (Δ {pf_u - raw_u:+.3f} pΔE).
      <strong>Weighted means (clean=1.0, flagged=0.5):</strong> v5.6.0 <code>{w['v560']['paired_zone_de']:.3f}</code> → 0-Fit <code>{w['phys_0fit']['paired_zone_de']:.3f}</code> → Fitted <code>{w['phys_fit']['paired_zone_de']:.3f}</code> → LOOCV <code>{w['phys_loocv']['paired_zone_de']:.3f}</code>.
      <strong>Clean (16):</strong> v5.6.0 <code>{cl['v560']['paired_zone_de']:.2f}</code> → Fitted <code>{cl['phys_fit']['paired_zone_de']:.2f}</code> (LOOCV <code>{cl['phys_loocv']['paired_zone_de']:.2f}</code>).
      <strong>Flagged (7):</strong> v5.6.0 <code>{fl['v560']['paired_zone_de']:.2f}</code> → Fitted <code>{fl['phys_fit']['paired_zone_de']:.2f}</code> (LOOCV <code>{fl['phys_loocv']['paired_zone_de']:.2f}</code>).
    </p>
  </section>

  <section aria-labelledby="honest-heading">
    <h2 id="honest-heading">Visual QA &amp; Honest Engineering Assessment</h2>
    <div class="callout callout-ok">
      <strong>What genuinely worked:</strong> Pure datasheet Kodak Gold 200 physics with <strong>zero fitting</strong> (<code>paper_blend=0.0</code>, <code>ev=0.0</code>, <code>dir=0.25</code>) already beats <code>v5.6.0</code> (<strong>12.18 vs 13.06</strong>, 14W/5F/4L) and slightly edges Raw Digital (12.23), cutting chroma error from <code>9.70 → 8.64</code> without slashing saturation. With 9-param fitting, it beats <code>v5.6.0</code> on <strong>17/23 in-sample (−2.06 ΔE00)</strong> and <strong>15/23 out-of-sample LOOCV (−1.18 ΔE00)</strong> — including holding out the entire 6-photo wedding shoot (Fold 9: <code>15.27 vs 15.96</code>)!
    </div>
    <div class="callout">
      <strong>Critical Visual QA caveat (milky/lifted contrast from global EV + low paper_gamma):</strong> Inspecting contact sheets reveals that <code>ev_offset = +0.59 EV</code> plus <code>paper_gamma = 0.825</code> (near lower bound 0.80) lifts shadow floors (<code>-6 EV → 0.131 sRGB</code>) and flattens contrast on already well-exposed photos (<code>#3 liverpool +0.64</code>, <code>#9 af_gold_02 +2.12</code>, <code>#15 bunker_sea +1.50</code>, <code>#19 coastal_house +0.89</code>, <code>#23 mountain_river +0.76</code>). Roughly <strong>~0.66 ΔE00 in-sample (~0.22–0.28 LOOCV)</strong> is genuine spectral/tonal shape gain (check <code>ev_aligned_de</code>: <code>9.76 → 9.09</code>, LOOCV <code>9.54</code>), while ~1.4 ΔE00 came from fixing the suite's <code>−6.5 L*</code> average exposure deficit (driven heavily by the 6 overexposed <code>reddit_1ec3qdl</code> wedding film scans at +1.36 EV).
    </div>
    <p>
      <strong>Recommendation before Portra 400 / CineStill 800T rollout:</strong> Keep the hybrid baked WGPU architecture — it is rock-solid (<strong>156× faster than CPU</strong>, <code>0.0000 ΔE</code> CPU/WGPU parity, <code>0.19 ΔE</code> at 33³ and <code>0.05 ΔE</code> at 65³). Before baking Gold 200 into the live app, <strong>tighten the fit objective / bounds to prevent milky shadow lift</strong>: lock <code>ev_offset</code> to source-balanced weighting or <code>ev_aligned_de</code>, constrain <code>paper_gamma ≥ 0.92</code> (or keep <code>paper_blend</code> closer to <code>0.0–0.35</code> with filmic black anchor), then visually compare side-by-side again before expanding to Portra 400 and CineStill 800T.
    </p>
  </section>

  <section aria-labelledby="chart-heading">
    <h2 id="chart-heading">Per-Pair Comparison Chart (Best → Worst by Physics Fitted)</h2>
    <div class="card">
      {bar_svg}
    </div>
  </section>

  <section aria-labelledby="sweep-heading">
    <h2 id="sweep-heading">Zero-Fit Paper Sweep &amp; Fitted 9 Physical Parameters</h2>
    <div tabindex="0" role="region" aria-labelledby="sweep-cap" class="table-wrapper">
      <table>
        <caption id="sweep-cap" hidden>Zero-fit paper sweep metrics across 23 scorable pairs</caption>
        <thead>
          <tr><th>Configuration</th><th class="num">w_pΔE</th><th class="num">u_pΔE</th><th class="num">w_evΔE</th><th class="num">w_cΔE</th><th class="num">w_dL*</th><th class="num">w_da*/db*</th><th class="num">vs v5.6.0</th></tr>
        </thead>
        <tbody>{"".join(sweep_trs)}</tbody>
      </table>
    </div>
    <div tabindex="0" role="region" aria-labelledby="param-cap" class="table-wrapper">
      <table>
        <caption id="param-cap" hidden>Fitted 9 physical parameters for Kodak Gold 200</caption>
        <thead>
          <tr><th>Parameter</th><th class="num">Fitted</th><th class="num">Default</th><th class="num">Bounds</th><th class="num">LOOCV Range</th><th>Physical Interpretation</th></tr>
        </thead>
        <tbody>{"".join(param_trs)}</tbody>
      </table>
    </div>
    <details>
      <summary>12-Fold Grouped-by-Source-Page LOOCV Breakdown (all 12 folds)</summary>
      <div tabindex="0" role="region" aria-label="12-fold LOOCV table" class="table-wrapper">
        <table>
          <thead><tr><th>Fold</th><th>Held-Out Source</th><th class="num">LOOCV pΔE</th><th class="num">v5.6.0 pΔE</th><th>Δ vs v5.6.0</th><th class="num">ev</th><th class="num">blend</th><th class="num">dir</th><th class="num">pgamma</th></tr></thead>
          <tbody>{"".join(fold_trs)}</tbody>
        </table>
      </div>
    </details>
    <details>
      <summary>Datasheet Calibration Diagnostics (EmulsionModel · {_esc(data['winning_optical_paper']['paper_name'])})</summary>
      <div tabindex="0" role="region" aria-label="Calibration diagnostics" class="table-wrapper">
        <table>
          <thead><tr><th>Diagnostic</th><th>Value</th></tr></thead>
          <tbody>{diag_items}</tbody>
        </table>
      </div>
    </details>
  </section>

  <section aria-labelledby="parity-heading">
    <h2 id="parity-heading">WGPU Timings, 33³ vs 65³ vs Direct Parity &amp; DR Wedge</h2>
    <div tabindex="0" role="region" aria-label="WGPU parity and timing table" class="table-wrapper">
      <table>
        <thead>
          <tr><th>Test Photo</th><th class="num">WGPU Direct</th><th class="num">Bake+Apply 33³</th><th class="num">Bake+Apply 65³</th><th class="num">33³ ΔE (mean/max)</th><th class="num">65³ ΔE (mean/max)</th><th class="num">CPU vs WGPU</th><th class="num">pΔE (dir/33/65)</th></tr>
        </thead>
        <tbody>{"".join(parity_trs)}</tbody>
      </table>
    </div>
    <div class="two-col">
      <div class="card">
        <h3>−6..+4 EV Neutral Ramp DR Wedge (Fitted Params)</h3>
        {dr_svg}
      </div>
      <div class="card">
        <h3>DR Wedge Invariant Checks</h3>
        <p><span class="badge {'b-ok' if dr['passed'] else 'b-crit'}">{'✓ PASS' if dr['passed'] else '✕ FAIL'}</span> Monotonic print + film-base HDR curves, 10.0 EV span in both modes.</p>
        <div tabindex="0" role="region" aria-label="DR wedge metrics" class="table-wrapper">
          <table>
            <thead><tr><th>Mode</th><th class="num">DR (EV)</th><th class="num">Hi Slope</th><th class="num">Sh Slope</th><th class="num">SW (+2.47..+3.32)</th><th class="num">−6 / 0 / +4 EV</th></tr></thead>
            <tbody>
              <tr><th scope="row">Print sRGB</th><td class="num">{dr['print_srgb']['dr_stops']:.1f}</td><td class="num">{dr['print_srgb']['hi_slope']:.4f}</td><td class="num">{dr['print_srgb']['sh_slope']:.4f}</td><td class="num">{dr['print_srgb']['superwhite_span_247_332']:.4f}</td><td class="num mono">{dr['print_srgb']['y_at_m6ev']:.3f} / {dr['print_srgb']['y_at_0ev']:.3f} / {dr['print_srgb']['y_at_p4ev']:.3f}</td></tr>
              <tr><th scope="row">Film-Base sRGB</th><td class="num">{dr['base_srgb']['dr_stops']:.1f}</td><td class="num">{dr['base_srgb']['hi_slope']:.4f}</td><td class="num">{dr['base_srgb']['sh_slope']:.4f}</td><td class="num">{dr['base_srgb']['superwhite_span_247_332']:.4f}</td><td class="num mono">{dr['base_srgb']['y_at_m6ev']:.3f} / {dr['base_srgb']['y_at_0ev']:.3f} / {dr['base_srgb']['y_at_p4ev']:.3f}</td></tr>
              <tr><th scope="row">Print linear</th><td class="num">{dr['print_lin']['dr_stops']:.1f}</td><td class="num">{dr['print_lin']['hi_slope']:.4f}</td><td class="num">{dr['print_lin']['sh_slope']:.4f}</td><td class="num">{dr['print_lin']['superwhite_span_247_332']:.4f}</td><td class="num mono">{dr['print_lin']['y_at_m6ev']:.3f} / {dr['print_lin']['y_at_0ev']:.3f} / {dr['print_lin']['y_at_p4ev']:.3f}</td></tr>
              <tr><th scope="row">Film-Base linear</th><td class="num">{dr['base_lin']['dr_stops']:.1f}</td><td class="num">{dr['base_lin']['hi_slope']:.4f}</td><td class="num">{dr['base_lin']['sh_slope']:.4f}</td><td class="num">{dr['base_lin']['superwhite_span_247_332']:.4f}</td><td class="num mono">{dr['base_lin']['y_at_m6ev']:.3f} / {dr['base_lin']['y_at_0ev']:.3f} / {dr['base_lin']['y_at_p4ev']:.3f}</td></tr>
            </tbody>
          </table>
        </div>
        <p class="row-sub">Mid-range (−4..+3 EV) max RGB channel spread (sRGB neutrality): Print <code>{dr['print_mid_max_rgb_spread']:.4f}</code> · Film-base <code>{dr['base_mid_max_rgb_spread']:.4f}</code> (slight residual tint from non-zero fitted <code>wb_shift_r_log=-0.030</code> / <code>wb_shift_b_log=+0.012</code>).</p>
      </div>
    </div>
    <div class="two-col">
      <div>
        <h3>Per-Source-Page Breakdown</h3>
        <div tabindex="0" role="region" aria-label="Per source page metrics" class="table-wrapper">
          <table>
            <thead><tr><th>Source Page</th><th class="num">n</th><th class="num">Raw</th><th class="num">v5.6</th><th class="num">0-Fit</th><th class="num">Fit</th><th class="num">LOO</th><th>Δ</th></tr></thead>
            <tbody>{_agg_trs(data['per_source_page'], is_url=True)}</tbody>
          </table>
        </div>
      </div>
      <div>
        <h3>Per-Scene-Bucket Breakdown</h3>
        <div tabindex="0" role="region" aria-label="Per scene bucket metrics" class="table-wrapper">
          <table>
            <thead><tr><th>Scene Bucket</th><th class="num">n</th><th class="num">Raw</th><th class="num">v5.6</th><th class="num">0-Fit</th><th class="num">Fit</th><th class="num">LOO</th><th>Δ</th></tr></thead>
            <tbody>{_agg_trs(data['per_scene_bucket'], is_url=False)}</tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <section aria-labelledby="gallery-heading">
    <h2 id="gallery-heading">All 24 Gold 200 Examples — Ordered BEST → WORST (Physics Fitted pΔE)</h2>
    <div class="filter-bar" role="group" aria-label="Filter comparison pairs">
      <button type="button" class="filter-btn" data-filter="all" aria-pressed="true">All ({len(data['pairs'])})</button>
      <button type="button" class="filter-btn" data-filter="improved" aria-pressed="false">Improved vs v5.6.0 ({cnt_imp})</button>
      <button type="button" class="filter-btn" data-filter="clean" aria-pressed="false">Clean ({cnt_clean})</button>
      <button type="button" class="filter-btn" data-filter="flagged" aria-pressed="false">Flagged ({cnt_flagged})</button>
      <button type="button" class="filter-btn" data-filter="regressed" aria-pressed="false">Regressed ({cnt_reg})</button>
      <span class="filter-count" id="filter-count" aria-live="polite">Showing {len(data['pairs'])} of {len(data['pairs'])} pairs</span>
    </div>
    <div id="pair-list">
      {pair_cards_html}
    </div>
    <h2 id="excluded-heading">Excluded Diagnostic Pair (#24 — Not Scored or Fitted)</h2>
    <div id="excluded-list">
      {excluded_cards_html}
    </div>
  </section>
</main>

<script>
(() => {{
  const buttons = Array.from(document.querySelectorAll('.filter-btn'));
  const cards = Array.from(document.querySelectorAll('.pair-card'));
  const countEl = document.getElementById('filter-count');
  const total = cards.length;

  function applyFilter(mode) {{
    let shown = 0;
    for (const card of cards) {{
      const g = card.dataset.group;
      const st = card.dataset.status;
      const match =
        mode === 'all' ||
        (mode === 'improved' && g !== 'excluded' && st === 'improved') ||
        (mode === 'regressed' && g !== 'excluded' && st === 'regressed') ||
        (mode === 'clean' && g === 'clean') ||
        (mode === 'flagged' && g === 'flagged');
      card.hidden = !match;
      if (match) shown += 1;
    }}
    for (const btn of buttons) {{
      btn.setAttribute('aria-pressed', String(btn.dataset.filter === mode));
    }}
    if (countEl) countEl.textContent = `Showing ${{shown}} of ${{total}} pairs`;
  }}

  for (const btn of buttons) {{
    btn.addEventListener('click', () => applyFilter(btn.dataset.filter || 'all'));
  }}

  // Populate responsive stacked-table labels from thead text automatically.
  for (const table of document.querySelectorAll('table')) {{
    const headers = Array.from(table.querySelectorAll('thead th')).map(th => th.textContent.trim());
    if (!headers.length) continue;
    for (const tr of table.querySelectorAll('tbody tr')) {{
      const cells = Array.from(tr.children);
      cells.forEach((cell, i) => {{
        if (cell.tagName === 'TD' && headers[i]) cell.setAttribute('data-label', headers[i]);
      }});
    }}
  }}
}})();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    build_report(data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
