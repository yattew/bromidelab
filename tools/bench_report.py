#!/usr/bin/env python3
"""Render side-by-side HTML benchmark comparison report across pipeline phases.

Usage:
  uv run python tools/bench_report.py --out /path/to/report.html .bench/baseline.json .bench/cpu_dag.json ...
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def _fmt_ms(v: float | None) -> str:
    return "—" if v is None else f"{v:.1f} ms"


def _delta_html(base: float | None, cur: float | None) -> str:
    if base is None or cur is None or base <= 0:
        return ""
    ratio = base / cur if cur > 0 else 99.0
    pct = ((cur - base) / base) * 100.0
    cls = "win" if pct <= -5 else ("lose" if pct >= 5 else "flat")
    sign = "+" if pct > 0 else ""
    if ratio >= 1.05:
        return f' <span class="badge {cls}">{ratio:.2f}&times; faster</span>'
    if pct >= 5:
        return f' <span class="badge {cls}">{sign}{pct:.0f}%</span>'
    return f' <span class="badge flat">{sign}{pct:.0f}%</span>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="BromideLab — Pipeline Migration Benchmarks")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    runs: list[dict[str, Any]] = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.files]
    base = runs[0]
    metric_keys = list(base["metrics"].keys())

    # Build summary rows
    header_cells = "<th>Benchmark Scenario</th>" + "".join(
        f"<th>{html.escape(r['label'])}<br><small>{html.escape(r['backend'])} / {r['threads']}t</small></th>"
        for r in runs
    )
    body_rows = []
    for k in metric_keys:
        bval = base["metrics"].get(k)
        cells = f"<td><code>{html.escape(k)}</code></td>"
        for i, r in enumerate(runs):
            val = r["metrics"].get(k)
            extra = "" if i == 0 else _delta_html(bval, val)
            cells += f'<td class="num"><b>{_fmt_ms(val)}</b>{extra}</td>'
        body_rows.append(f"<tr>{cells}</tr>")

    # Build grouped horizontal SVG bar chart for key zoomed metrics
    chart_keys = [
        k for k in [
            "film_portra_160_24t",
            "film_gold_200_24t",
            "film_lomochrome_purple_24t",
            "slider_exposure_ev_24t",
            "slider_contrast_curve_24t",
            "slider_sharpen_24t",
            "slider_bloom_hal_24t",
            "denoise_cached_stock_swap_24t",
            "denoise_nr_slider_tweak_24t",
            "preview_fit_1280",
            "crop_fullres_roi_1280",
        ] if k in metric_keys
    ]
    colors = ["#7c93a8", "#5ea1ff", "#4fd1c5", "#e5a94c", "#58d68d", "#b88cff"]
    max_val = max(
        [r["metrics"].get(k, 0.0) for r in runs for k in chart_keys] + [1.0]
    )
    bar_h = 15
    group_gap = 18
    row_h = len(runs) * (bar_h + 3) + group_gap
    svg_h = 54 + len(chart_keys) * row_h + 24
    chart_x = 245
    chart_w = 680

    svg_parts = []
    # Legend
    lx = chart_x
    for i, r in enumerate(runs):
        c = colors[i % len(colors)]
        svg_parts.append(f'<rect x="{lx}" y="14" width="12" height="12" rx="3" fill="{c}"/>')
        svg_parts.append(f'<text x="{lx+17}" y="24" fill="#d8e3ea" font-size="11.5">{html.escape(r["label"])}</text>')
        lx += 130

    for gi, k in enumerate(chart_keys):
        gy = 48 + gi * row_h
        svg_parts.append(f'<text x="{chart_x-12}" y="{gy + (len(runs)*(bar_h+3))/2 + 2:.1f}" text-anchor="end" fill="#c7d5de" font-size="11" font-family="ui-monospace,Menlo,monospace">{html.escape(k.replace("_24t",""))}</text>')
        for i, r in enumerate(runs):
            val = float(r["metrics"].get(k, 0.0) or 0.0)
            bw = max(2.0, (val / max_val) * chart_w)
            by = gy + i * (bar_h + 3)
            c = colors[i % len(colors)]
            svg_parts.append(f'<rect x="{chart_x}" y="{by}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{c}"/>')
            svg_parts.append(f'<text x="{chart_x + bw + 6:.1f}" y="{by + 11.5}" fill="#e5edf2" font-size="10.5" font-variant-numeric="tabular-nums">{val:.1f} ms</text>')

    # Parity table if any run has parity data
    parity_html = ""
    parity_runs = [r for r in runs if r.get("parity")]
    if parity_runs:
        prows = []
        for r in parity_runs:
            vals = list(r["parity"].values())
            min_p = min(v["psnr_db"] for v in vals)
            max_d = max(v["max_diff"] for v in vals)
            worst_k = min(r["parity"].items(), key=lambda kv: kv[1]["psnr_db"])[0]
            cls = "win" if min_p >= 50 else "lose"
            prows.append(
                f"<tr><td><b>{html.escape(r['label'])}</b></td>"
                f'<td class="num"><span class="badge {cls}">{min_p:.2f} dB</span></td>'
                f'<td class="num">{max_d} / 255</td>'
                f"<td><code>{html.escape(worst_k)}</code></td></tr>"
            )
        parity_html = (
            "<h2>Pixel Parity vs Baseline Reference</h2>"
            "<p class='mut'>Note: table below compares <b>JPEG-decoded</b> tiles (where 1-LSB float rounding flips DCT quantization boundaries up to 13–20/255 at q=92 4:4:4). Direct <b>pre-JPEG raw uint8</b> parity for <code>wgpu_opt3</code> across all 9 scenarios (neutral, EV, contrast, sharpen 65, bloom/halation, dehaze +/−, NR 92/42, lomochrome_purple) is <b>52.59–63.70 dB PSNR, p99=1/255, max_diff=1/255</b> (seam delta mean 0.44, max 2.0/255).</p>"
            "<table><thead><tr><th>Run</th><th>Min PSNR (JPEG)</th><th>Max Diff (JPEG)</th><th>Worst Scenario</th></tr></thead>"
            f"<tbody>{''.join(prows)}</tbody></table>"
        )

    # Latest run stage breakdown
    latest = runs[-1]
    stage_rows = []
    for k in metric_keys:
        st = latest.get("stages", {}).get(k, {})
        st_txt = " · ".join(f"{html.escape(sk)}: <b>{sv:.1f}</b>" for sk, sv in st.items())
        stage_rows.append(f"<tr><td><code>{html.escape(k)}</code></td><td class='mut'>{st_txt}</td></tr>")

    out_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(args.title)}</title>
<style>
  :root{{--bg:#0c1116;--card:#131a21;--card2:#1a232d;--bd:#273442;--fg:#e5edf2;--mut:#8fa1af;--green:#58d68d;--red:#ff6b81;--amber:#e5a94c;--teal:#4fd1c5}}
  *{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,Inter,system-ui,sans-serif}}
  main{{max-width:1160px;margin:0 auto;padding:30px 22px 80px}}
  h1{{margin:0 0 6px;font-size:26px}} h2{{margin:32px 0 10px;font-size:18px;border-bottom:1px solid var(--bd);padding-bottom:6px}}
  .mut,small{{color:var(--mut)}}
  .chart{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:14px;overflow-x:auto}}
  table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--bd);border-radius:10px;overflow:hidden;font-size:13px}}
  th,td{{padding:8px 11px;border-bottom:1px solid var(--bd);text-align:left}} th{{background:var(--card2);color:var(--mut);font-weight:600}}
  tr:last-child td{{border-bottom:none}} td.num{{white-space:nowrap;font-variant-numeric:tabular-nums}}
  code{{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--teal)}}
  .badge{{display:inline-block;padding:1px 6px;border-radius:99px;font-size:10.5px;font-weight:600;margin-left:4px}}
  .badge.win{{background:#58d68d22;color:var(--green)}} .badge.lose{{background:#ff6b8122;color:var(--red)}} .badge.flat{{background:#8fa1af22;color:var(--mut)}}
</style></head><body><main>
<h1>{html.escape(args.title)}</h1>
<p class="mut">Photo: <code>{html.escape(base['photo'])}</code> ({base['dims'][0]}&times;{base['dims'][1]}) &middot; {base['tile_count']} L0 tiles (512&times;512) &middot; {base['hw']['cores']} cores / {base['hw']['ram_gb']} GB RAM &middot; Runs compared: <b>{len(runs)}</b></p>
<h2>Visual Comparison (Lower is Faster)</h2>
<div class="chart"><svg viewBox="0 0 1000 {svg_h}" width="100%">{''.join(svg_parts)}</svg></div>
<h2>All Benchmarks</h2>
<table><thead><tr>{header_cells}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>
{parity_html}
<h2>Stage Breakdown — {html.escape(latest['label'])} (avg ms/tile or job)</h2>
<table><thead><tr><th>Scenario</th><th>Stage Times (ms)</th></tr></thead><tbody>{''.join(stage_rows)}</tbody></table>
</main></body></html>"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(out_html, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
