#!/usr/bin/env python3
"""Build self-contained interactive HTML report for the Gold Negative Joy Study.

Reads R1/R2 study metrics, blind keys, judge scores, renders, and scanner strips
dynamically and emits a single standalone HTML file with zero external dependencies.
"""

from __future__ import annotations

import base64
import html
import io
import json
import pathlib
from typing import Any

from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
STUDY_DIR = REPO_ROOT / ".bench" / "gold_joy_study"
OUT_HTML = pathlib.Path(
    "/Users/yattew/.gemini/antigravity-cli/brain/"
    "abb9136f-35a5-4b0f-93b1-5ac1d046744c/gold-negative-joy-study-results.html"
)

VARIANT_ORDER = [
    "V0_neutral",
    "V1_gold_current",
    "V2_physics_unchained",
    "V3_hybrid_finish",
    "V4_sunlit_punch",
    "V5_editorial_calm",
    "V6_legacy_tuned",
]
JUDGED_VARIANTS = VARIANT_ORDER[1:]

VARIANT_LABELS = {
    "V0_neutral": "Camera Neutral",
    "V1_gold_current": "Gold Current",
    "V2_physics_unchained": "Physics Unchained",
    "V3_hybrid_finish": "Hybrid Finish",
    "V4_sunlit_punch": "Sunlit Punch",
    "V5_editorial_calm": "Editorial Calm",
    "V6_legacy_tuned": "Legacy Tuned",
}

SCANNER_ORDER = [
    "neutral",
    "flat",
    "matte",
    "warm_matte",
    "lustre",
    "gloss",
    "cinema",
]

SCANNER_LABELS = {
    "neutral": "Neutral",
    "flat": "Flat",
    "matte": "Matte",
    "warm_matte": "Warm Matte",
    "lustre": "Lustre",
    "gloss": "Gloss",
    "cinema": "Cinema",
}

HERO_SHORT_LABELS = {
    "06_olympus_em1mk2_colorchecker_20mp": "ColorChecker",
    "walk_night_warm_street_DSC05925": "Night Warm Street",
    "walk_vivid_orange_flowers_DSC05955": "Vivid Orange Flowers",
    "walk_playground_person_shadow_DSC06007": "Playground Person",
    "walk_green_foliage_butterfly_DSC06047": "Green Foliage",
    "walk_white_building_overcast_DSC06055": "White Building",
}


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def encode_image_data_uri(
    path: pathlib.Path,
    *,
    max_long_edge: int | None = None,
    max_width: int | None = None,
    quality: int = 76,
) -> tuple[str, int, int]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = 1.0
        if max_long_edge is not None and max(w, h) > max_long_edge:
            scale = min(scale, max_long_edge / max(w, h))
        if max_width is not None and w > max_width:
            scale = min(scale, max_width / w)
        if scale < 1.0:
            nw = max(1, round(w * scale))
            nh = max(1, round(h * scale))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        out_w, out_h = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", out_w, out_h


def unblind_round(round_dir: pathlib.Path, scene_groups: dict[str, str]) -> dict[str, Any]:
    metrics = load_json(round_dir / "study_metrics.json")
    blind_keys = load_json(round_dir / "blind_keys.json")
    judge_a = load_json(round_dir / "judge_a.json")
    judge_b = load_json(round_dir / "judge_b.json")

    scores_by_variant: dict[str, list[float]] = {v: [] for v in JUDGED_VARIANTS}
    core_scores: dict[str, list[float]] = {v: [] for v in JUDGED_VARIANTS}
    walk_scores: dict[str, list[float]] = {v: [] for v in JUDGED_VARIANTS}
    wins: dict[str, int] = {v: 0 for v in JUDGED_VARIANTS}
    worsts: dict[str, int] = {v: 0 for v in JUDGED_VARIANTS}
    hard_fails: dict[str, int] = {v: 0 for v in JUDGED_VARIANTS}
    per_scene_judged: dict[str, dict[str, Any]] = {}

    for scene_id, letter_to_variant in blind_keys.items():
        grp = scene_groups.get(scene_id, "walk")
        scene_out: dict[str, Any] = {
            "scores": {},
            "judge_a": {},
            "judge_b": {},
            "hard_fails": {},
            "best": [],
            "worst": [],
            "notes": {},
        }
        for v in JUDGED_VARIANTS:
            scene_out["hard_fails"][v] = []

        for judge_name, judge_data in (("judge_a", judge_a), ("judge_b", judge_b)):
            sj = judge_data["scenes"].get(scene_id, {})
            note = sj.get("note", "")
            if note:
                scene_out["notes"][judge_name] = note
            best_letter = sj.get("best")
            worst_letter = sj.get("worst")
            if best_letter and best_letter in letter_to_variant:
                bv = letter_to_variant[best_letter]
                wins[bv] += 1
                scene_out["best"].append(bv)
            if worst_letter and worst_letter in letter_to_variant:
                wv = letter_to_variant[worst_letter]
                worsts[wv] += 1
                scene_out["worst"].append(wv)

            for letter, score in sj.get("scores", {}).items():
                v = letter_to_variant.get(letter)
                if not v:
                    continue
                fscore = float(score)
                scene_out[judge_name][v] = fscore
                scores_by_variant[v].append(fscore)
                if grp == "core":
                    core_scores[v].append(fscore)
                else:
                    walk_scores[v].append(fscore)

            for letter, flags in sj.get("hard_fails", {}).items():
                v = letter_to_variant.get(letter)
                if not v:
                    continue
                if flags:
                    hard_fails[v] += len(flags)
                    for fl in flags:
                        if fl not in scene_out["hard_fails"][v]:
                            scene_out["hard_fails"][v].append(fl)

        for v in JUDGED_VARIANTS:
            vals = []
            if v in scene_out["judge_a"]:
                vals.append(scene_out["judge_a"][v])
            if v in scene_out["judge_b"]:
                vals.append(scene_out["judge_b"][v])
            if vals:
                scene_out["scores"][v] = round(sum(vals) / len(vals), 2)

        per_scene_judged[scene_id] = scene_out

    summary: dict[str, dict[str, Any]] = {}
    for v in JUDGED_VARIANTS:
        all_s = scores_by_variant[v]
        cs = core_scores[v]
        ws = walk_scores[v]
        summary[v] = {
            "mean": round(sum(all_s) / len(all_s), 2) if all_s else 0.0,
            "core_mean": round(sum(cs) / len(cs), 2) if cs else 0.0,
            "walk_mean": round(sum(ws) / len(ws), 2) if ws else 0.0,
            "wins": wins[v],
            "worsts": worsts[v],
            "hard_fails": hard_fails[v],
        }

    return {
        "metrics": metrics,
        "summary": summary,
        "per_scene": per_scene_judged,
        "scanners_a": judge_a.get("scanners", {}),
        "scanners_b": judge_b.get("scanners", {}),
    }


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def safe_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def svg_grouped_scores(r1_sum: dict[str, Any], r2_sum: dict[str, Any]) -> str:
    width, height = 680, 290
    pad_l, pad_r, pad_t, pad_b = 148, 48, 28, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    row_h = plot_h / len(JUDGED_VARIANTS)
    bar_h = 11
    gap = 3
    min_x, max_x = 0.0, 10.0

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="R1 versus R2 mean blind score per variant">',
        f'<text x="{pad_l}" y="16" class="chart-legend-txt">R1 vs R2 Mean Blind Score (0–10)</text>',
        f'<rect x="{width - 170}" y="6" width="11" height="11" rx="2" class="bar-r1"/>',
        f'<text x="{width - 154}" y="15" class="chart-legend-txt">R1</text>',
        f'<rect x="{width - 115}" y="6" width="11" height="11" rx="2" class="bar-r2"/>',
        f'<text x="{width - 99}" y="15" class="chart-legend-txt">R2</text>',
    ]
    for tick in range(0, 11, 2):
        x = pad_l + (tick - min_x) / (max_x - min_x) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" class="chart-grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - 14}" text-anchor="middle" class="chart-axis">{tick}</text>')

    for idx, v in enumerate(JUDGED_VARIANTS):
        y_center = pad_t + idx * row_h + row_h / 2
        y1 = y_center - bar_h - gap / 2
        y2 = y_center + gap / 2
        s1 = r1_sum[v]["mean"]
        s2 = r2_sum[v]["mean"]
        w1 = max(2.0, (s1 / max_x) * plot_w)
        w2 = max(2.0, (s2 / max_x) * plot_w)
        is_win = v == "V2_physics_unchained"
        cls2 = "bar-win" if is_win else "bar-r2"
        lines.append(f'<text x="{pad_l - 10}" y="{y_center + 4:.1f}" text-anchor="end" class="chart-label">{esc(VARIANT_LABELS[v])}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y1:.1f}" width="{w1:.1f}" height="{bar_h}" rx="3" class="bar-r1"/>')
        lines.append(f'<text x="{pad_l + w1 + 5:.1f}" y="{y1 + 9.5:.1f}" class="chart-val">{s1:.2f}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y2:.1f}" width="{w2:.1f}" height="{bar_h}" rx="3" class="{cls2}"/>')
        lines.append(f'<text x="{pad_l + w2 + 5:.1f}" y="{y2 + 9.5:.1f}" class="chart-val chart-val-strong">{s2:.2f}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def svg_hard_fails(r1_sum: dict[str, Any], r2_sum: dict[str, Any]) -> str:
    width, height = 680, 240
    pad_l, pad_r, pad_t, pad_b = 148, 44, 28, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    row_h = plot_h / len(JUDGED_VARIANTS)
    bar_h = 9
    gap = 2
    max_val = max(
        max(r1_sum[v]["hard_fails"], r2_sum[v]["hard_fails"]) for v in JUDGED_VARIANTS
    )
    max_val = max(max_val, 10)

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="R1 versus R2 hard fail counts per variant">',
        f'<text x="{pad_l}" y="16" class="chart-legend-txt">Hard-Fail Flags (Lower Is Better)</text>',
        f'<rect x="{width - 170}" y="6" width="11" height="11" rx="2" class="bar-r1"/>',
        f'<text x="{width - 154}" y="15" class="chart-legend-txt">R1</text>',
        f'<rect x="{width - 115}" y="6" width="11" height="11" rx="2" class="bar-fail"/>',
        f'<text x="{width - 99}" y="15" class="chart-legend-txt">R2</text>',
    ]
    for tick in range(0, max_val + 1, 5):
        x = pad_l + (tick / max_val) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" class="chart-grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - 10}" text-anchor="middle" class="chart-axis">{tick}</text>')

    for idx, v in enumerate(JUDGED_VARIANTS):
        y_center = pad_t + idx * row_h + row_h / 2
        y1 = y_center - bar_h - gap / 2
        y2 = y_center + gap / 2
        f1 = r1_sum[v]["hard_fails"]
        f2 = r2_sum[v]["hard_fails"]
        w1 = (f1 / max_val) * plot_w if f1 else 2.0
        w2 = (f2 / max_val) * plot_w if f2 else 2.0
        lines.append(f'<text x="{pad_l - 10}" y="{y_center + 4:.1f}" text-anchor="end" class="chart-label">{esc(VARIANT_LABELS[v])}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y1:.1f}" width="{w1:.1f}" height="{bar_h}" rx="2" class="bar-r1"/>')
        lines.append(f'<text x="{pad_l + w1 + 5:.1f}" y="{y1 + 8:.1f}" class="chart-val">{f1}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y2:.1f}" width="{w2:.1f}" height="{bar_h}" rx="2" class="bar-fail"/>')
        lines.append(f'<text x="{pad_l + w2 + 5:.1f}" y="{y2 + 8:.1f}" class="chart-val chart-val-strong">{f2}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def svg_core_vs_walk(r2_sum: dict[str, Any]) -> str:
    width, height = 680, 250
    pad_l, pad_r, pad_t, pad_b = 148, 48, 28, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    row_h = plot_h / len(JUDGED_VARIANTS)
    bar_h = 10
    gap = 2
    max_x = 10.0

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="R2 Core 10 versus Walk 10 mean blind scores">',
        f'<text x="{pad_l}" y="16" class="chart-legend-txt">R2 Core 10 vs Walk 10 Split</text>',
        f'<rect x="{width - 210}" y="6" width="11" height="11" rx="2" class="bar-teal"/>',
        f'<text x="{width - 194}" y="15" class="chart-legend-txt">Core 10</text>',
        f'<rect x="{width - 125}" y="6" width="11" height="11" rx="2" class="bar-win"/>',
        f'<text x="{width - 109}" y="15" class="chart-legend-txt">Walk 10</text>',
    ]
    for tick in range(0, 11, 2):
        x = pad_l + (tick / max_x) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" class="chart-grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" class="chart-axis">{tick}</text>')

    for idx, v in enumerate(JUDGED_VARIANTS):
        y_center = pad_t + idx * row_h + row_h / 2
        y1 = y_center - bar_h - gap / 2
        y2 = y_center + gap / 2
        c_val = r2_sum[v]["core_mean"]
        w_val = r2_sum[v]["walk_mean"]
        wc = (c_val / max_x) * plot_w
        ww = (w_val / max_x) * plot_w
        lines.append(f'<text x="{pad_l - 10}" y="{y_center + 4:.1f}" text-anchor="end" class="chart-label">{esc(VARIANT_LABELS[v])}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y1:.1f}" width="{wc:.1f}" height="{bar_h}" rx="2" class="bar-teal"/>')
        lines.append(f'<text x="{pad_l + wc + 5:.1f}" y="{y1 + 8.5:.1f}" class="chart-val">{c_val:.2f}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y2:.1f}" width="{ww:.1f}" height="{bar_h}" rx="2" class="bar-win"/>')
        lines.append(f'<text x="{pad_l + ww + 5:.1f}" y="{y2 + 8.5:.1f}" class="chart-val chart-val-strong">{w_val:.2f}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def svg_scanner_de00(sep: dict[str, dict[str, float]]) -> str:
    width, height = 680, 260
    pad_l, pad_r, pad_t, pad_b = 128, 48, 28, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    scanners = [s for s in SCANNER_ORDER if s != "neutral"]
    row_h = plot_h / len(scanners)
    bar_h = 11
    gap = 3
    cur = sep.get("current", {})
    bold = sep.get("bold", {})
    max_x = max(8.0, max(list(cur.values()) + list(bold.values()), default=8.0) * 1.1)

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Scanner delta E 2000 separation from Neutral">',
        f'<text x="{pad_l}" y="16" class="chart-legend-txt">Mean ΔE00 Separation vs Neutral</text>',
        f'<rect x="{width - 190}" y="6" width="11" height="11" rx="2" class="bar-r1"/>',
        f'<text x="{width - 174}" y="15" class="chart-legend-txt">Current</text>',
        f'<rect x="{width - 110}" y="6" width="11" height="11" rx="2" class="bar-win"/>',
        f'<text x="{width - 94}" y="15" class="chart-legend-txt">Bold</text>',
    ]
    step = 2
    tick = 0
    while tick <= int(max_x) + 1:
        if tick <= max_x:
            x = pad_l + (tick / max_x) * plot_w
            lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" class="chart-grid"/>')
            lines.append(f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" class="chart-axis">{tick}</text>')
        tick += step

    for idx, s in enumerate(scanners):
        y_center = pad_t + idx * row_h + row_h / 2
        y1 = y_center - bar_h - gap / 2
        y2 = y_center + gap / 2
        cv = float(cur.get(s, 0.0))
        bv = float(bold.get(s, 0.0))
        wc = max(2.0, (cv / max_x) * plot_w)
        wb = max(2.0, (bv / max_x) * plot_w)
        lines.append(f'<text x="{pad_l - 10}" y="{y_center + 4:.1f}" text-anchor="end" class="chart-label">{esc(SCANNER_LABELS[s])}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y1:.1f}" width="{wc:.1f}" height="{bar_h}" rx="3" class="bar-r1"/>')
        lines.append(f'<text x="{pad_l + wc + 5:.1f}" y="{y1 + 9.5:.1f}" class="chart-val">{cv:.2f}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y2:.1f}" width="{wb:.1f}" height="{bar_h}" rx="3" class="bar-win"/>')
        lines.append(f'<text x="{pad_l + wb + 5:.1f}" y="{y2 + 9.5:.1f}" class="chart-val chart-val-strong">{bv:.2f}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_summary_table(r1_sum: dict[str, Any], r2_sum: dict[str, Any]) -> str:
    rows = []
    for v in JUDGED_VARIANTS:
        a = r1_sum[v]
        b = r2_sum[v]
        delta = b["mean"] - r2_sum["V1_gold_current"]["mean"]
        cls = ' class="row-winner"' if v == "V2_physics_unchained" else ""
        rows.append(
            f"<tr{cls}>"
            f'<th scope="row">{esc(VARIANT_LABELS[v])}</th>'
            f'<td data-label="R1 Mean">{a["mean"]:.2f}</td>'
            f'<td data-label="R2 Mean"><strong>{b["mean"]:.2f}</strong></td>'
            f'<td data-label="R2 Δ vs Current">{delta:+.2f}</td>'
            f'<td data-label="Core 10 (R2)">{b["core_mean"]:.2f}</td>'
            f'<td data-label="Walk 10 (R2)">{b["walk_mean"]:.2f}</td>'
            f'<td data-label="Wins (R2)">{b["wins"]}</td>'
            f'<td data-label="Worsts (R2)">{b["worsts"]}</td>'
            f'<td data-label="Hard Fails (R1→R2)">{a["hard_fails"]} → {b["hard_fails"]}</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def build_params_table(params: dict[str, Any]) -> str:
    variant_keys = [
        "V2_physics_unchained",
        "V3_hybrid_finish",
        "V4_sunlit_punch",
        "V5_editorial_calm",
        "V6_legacy_tuned",
    ]
    all_fields: list[str] = []
    for vk in variant_keys:
        for k in params.get(vk, {}).keys():
            if k not in all_fields:
                all_fields.append(k)
    rows = []
    for field in all_fields:
        cells = []
        for vk in variant_keys:
            val = params.get(vk, {}).get(field, "—")
            if isinstance(val, dict):
                val = json.dumps(val)
            cells.append(f'<td data-label="{esc(VARIANT_LABELS[vk])}"><code>{esc(val)}</code></td>')
        rows.append(f'<tr><th scope="row"><code>{esc(field)}</code></th>{"".join(cells)}</tr>')
    return "\n".join(rows)


def build_bold_scanner_table(params: dict[str, Any]) -> str:
    bold = params.get("bold_scanners", {})
    if not isinstance(bold, dict):
        return ""
    fields: list[str] = []
    for sc in SCANNER_ORDER:
        if sc in bold and isinstance(bold[sc], dict):
            for k in bold[sc].keys():
                if k not in fields:
                    fields.append(k)
    rows = []
    for sc in SCANNER_ORDER:
        if sc not in bold:
            continue
        cfg = bold[sc]
        if isinstance(cfg, dict):
            cells = "".join(
                f'<td data-label="{esc(f)}"><code>{esc(cfg.get(f, "—"))}</code></td>'
                for f in fields
            )
        else:
            cells = f'<td data-label="Value" colspan="{max(1, len(fields))}"><code>{esc(cfg)}</code></td>'
        rows.append(f'<tr><th scope="row">{esc(SCANNER_LABELS.get(sc, sc))}</th>{cells}</tr>')
    header_cells = "".join(f"<th><code>{esc(f)}</code></th>" for f in fields)
    return header_cells, "\n".join(rows)


def render_html(
    *,
    payload: dict[str, Any],
    r1_unblind: dict[str, Any],
    r2_unblind: dict[str, Any],
) -> str:
    r1_sum = r1_unblind["summary"]
    r2_sum = r2_unblind["summary"]
    v2_mean = r2_sum["V2_physics_unchained"]["mean"]
    v1_mean = r2_sum["V1_gold_current"]["mean"]
    v6_mean = r2_sum["V6_legacy_tuned"]["mean"]
    v5_r1 = r1_sum["V5_editorial_calm"]["mean"]
    v5_r2 = r2_sum["V5_editorial_calm"]["mean"]
    v2_gain = v2_mean - v1_mean
    v2_vs_v6 = v2_mean - v6_mean
    v2_walk_vs_v6 = r2_sum["V2_physics_unchained"]["walk_mean"] - r2_sum["V6_legacy_tuned"]["walk_mean"]
    v2_wins = r2_sum["V2_physics_unchained"]["wins"]
    v2_worsts = r2_sum["V2_physics_unchained"]["worsts"]
    v5_delta = abs(v5_r2 - v5_r1)

    sep = r2_unblind["metrics"].get("scanner_separation_de00_vs_neutral", {})
    bold_hdrs, bold_rows = build_bold_scanner_table(r2_unblind["metrics"].get("params", {}))
    sa = r2_unblind["scanners_a"]
    sb = r2_unblind["scanners_b"]

    hero_buttons = []
    for idx, sid in enumerate(payload["hero_ids"]):
        lbl = HERO_SHORT_LABELS.get(sid, sid)
        active = "true" if idx == 0 else "false"
        hero_buttons.append(
            f'<button type="button" class="pill-btn scanner-pick" data-hero="{esc(sid)}" aria-pressed="{active}">{esc(lbl)}</button>'
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Gold Negative Joy Study — Comparative Results</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: light-dark(#f6f3ee, #13110e);
  --surface: light-dark(#ffffff, #1d1915);
  --surface-2: light-dark(#ece6dc, #27221c);
  --border: light-dark(#d8cfc2, #3a322a);
  --text: light-dark(#241f1a, #f2ede6);
  --muted: light-dark(#645a4f, #aba092);
  --accent: light-dark(#a66213, #e8a449);
  --accent-soft: light-dark(rgba(166,98,19,0.12), rgba(232,164,73,0.18));
  --teal: light-dark(#1e6b6b, #57b5b5);
  --green: light-dark(#2d6a40, #69bd82);
  --green-soft: light-dark(rgba(45,106,64,0.12), rgba(105,189,130,0.18));
  --red: light-dark(#a6342c, #e06d64);
  --red-soft: light-dark(rgba(166,52,44,0.12), rgba(224,109,100,0.18));
  --radius: 12px;
  --font: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #13110e;
    --surface: #1d1915;
    --surface-2: #27221c;
    --border: #3a322a;
    --text: #f2ede6;
    --muted: #aba092;
    --accent: #e8a449;
    --accent-soft: rgba(232,164,73,0.18);
    --teal: #57b5b5;
    --green: #69bd82;
    --green-soft: rgba(105,189,130,0.18);
    --red: #e06d64;
    --red-soft: rgba(224,109,100,0.18);
  }}
}}
* {{ box-sizing: border-box; }}
html {{
  scrollbar-color: var(--border) var(--bg);
  background: var(--bg);
  color: var(--text);
  font-family: var(--font);
  line-height: 1.5;
}}
@supports not (scrollbar-color: auto) {{
  ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
  ::-webkit-scrollbar-track {{ background: var(--bg); }}
  ::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 999px; }}
}}
body {{
  margin: 0;
  padding: 0 0 48px;
  background: var(--bg);
  color: var(--text);
}}
.container {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 20px 18px 0;
}}
.page-header {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 12px;
  margin-bottom: 18px;
}}
.eyebrow {{
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  font-weight: 700;
  margin: 0 0 4px;
}}
h1 {{
  font-size: clamp(1.5rem, 2.6vw, 2.15rem);
  line-height: 1.15;
  margin: 0;
  letter-spacing: -0.02em;
}}
.subtitle {{
  margin: 6px 0 0;
  color: var(--muted);
  font-size: 0.95rem;
}}
.meta-badges {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 999px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
}}
.badge-win {{ background: var(--green-soft); color: var(--green); border-color: var(--green); }}
.badge-fail {{ background: var(--red-soft); color: var(--red); border-color: var(--red); }}
.badge-accent {{ background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }}

/* Accessible Tabs */
[role="tablist"] {{
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 20px;
  overflow-x: auto;
}}
[role="tab"] {{
  position: relative;
  appearance: none;
  background: transparent;
  border: 0;
  color: var(--muted);
  font: inherit;
  font-size: 0.92rem;
  font-weight: 600;
  padding: 12px 14px;
  cursor: pointer;
  white-space: nowrap;
  border-radius: 8px 8px 0 0;
}}
[role="tab"]:hover {{ color: var(--text); background: var(--surface-2); }}
[role="tab"][aria-selected="true"] {{ color: var(--accent); }}
[role="tab"][aria-selected="true"]::after {{
  content: "";
  position: absolute;
  inset-inline: 10px;
  inset-block-end: 0;
  border-block-end: 3px solid var(--accent);
}}
[role="tab"]:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: -2px;
}}
[role="tabpanel"] {{
  padding: 0;
  margin: 0;
  border: 0;
  background: transparent;
}}
.panel-inner {{
  display: flex;
  flex-direction: column;
  gap: 18px;
}}

/* Cards & Grid */
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
}}
.hero-card {{
  background: linear-gradient(135deg, var(--surface) 0%, var(--surface-2) 100%);
  border: 1px solid var(--accent);
}}
.hero-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin-top: 14px;
}}
.kpi {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}}
.kpi-label {{
  font-size: 12px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}}
.kpi-value {{
  font-size: 1.5rem;
  font-weight: 800;
  margin: 4px 0 2px;
  color: var(--text);
}}
.kpi-value.accent {{ color: var(--accent); }}
.kpi-value.green {{ color: var(--green); }}
.kpi-sub {{
  font-size: 12px;
  color: var(--muted);
}}
.callout {{
  border-left: 4px solid var(--teal);
  background: var(--surface-2);
  padding: 14px 16px;
  border-radius: 0 10px 10px 0;
  font-size: 0.94rem;
}}
.callout strong {{ color: var(--text); }}
.charts-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px;
}}
.chart-card h3 {{
  margin: 0 0 8px;
  font-size: 1rem;
}}
.chart-svg {{
  width: 100%;
  height: auto;
  display: block;
}}
.chart-grid {{ stroke: var(--border); stroke-dasharray: 3 3; }}
.chart-axis {{ fill: var(--muted); font-size: 11px; }}
.chart-label {{ fill: var(--text); font-size: 12px; font-weight: 600; }}
.chart-legend-txt {{ fill: var(--muted); font-size: 11px; font-weight: 600; }}
.chart-val {{ fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }}
.chart-val-strong {{ fill: var(--text); font-weight: 700; }}
.bar-r1 {{ fill: var(--muted); opacity: 0.55; }}
.bar-r2 {{ fill: var(--accent); }}
.bar-win {{ fill: var(--green); }}
.bar-teal {{ fill: var(--teal); }}
.bar-fail {{ fill: var(--red); }}

/* Responsive Tables */
.table-wrapper {{
  container-type: inline-size;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
}}
.table-wrapper:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
  font-variant-numeric: tabular-nums;
}}
caption {{
  text-align: left;
  font-weight: 700;
  padding: 12px 14px;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
}}
thead th {{
  position: sticky;
  top: 0;
  background: var(--surface-2);
  color: var(--text);
  font-weight: 700;
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
tbody th {{
  position: sticky;
  left: 0;
  background: var(--surface);
  text-align: left;
  padding: 9px 12px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
tbody td {{
  padding: 9px 12px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
tr.row-winner th, tr.row-winner td {{
  background: var(--green-soft);
}}
@container (width < 680px) {{
  table, thead, tbody, tr, th, td {{ display: block; }}
  thead {{ display: none; }}
  tbody tr {{
    border-bottom: 2px solid var(--border);
    padding: 8px 10px;
  }}
  tbody th {{
    position: static;
    border: 0;
    padding: 4px 0 6px;
    font-size: 0.95rem;
    color: var(--accent);
  }}
  tbody td {{
    border: 0;
    padding: 3px 0;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    white-space: normal;
  }}
  tbody td::before {{
    content: attr(data-label);
    color: var(--muted);
    font-weight: 600;
  }}
}}

/* Buttons / Pills */
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}}
.pill-btn {{
  appearance: none;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
  font: inherit;
  font-size: 0.82rem;
  font-weight: 600;
  padding: 6px 11px;
  border-radius: 999px;
  cursor: pointer;
}}
.pill-btn:hover {{ border-color: var(--accent); }}
.pill-btn[aria-pressed="true"] {{
  background: var(--accent);
  border-color: var(--accent);
  color: #13110e;
}}
.pill-btn:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}

/* Scene Strip */
.scene-strip {{
  display: flex;
  gap: 8px;
  overflow-x: auto;
  padding: 4px 2px 8px;
}}
.scene-chip {{
  flex: 0 0 auto;
  text-align: left;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 10px;
  padding: 7px 10px;
  cursor: pointer;
  min-width: 148px;
}}
.scene-chip[aria-pressed="true"] {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.scene-chip-title {{
  font-size: 0.8rem;
  font-weight: 700;
  display: block;
}}
.scene-chip-sub {{
  font-size: 0.72rem;
  color: var(--muted);
  display: block;
  margin-top: 2px;
}}

/* Split Comparison Stage */
.stage-wrap {{
  display: flex;
  justify-content: center;
  background: #0d0b09;
  border-radius: 12px;
  border: 1px solid var(--border);
  padding: 10px;
}}
.compare-stage {{
  position: relative;
  width: 100%;
  max-width: 820px;
  max-height: 70vh;
  overflow: hidden;
  border-radius: 8px;
  --wipe: 50%;
  background: #0d0b09;
}}
.compare-stage img {{
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
  user-select: none;
  pointer-events: none;
}}
.compare-left-wrap {{
  position: absolute;
  inset: 0;
  clip-path: inset(0 calc(100% - var(--wipe)) 0 0);
}}
.compare-divider {{
  position: absolute;
  top: 0;
  bottom: 0;
  left: var(--wipe);
  width: 2px;
  background: #ffffff;
  box-shadow: 0 0 8px rgba(0,0,0,0.65);
  pointer-events: none;
  transform: translateX(-1px);
}}
.compare-label {{
  position: absolute;
  top: 10px;
  padding: 4px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  background: rgba(19,17,14,0.78);
  color: #f2ede6;
  border: 1px solid rgba(255,255,255,0.22);
  pointer-events: none;
}}
.compare-label.left {{ left: 10px; }}
.compare-label.right {{ right: 10px; }}
.compare-slider {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  background: transparent;
  cursor: ew-resize;
  appearance: none;
  --slider-progress: 50%;
}}
.compare-slider:focus-visible {{
  outline: 3px solid var(--accent);
  outline-offset: -3px;
}}
.compare-slider::-webkit-slider-runnable-track {{
  background: transparent;
  height: 100%;
}}
.compare-slider::-webkit-slider-thumb {{
  appearance: none;
  width: 22px;
  height: 44px;
  border-radius: 999px;
  background: var(--accent);
  border: 2px solid #ffffff;
  box-shadow: 0 2px 10px rgba(0,0,0,0.55);
  margin-top: 0;
}}
.compare-slider::-moz-range-track {{
  background: transparent;
  height: 100%;
}}
.compare-slider::-moz-range-thumb {{
  width: 22px;
  height: 44px;
  border-radius: 999px;
  background: var(--accent);
  border: 2px solid #ffffff;
  box-shadow: 0 2px 10px rgba(0,0,0,0.55);
}}

.telemetry-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
}}
.tel-box {{
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 0.85rem;
}}
.tel-title {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  margin-bottom: 4px;
}}
.contact-row {{
  display: grid;
  grid-template-columns: repeat(7, minmax(105px, 1fr));
  gap: 8px;
  overflow-x: auto;
}}
.contact-tile {{
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 4px;
  cursor: pointer;
  color: var(--text);
  text-align: left;
}}
.contact-tile[aria-pressed="true"] {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.contact-tile img {{
  width: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  border-radius: 5px;
  display: block;
}}
.contact-tile-meta {{
  font-size: 11px;
  padding: 4px 2px 2px;
  display: flex;
  justify-content: space-between;
  gap: 4px;
  font-weight: 600;
}}

/* All-20 Grid */
.cards-20 {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(330px, 1fr));
  gap: 14px;
}}
.scene-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px;
  cursor: pointer;
  text-align: left;
  color: var(--text);
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.scene-card:hover {{ border-color: var(--accent); }}
.scene-card:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}
.strip-4up {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 4px;
}}
.strip-4up figure {{
  margin: 0;
}}
.strip-4up img {{
  width: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  border-radius: 4px;
  display: block;
}}
.strip-4up figcaption {{
  font-size: 10px;
  color: var(--muted);
  text-align: center;
  margin-top: 2px;
}}
.scanner-img {{
  width: 100%;
  height: auto;
  border-radius: 8px;
  border: 1px solid var(--border);
  display: block;
}}
.small-note {{
  font-size: 0.85rem;
  color: var(--muted);
  margin: 0;
}}
code {{
  font-family: var(--mono);
  font-size: 0.84em;
  background: var(--surface-2);
  padding: 1px 5px;
  border-radius: 4px;
}}
</style>
</head>
<body>
<div class="container">
  <header class="page-header">
    <div>
      <p class="eyebrow">BromideLab Comparative Evaluation</p>
      <h1>Gold Negative Joy Study — R1 &amp; R2 Results</h1>
      <p class="subtitle">20 RAW scenes (10 Core Multi-Cam + 10 Photo Walk), 7 variants, 2 blind judges, and 7-scanner overhaul.</p>
    </div>
    <div class="meta-badges">
      <span class="badge badge-win">Winner: Physics Unchained ({v2_mean:.2f}/10)</span>
      <span class="badge badge-accent">+{v2_gain:.2f} vs Gold Current</span>
      <span class="badge">Zero New Shader Code</span>
    </div>
  </header>

  <div role="tablist" aria-label="Study report sections">
    <button type="button" role="tab" id="tab-overview" aria-selected="true" aria-controls="panel-overview" tabindex="0">Overview &amp; Verdict</button>
    <button type="button" role="tab" id="tab-inspector" aria-selected="false" aria-controls="panel-inspector" tabindex="-1">Interactive Inspector</button>
    <button type="button" role="tab" id="tab-grid" aria-selected="false" aria-controls="panel-grid" tabindex="-1">All-20 Grid</button>
    <button type="button" role="tab" id="tab-scanners" aria-selected="false" aria-controls="panel-scanners" tabindex="-1">Scanner Overhaul</button>
    <button type="button" role="tab" id="tab-params" aria-selected="false" aria-controls="panel-params" tabindex="-1">Parameter Diffs &amp; Next Steps</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <section role="tabpanel" id="panel-overview" aria-labelledby="tab-overview">
    <div class="panel-inner">
      <div class="card hero-card">
        <p class="eyebrow">R2 Blind Verdict</p>
        <h2 style="margin:0;font-size:1.4rem;">Physics Unchained — {v2_mean:.2f}/10 (+{v2_gain:.2f} over Gold Current)</h2>
        <p class="subtitle">Won {v2_wins}/20 judge picks with {v2_worsts} worsts and zero new shader code.</p>
        <div class="hero-kpi-grid">
          <div class="kpi">
            <div class="kpi-label">Physics Unchained (R2)</div>
            <div class="kpi-value green">{v2_mean:.2f}/10</div>
            <div class="kpi-sub">Up from {r1_sum["V2_physics_unchained"]["mean"]:.2f} in R1</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Gain vs Gold Current</div>
            <div class="kpi-value accent">+{v2_gain:.2f}</div>
            <div class="kpi-sub">{v1_mean:.2f} → {v2_mean:.2f} mean score</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Physics vs Legacy Tuned</div>
            <div class="kpi-value">+{v2_vs_v6:.2f}</div>
            <div class="kpi-sub">+{v2_walk_vs_v6:.2f} on tough Walk 10</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Judge Repeatability</div>
            <div class="kpi-value">{v5_delta:.2f}</div>
            <div class="kpi-sub">Editorial Calm: {v5_r1:.2f} (R1) vs {v5_r2:.2f} (R2)</div>
          </div>
        </div>
      </div>

      <div class="callout">
        <strong>Do we even need physics? Yes.</strong> Pure physics (<code>Physics Unchained</code>, {v2_mean:.2f}) beat tuned legacy (<code>Legacy Tuned</code>, {v6_mean:.2f}) by <strong>+{v2_vs_v6:.2f}</strong> overall and <strong>+{v2_walk_vs_v6:.2f}</strong> on tough Walk 10 night, flower, and backlit frames. Legacy Tuned still scored <strong>{r2_sum["V6_legacy_tuned"]["core_mean"]:.2f}</strong> on Core 10 daylight frames, showing legacy remains strong for subtle neutral looks.
      </div>

      <div class="charts-grid">
        <div class="card chart-card">
          <h3>Mean Blind Score (R1 vs R2)</h3>
          {svg_grouped_scores(r1_sum, r2_sum)}
        </div>
        <div class="card chart-card">
          <h3>Hard-Fail Flags (R1 → R2)</h3>
          {svg_hard_fails(r1_sum, r2_sum)}
        </div>
      </div>

      <div class="card chart-card">
        <h3>Core 10 vs Walk 10 Breakdown (R2)</h3>
        {svg_core_vs_walk(r2_sum)}
      </div>

      <div tabindex="0" role="region" aria-labelledby="tbl-summary-cap" class="table-wrapper">
        <table>
          <caption id="tbl-summary-cap">R1 + R2 Unblinded Summary (20 RAWs × 2 Judges)</caption>
          <thead>
            <tr>
              <th>Variant</th>
              <th>R1 Mean</th>
              <th>R2 Mean</th>
              <th>R2 Δ vs Current</th>
              <th>Core 10 (R2)</th>
              <th>Walk 10 (R2)</th>
              <th>Wins (R2)</th>
              <th>Worsts (R2)</th>
              <th>Hard Fails (R1→R2)</th>
            </tr>
          </thead>
          <tbody>
            {build_summary_table(r1_sum, r2_sum)}
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: INTERACTIVE INSPECTOR -->
  <section role="tabpanel" id="panel-inspector" aria-labelledby="tab-inspector" hidden="until-found">
    <div class="panel-inner">
      <div class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="toolbar">
          <span class="small-note" style="font-weight:700;">Filter:</span>
          <button type="button" class="pill-btn filter-btn" data-filter="all" aria-pressed="true">All 20</button>
          <button type="button" class="pill-btn filter-btn" data-filter="core" aria-pressed="false">Core Multi-Cam 10</button>
          <button type="button" class="pill-btn filter-btn" data-filter="walk" aria-pressed="false">Photo Walk 10</button>
          <button type="button" class="pill-btn filter-btn" data-filter="hero" aria-pressed="false">Hero Scanners 6</button>
        </div>
        <div id="scene-strip" class="scene-strip" aria-label="Scene selector"></div>
        <div class="toolbar" style="justify-content:space-between;">
          <div class="toolbar">
            <span class="small-note" style="font-weight:700;">Left:</span>
            <button type="button" class="pill-btn left-btn" data-v="V0_neutral" aria-pressed="false">Camera Neutral</button>
            <button type="button" class="pill-btn left-btn" data-v="V1_gold_current" aria-pressed="true">Gold Current</button>
          </div>
          <div class="toolbar" id="right-picker">
            <span class="small-note" style="font-weight:700;">Right (keys 0–6):</span>
          </div>
        </div>
      </div>

      <div class="stage-wrap">
        <div id="compare-stage" class="compare-stage">
          <img id="img-right" alt="Right comparison variant">
          <div class="compare-left-wrap">
            <img id="img-left" alt="Left comparison variant">
          </div>
          <div class="compare-divider" aria-hidden="true"></div>
          <span id="lbl-left" class="compare-label left">Gold Current</span>
          <span id="lbl-right" class="compare-label right">Physics Unchained</span>
          <input id="wipe-slider" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Comparison wipe position" aria-valuetext="50% split">
        </div>
      </div>

      <div id="telemetry-grid" class="telemetry-grid"></div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong style="font-size:0.9rem;">All-7 Contact Row (click any tile to set Right)</strong>
          <span id="active-scene-meta" class="small-note"></span>
        </div>
        <div id="contact-row" class="contact-row"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: ALL-20 GRID -->
  <section role="tabpanel" id="panel-grid" aria-labelledby="tab-grid" hidden="until-found">
    <div class="panel-inner">
      <div class="card">
        <h2 style="margin:0 0 4px;font-size:1.1rem;">All 20 Scenes — Sorted by Gain (Physics Unchained − Gold Current)</h2>
        <p class="small-note">Click any card to inspect full-size in the split viewer. Weakest scenes appear at the bottom without hiding regressions.</p>
      </div>
      <div id="cards-20" class="cards-20"></div>
    </div>
  </section>

  <!-- TAB 4: SCANNER OVERHAUL -->
  <section role="tabpanel" id="panel-scanners" aria-labelledby="tab-scanners" hidden="until-found">
    <div class="panel-inner">
      <div class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="toolbar">
          <span class="small-note" style="font-weight:700;">Hero Scene:</span>
          {"".join(hero_buttons)}
        </div>
        <h3 id="scanner-title" style="margin:0;font-size:1rem;">R2 Scanner Sheet: CURRENT vs BOLD (7 Columns)</h3>
        <img id="scanner-r2-img" class="scanner-img" alt="R2 scanner comparison sheet">
      </div>

      <div class="card" style="display:flex;flex-direction:column;gap:10px;">
        <h3 style="margin:0;font-size:1rem;">R1 vs R2 ColorChecker Evolution</h3>
        <p class="small-note">R1 before-fix strip showed overshoot on Lustre/Gloss/Cinema (sunburnt hand tint). R2 calmed skin tone while preserving clear separation.</p>
        <img id="scanner-r1-cc-img" class="scanner-img" alt="R1 ColorChecker before-fix scanner sheet">
      </div>

      <div class="charts-grid">
        <div class="card chart-card">
          <h3>ΔE00 Separation vs Neutral</h3>
          {svg_scanner_de00(sep)}
        </div>
        <div class="card" style="display:flex;flex-direction:column;gap:10px;">
          <h3 style="margin:0;font-size:1rem;">Blind Judge Scanner Scores</h3>
          <div tabindex="0" role="region" aria-labelledby="tbl-scan-judge-cap" class="table-wrapper">
            <table>
              <caption id="tbl-scan-judge-cap">R2 Scanner Separability &amp; Usability</caption>
              <thead>
                <tr><th>Metric</th><th>Judge A</th><th>Judge B</th></tr>
              </thead>
              <tbody>
                <tr><th scope="row">Current Separability</th><td data-label="Judge A">{sa.get("current_separability", "—")}</td><td data-label="Judge B">{sb.get("current_separability", "—")}</td></tr>
                <tr><th scope="row">Bold Separability</th><td data-label="Judge A"><strong>{sa.get("bold_separability", "—")}</strong></td><td data-label="Judge B"><strong>{sb.get("bold_separability", "—")}</strong></td></tr>
                <tr><th scope="row">Bold Usability</th><td data-label="Judge A">{sa.get("bold_usability", "—")}</td><td data-label="Judge B">{sb.get("bold_usability", "—")}</td></tr>
              </tbody>
            </table>
          </div>
          <p class="small-note"><strong>Note:</strong> Bold cleanly splits Flat/Matte/Warm Matte from Lustre/Gloss/Cinema. Nudging Lustre, Gloss, and Cinema slightly further apart is recommended before shipping.</p>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: PARAMS & NEXT STEPS -->
  <section role="tabpanel" id="panel-params" aria-labelledby="tab-params" hidden="until-found">
    <div class="panel-inner">
      <div class="callout">
        <strong>Recommended Next Step (Zero Bloat):</strong> Promote <code>Physics Unchained</code> numbers directly to <code>gold_negative.json</code>, widen <code>paper_blend</code> / unlock <code>tone_shift</code> on C-41 and Cinema scanners (with a small nudge separating Lustre/Gloss/Cinema), and skip adding a complex finish layer.
      </div>

      <div tabindex="0" role="region" aria-labelledby="tbl-params-cap" class="table-wrapper">
        <table>
          <caption id="tbl-params-cap">Variant Parameter Diffs (from R2 study_metrics.json)</caption>
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Physics Unchained</th>
              <th>Hybrid Finish</th>
              <th>Sunlit Punch</th>
              <th>Editorial Calm</th>
              <th>Legacy Tuned</th>
            </tr>
          </thead>
          <tbody>
            {build_params_table(r2_unblind["metrics"].get("params", {}))}
          </tbody>
        </table>
      </div>

      <div tabindex="0" role="region" aria-labelledby="tbl-bold-cap" class="table-wrapper">
        <table>
          <caption id="tbl-bold-cap">Bold Scanner Configuration (from R2 study_metrics.json)</caption>
          <thead>
            <tr><th>Scanner</th>{bold_hdrs}</tr>
          </thead>
          <tbody>
            {bold_rows}
          </tbody>
        </table>
      </div>
    </div>
  </section>
</div>

<script>
const DATA = {safe_json(payload)};
(function() {{
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(tab, focusTab = false) {{
    tabs.forEach((t) => {{
      const sel = t === tab;
      t.setAttribute('aria-selected', sel ? 'true' : 'false');
      t.setAttribute('tabindex', sel ? '0' : '-1');
      const p = document.getElementById(t.getAttribute('aria-controls'));
      if (p) {{
        if (sel) p.removeAttribute('hidden');
        else p.setAttribute('hidden', 'until-found');
      }}
    }});
    if (focusTab) tab.focus();
  }}

  tabs.forEach((tab, idx) => {{
    tab.addEventListener('click', () => activateTab(tab));
    tab.addEventListener('keydown', (e) => {{
      let next = null;
      if (e.key === 'ArrowRight') next = tabs[(idx + 1) % tabs.length];
      else if (e.key === 'ArrowLeft') next = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (e.key === 'Home') next = tabs[0];
      else if (e.key === 'End') next = tabs[tabs.length - 1];
      if (next) {{
        e.preventDefault();
        activateTab(next, true);
      }}
    }});
  }});

  panels.forEach((panel) => {{
    panel.addEventListener('beforematch', () => {{
      const tab = document.getElementById(panel.getAttribute('aria-labelledby'));
      if (tab) activateTab(tab);
    }});
  }});

  let activeFilter = 'all';
  let activeSceneId = DATA.scenes[0].scene_id;
  let leftVar = 'V1_gold_current';
  let rightVar = 'V2_physics_unchained';

  const sceneStrip = document.getElementById('scene-strip');
  const rightPicker = document.getElementById('right-picker');
  const imgLeft = document.getElementById('img-left');
  const imgRight = document.getElementById('img-right');
  const lblLeft = document.getElementById('lbl-left');
  const lblRight = document.getElementById('lbl-right');
  const stage = document.getElementById('compare-stage');
  const slider = document.getElementById('wipe-slider');
  const telemetry = document.getElementById('telemetry-grid');
  const contactRow = document.getElementById('contact-row');
  const activeMeta = document.getElementById('active-scene-meta');

  DATA.variant_order.forEach((v, i) => {{
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'pill-btn right-btn';
    btn.dataset.v = v;
    btn.setAttribute('aria-pressed', v === rightVar ? 'true' : 'false');
    btn.textContent = i + ' ' + DATA.variant_labels[v];
    btn.addEventListener('click', () => {{ rightVar = v; renderInspector(); }});
    rightPicker.appendChild(btn);
  }});

  function syncSlider(val) {{
    slider.value = String(val);
    stage.style.setProperty('--wipe', val + '%');
    slider.style.setProperty('--slider-progress', val + '%');
    slider.setAttribute('aria-valuetext', val + '% split');
  }}
  slider.addEventListener('input', () => syncSlider(Number(slider.value)));
  syncSlider(50);

  document.querySelectorAll('.left-btn').forEach((btn) => {{
    btn.addEventListener('click', () => {{ leftVar = btn.dataset.v; renderInspector(); }});
  }});

  document.querySelectorAll('.filter-btn').forEach((btn) => {{
    btn.addEventListener('click', () => {{
      activeFilter = btn.dataset.filter;
      document.querySelectorAll('.filter-btn').forEach((b) =>
        b.setAttribute('aria-pressed', b === btn ? 'true' : 'false')
      );
      const list = filteredScenes();
      if (list.length && !list.some((s) => s.scene_id === activeSceneId)) {{
        activeSceneId = list[0].scene_id;
      }}
      renderInspector();
    }});
  }});

  document.addEventListener('keydown', (e) => {{
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    const idx = Number(e.key);
    if (e.key >= '0' && e.key <= '6' && idx >= 0 && idx < DATA.variant_order.length) {{
      rightVar = DATA.variant_order[idx];
      renderInspector();
    }}
  }});

  function filteredScenes() {{
    return DATA.scenes.filter((s) => {{
      if (activeFilter === 'core') return s.source_group === 'core';
      if (activeFilter === 'walk') return s.source_group === 'walk';
      if (activeFilter === 'hero') return s.is_hero_scanner;
      return true;
    }});
  }}

  function fmt(v, d = 2) {{
    return typeof v === 'number' ? v.toFixed(d) : '—';
  }}

  function renderInspector() {{
    const list = filteredScenes();
    sceneStrip.innerHTML = '';
    list.forEach((s) => {{
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'scene-chip';
      btn.setAttribute('aria-pressed', s.scene_id === activeSceneId ? 'true' : 'false');
      const gain = s.gain_v2_v1;
      const gtxt = (gain >= 0 ? '+' : '') + gain.toFixed(2);
      btn.innerHTML = '<span class="scene-chip-title">' + s.camera + '</span>' +
        '<span class="scene-chip-sub">' + s.bucket.replaceAll('_', ' ') + ' · Δ ' + gtxt + '</span>';
      btn.addEventListener('click', () => {{ activeSceneId = s.scene_id; renderInspector(); }});
      sceneStrip.appendChild(btn);
    }});

    document.querySelectorAll('.left-btn').forEach((b) =>
      b.setAttribute('aria-pressed', b.dataset.v === leftVar ? 'true' : 'false')
    );
    document.querySelectorAll('.right-btn').forEach((b) =>
      b.setAttribute('aria-pressed', b.dataset.v === rightVar ? 'true' : 'false')
    );

    const sc = DATA.scenes.find((s) => s.scene_id === activeSceneId) || DATA.scenes[0];
    stage.style.aspectRatio = sc.width + ' / ' + sc.height;
    imgLeft.src = sc.images[leftVar];
    imgRight.src = sc.images[rightVar];
    lblLeft.textContent = DATA.variant_labels[leftVar];
    lblRight.textContent = DATA.variant_labels[rightVar];
    activeMeta.textContent = sc.scene_id + ' (' + sc.width + '×' + sc.height + ')';

    const sl = sc.r2.scores[leftVar];
    const sr = sc.r2.scores[rightVar];
    const ml = sc.metrics[leftVar] || {{}};
    const mr = sc.metrics[rightVar] || {{}};
    const fl = sc.r2.hard_fails[leftVar] || [];
    const fr = sc.r2.hard_fails[rightVar] || [];
    const dScore = (typeof sl === 'number' && typeof sr === 'number') ? ((sr - sl >= 0 ? '+' : '') + (sr - sl).toFixed(2)) : '—';
    const noteA = sc.r2.notes.judge_a || '—';
    const noteB = sc.r2.notes.judge_b || '—';

    telemetry.innerHTML =
      '<div class="tel-box"><div class="tel-title">R2 Blind Score</div>' +
        '<div><strong>' + DATA.variant_labels[leftVar] + ':</strong> ' + (sl !== undefined ? sl.toFixed(2) : 'Unjudged') + '</div>' +
        '<div><strong>' + DATA.variant_labels[rightVar] + ':</strong> ' + (sr !== undefined ? sr.toFixed(2) : 'Unjudged') + ' (Δ ' + dScore + ')</div>' +
      '</div>' +
      '<div class="tel-box"><div class="tel-title">Right Metrics</div>' +
        '<div>p02 ' + fmt(mr.black_p02, 3) + ' · contrast ' + fmt(mr.contrast_p95_p05, 3) + '</div>' +
        '<div>chroma ' + fmt(mr.mean_chroma, 1) + ' · clip ' + fmt(mr.clip_hi_pct, 2) + '% · ΔE00 ' + fmt(mr.de00_vs_neutral, 2) + '</div>' +
      '</div>' +
      '<div class="tel-box"><div class="tel-title">Hard Fails</div>' +
        '<div>Left: ' + (fl.length ? fl.join(', ') : 'None') + '</div>' +
        '<div>Right: ' + (fr.length ? fr.join(', ') : 'None') + '</div>' +
      '</div>' +
      '<div class="tel-box"><div class="tel-title">Judge Notes</div>' +
        '<div><strong>A:</strong> ' + noteA + '</div>' +
        '<div><strong>B:</strong> ' + noteB + '</div>' +
      '</div>';

    contactRow.innerHTML = '';
    DATA.variant_order.forEach((v) => {{
      const tile = document.createElement('button');
      tile.type = 'button';
      tile.className = 'contact-tile';
      tile.setAttribute('aria-pressed', v === rightVar ? 'true' : 'false');
      const sVal = sc.r2.scores[v];
      tile.innerHTML = '<img src="' + sc.images[v] + '" alt="' + DATA.variant_labels[v] + '">' +
        '<div class="contact-tile-meta"><span>' + DATA.variant_labels[v].split(' ')[0] + '</span>' +
        '<span>' + (sVal !== undefined ? sVal.toFixed(1) : '—') + '</span></div>';
      tile.addEventListener('click', () => {{ rightVar = v; renderInspector(); }});
      contactRow.appendChild(tile);
    }});
  }}

  // Tab 3: All-20 Grid sorted descending by V2 - V1 gain
  const cards20 = document.getElementById('cards-20');
  const sortedScenes = [...DATA.scenes].sort((a, b) => b.gain_v2_v1 - a.gain_v2_v1);
  sortedScenes.forEach((s) => {{
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'scene-card';
    const g = s.gain_v2_v1;
    const gStr = (g >= 0 ? '+' : '') + g.toFixed(2);
    const badgeCls = g > 0.5 ? 'badge badge-win' : (g < 0 ? 'badge badge-fail' : 'badge');
    const s1 = s.r2.scores.V1_gold_current;
    const s2 = s.r2.scores.V2_physics_unchained;
    const s6 = s.r2.scores.V6_legacy_tuned;
    const f2 = (s.r2.hard_fails.V2_physics_unchained || []).join(', ');
    card.innerHTML =
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">' +
        '<strong style="font-size:0.88rem;">' + s.camera + '</strong>' +
        '<span class="' + badgeCls + '">' + gStr + '</span>' +
      '</div>' +
      '<div class="small-note">' + s.bucket.replaceAll('_', ' ') + ' · V1 ' + fmt(s1) + ' → V2 ' + fmt(s2) + ' · V6 ' + fmt(s6) + (f2 ? ' · ⚠ ' + f2 : '') + '</div>' +
      '<div class="strip-4up">' +
        '<figure><img src="' + s.images.V0_neutral + '" alt="Neutral"><figcaption>Neutral</figcaption></figure>' +
        '<figure><img src="' + s.images.V1_gold_current + '" alt="Current"><figcaption>Current</figcaption></figure>' +
        '<figure><img src="' + s.images.V2_physics_unchained + '" alt="Physics"><figcaption>Physics</figcaption></figure>' +
        '<figure><img src="' + s.images.V6_legacy_tuned + '" alt="Legacy"><figcaption>Legacy</figcaption></figure>' +
      '</div>';
    card.addEventListener('click', () => {{
      activeSceneId = s.scene_id;
      activeFilter = 'all';
      document.querySelectorAll('.filter-btn').forEach((b) =>
        b.setAttribute('aria-pressed', b.dataset.filter === 'all' ? 'true' : 'false')
      );
      activateTab(document.getElementById('tab-inspector'));
      renderInspector();
    }});
    cards20.appendChild(card);
  }});

  // Tab 4: Scanners
  const scannerImg = document.getElementById('scanner-r2-img');
  const scannerR1CC = document.getElementById('scanner-r1-cc-img');
  const scannerTitle = document.getElementById('scanner-title');
  scannerR1CC.src = DATA.r1_cc_strip;

  function setHero(hid) {{
    document.querySelectorAll('.scanner-pick').forEach((b) =>
      b.setAttribute('aria-pressed', b.dataset.hero === hid ? 'true' : 'false')
    );
    scannerImg.src = DATA.scanner_strips[hid];
    scannerTitle.textContent = 'R2 Scanner Sheet (' + (DATA.hero_labels[hid] || hid) + '): CURRENT vs BOLD';
  }}
  document.querySelectorAll('.scanner-pick').forEach((b) =>
    b.addEventListener('click', () => setHero(b.dataset.hero))
  );
  setHero(DATA.hero_ids[0]);

  renderInspector();
}})();
</script>
</body>
</html>
"""


def build_report(render_quality: int = 76, scanner_quality: int = 84) -> tuple[pathlib.Path, int, dict[str, int]]:
    manifest = load_json(STUDY_DIR / "raw_manifest.json")
    scenes_meta = manifest["scenes"]
    scene_groups = {s["scene_id"]: s["source_group"] for s in scenes_meta}

    r1_unblind = unblind_round(STUDY_DIR / "r1", scene_groups)
    r2_unblind = unblind_round(STUDY_DIR / "r2", scene_groups)

    r2_metrics = r2_unblind["metrics"]
    scenes_payload = []
    hero_ids: list[str] = []
    embed_renders = 0

    for sm in scenes_meta:
        sid = sm["scene_id"]
        if sm.get("is_hero_scanner"):
            hero_ids.append(sid)
        images: dict[str, str] = {}
        w_nat = int(sm["width"])
        h_nat = int(sm["height"])
        for v in VARIANT_ORDER:
            img_path = STUDY_DIR / "r2" / "renders" / sid / f"{v}.jpg"
            uri, rw, rh = encode_image_data_uri(img_path, max_long_edge=640, quality=render_quality)
            images[v] = uri
            if v == "V0_neutral":
                w_nat, h_nat = rw, rh
            embed_renders += 1
        r2_sj = r2_unblind["per_scene"][sid]
        s1 = r2_sj["scores"].get("V1_gold_current", 0.0)
        s2 = r2_sj["scores"].get("V2_physics_unchained", 0.0)
        scenes_payload.append({
            "scene_id": sid,
            "source_group": sm["source_group"],
            "bucket": sm["bucket"],
            "camera": sm["camera"],
            "width": w_nat,
            "height": h_nat,
            "is_hero_scanner": bool(sm.get("is_hero_scanner")),
            "images": images,
            "metrics": r2_metrics["per_scene"].get(sid, {}),
            "r2": r2_sj,
            "gain_v2_v1": round(s2 - s1, 2),
        })

    scanner_strips: dict[str, str] = {}
    for sid in hero_ids:
        sp = STUDY_DIR / "r2" / "scanner_strips" / f"{sid}_scanners.jpg"
        uri, _, _ = encode_image_data_uri(sp, max_width=1400, quality=scanner_quality)
        scanner_strips[sid] = uri

    r1_cc_path = STUDY_DIR / "r1" / "scanner_strips" / "06_olympus_em1mk2_colorchecker_20mp_scanners.jpg"
    r1_cc_uri, _, _ = encode_image_data_uri(r1_cc_path, max_width=1400, quality=scanner_quality)

    payload = {
        "variant_order": VARIANT_ORDER,
        "variant_labels": VARIANT_LABELS,
        "hero_ids": hero_ids,
        "hero_labels": HERO_SHORT_LABELS,
        "scenes": scenes_payload,
        "scanner_strips": scanner_strips,
        "r1_cc_strip": r1_cc_uri,
    }

    doc = render_html(payload=payload, r1_unblind=r1_unblind, r2_unblind=r2_unblind)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(doc, encoding="utf-8")
    size_bytes = OUT_HTML.stat().st_size
    counts = {
        "scenes": len(scenes_payload),
        "render_images": embed_renders,
        "r2_scanner_strips": len(scanner_strips),
        "r1_scanner_strips": 1,
    }
    return OUT_HTML, size_bytes, counts


def main() -> None:
    render_q, scanner_q = 76, 84
    out_path, size_bytes, counts = build_report(render_q, scanner_q)
    # Keep <= ~10 MB if needed by gently lowering JPEG quality.
    for rq, sq in ((68, 78), (60, 72)):
        if size_bytes <= 10 * 1024 * 1024:
            break
        render_q, scanner_q = rq, sq
        out_path, size_bytes, counts = build_report(render_q, scanner_q)
    mb = size_bytes / (1024 * 1024)
    print(f"Wrote {out_path} ({mb:.2f} MB, render_q={render_q}, scanner_q={scanner_q}, counts={counts})")


if __name__ == "__main__":
    main()
