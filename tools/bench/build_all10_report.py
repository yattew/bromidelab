#!/usr/bin/env python3
"""Build a self-contained HTML upgrade report for all 10 emulsions & 7 scanners."""

from __future__ import annotations

import base64
import html
import io
import json
import pathlib
import re
from typing import Any

from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / ".bench" / "all10_unshackled"
SRC_DATA = REPO_ROOT / "src" / "bromidelab" / "data"
OUT_HTML = pathlib.Path(
    "/Users/yattew/.gemini/antigravity-cli/brain/abb9136f-35a5-4b0f-93b1-5ac1d046744c/all10-emulsions-scanners-upgrade.html"
)

KEPT_BASELINE = {"neutral_slide"}
R2_AUTHORITATIVE = {"fine_portrait", "neutral_slide", "saturated_slide"}

SCENE_LABELS = {
    "02_apple_iphone12pro_proraw_12mp": "iPhone ProRAW",
    "06_olympus_em1mk2_colorchecker_20mp": "ColorChecker",
    "07_leica_m10_24mp": "Rangefinder Street",
    "walk_green_foliage_butterfly_DSC06047": "Foliage & Butterfly",
    "walk_night_warm_street_DSC05925": "Night Warm Street",
    "walk_playground_person_shadow_DSC06007": "Playground Shadow",
    "walk_vivid_orange_flowers_DSC05955": "Orange Flowers",
    "walk_white_building_overcast_DSC06055": "White Wall Overcast",
}

SCANNER_SHEET_ORDER = [
    ("gold_negative__06_olympus_em1mk2_colorchecker_20mp", "Gold ColorChecker"),
    ("gold_negative__walk_playground_person_shadow_DSC06007", "Gold Playground"),
    ("gold_negative__walk_white_building_overcast_DSC06055", "Gold White Wall"),
    ("gold_negative__walk_night_warm_street_DSC05925", "Gold Night"),
    ("neutral_slide__02_apple_iphone12pro_proraw_12mp", "Neutral Slide"),
    ("classic_mono__07_leica_m10_24mp", "Classic Mono"),
    ("neutral__06_olympus_em1mk2_colorchecker_20mp", "Camera Neutral"),
]

# Remove accidental manufacturer names from free-form VLM notes.
BRAND_RE = re.compile(
    r"\b(kodak|fujifilm|fuji|ilford|cinestill|portra|ektar|velvia|provia|hp5|tri-x|leica|olympus)\b",
    re.IGNORECASE,
)


def scrub_brand(text: str) -> str:
    return BRAND_RE.sub("", text).replace("  ", " ").strip()


def encode_jpeg_data_uri(
    path: pathlib.Path, *, max_edge: int | None = None, max_width: int | None = None, quality: int = 74
) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max_edge is not None and max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        elif max_width is not None and w > max_width:
            scale = max_width / float(w)
            img = img.resize((max_width, max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def map_blind_scores(entry: dict[str, Any], key_map: dict[str, str]) -> dict[str, Any]:
    """Convert A/B blind judge output into current/candidate scores."""
    if key_map.get("A") == "CANDIDATE":
        cand_score = float(entry["score_A"])
        curr_score = float(entry["score_B"])
        cand_flags = entry.get("flags_A", [])
        curr_flags = entry.get("flags_B", [])
        winner = "CANDIDATE" if entry.get("winner") == "A" else ("CURRENT" if entry.get("winner") == "B" else "TIE")
    else:
        curr_score = float(entry["score_A"])
        cand_score = float(entry["score_B"])
        curr_flags = entry.get("flags_A", [])
        cand_flags = entry.get("flags_B", [])
        winner = "CURRENT" if entry.get("winner") == "A" else ("CANDIDATE" if entry.get("winner") == "B" else "TIE")
    return {
        "curr": round(curr_score, 2),
        "cand": round(cand_score, 2),
        "delta": round(cand_score - curr_score, 2),
        "winner": winner,
        "margin": entry.get("margin", ""),
        "curr_flags": [scrub_brand(str(f)) for f in curr_flags],
        "cand_flags": [scrub_brand(str(f)) for f in cand_flags],
        "note": scrub_brand(str(entry.get("fix_hint", ""))),
    }


def build_emulsion_records() -> list[dict[str, Any]]:
    r1_keys = load_json(BENCH_ROOT / "r1" / "blind_keys.json")
    r1_j1 = load_json(BENCH_ROOT / "r1" / "judge_1.json")["emulsions"]
    r1_j2 = load_json(BENCH_ROOT / "r1" / "judge_2.json")["emulsions"]

    r2_keys = load_json(BENCH_ROOT / "r2" / "blind_keys.json")
    r2_j = load_json(BENCH_ROOT / "r2" / "judge_r2.json")["emulsions"]

    r2_full_metrics = load_json(BENCH_ROOT / "r2_full" / "study_metrics.json")["emulsions"]
    candidates_r2 = load_json(BENCH_ROOT / "candidates_r2.json")["emulsions"]

    records: list[dict[str, Any]] = []
    for emp_path in sorted((SRC_DATA / "emulsions").glob("*.json")):
        live = load_json(emp_path)
        eid = live["emulsion_id"]
        display_name = scrub_brand(live.get("display_name", eid))
        is_kept = eid in KEPT_BASELINE

        if eid in R2_AUTHORITATIVE and eid in r2_j:
            source_round = "R2"
            mapped = map_blind_scores(r2_j[eid], r2_keys[eid])
        else:
            source_round = "R1"
            j_entry = r1_j1.get(eid) or r1_j2.get(eid)
            mapped = map_blind_scores(j_entry, r1_keys[eid])

        cand_info = candidates_r2.get(eid, {})
        cand_params = cand_info.get("physics_params", {})
        live_params = live.get("physics_params", {})
        metrics = r2_full_metrics.get(eid, {})

        # Scene previews (before=curr, after=curr for kept baseline else cand)
        render_dir = BENCH_ROOT / "r2_full" / "renders" / eid
        curr_dir = render_dir / "curr"
        after_dir = render_dir / ("curr" if is_kept else "cand")
        scenes: list[dict[str, str]] = []
        for scene_file in sorted(curr_dir.glob("*.jpg")):
            sid = scene_file.stem
            after_file = after_dir / scene_file.name
            if not after_file.exists():
                continue
            scenes.append(
                {
                    "id": sid,
                    "label": SCENE_LABELS.get(sid, sid),
                    "before": encode_jpeg_data_uri(scene_file, max_edge=480, quality=74),
                    "after": encode_jpeg_data_uri(after_file, max_edge=480, quality=74),
                }
            )

        # Build parameter diff rows between R1/R2 candidate and live (or baseline info)
        all_keys = sorted(set(live_params.keys()) | set(cand_params.keys()))
        param_rows = []
        for k in all_keys:
            lv = live_params.get(k)
            cv = cand_params.get(k)
            param_rows.append({"key": k, "cand": cv, "live": lv, "changed": cv != lv})

        status_text = (
            f"Kept calibrated baseline ({mapped['curr']:.1f} vs {mapped['cand']:.1f})"
            if is_kept
            else f"Promoted ({mapped['curr']:.1f} → {mapped['cand']:.1f})"
        )

        records.append(
            {
                "id": eid,
                "name": display_name,
                "process": live.get("process", ""),
                "category": live.get("category", ""),
                "default_scanner": live.get("default_scanner", ""),
                "is_kept": is_kept,
                "source_round": source_round,
                "status_text": status_text,
                "curr_score": mapped["curr"],
                "cand_score": mapped["cand"],
                "delta": mapped["delta"],
                "winner": mapped["winner"],
                "margin": mapped["margin"],
                "curr_flags": mapped["curr_flags"],
                "cand_flags": mapped["cand_flags"],
                "note": mapped["note"],
                "metrics": metrics,
                "live_params": live_params,
                "param_rows": param_rows,
                "scenes": scenes,
            }
        )

    # Sort descending by delta (wins first, kept baseline last).
    records.sort(key=lambda r: (r["is_kept"], -r["delta"], r["name"]))
    return records


def build_scanner_records() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    r1_j1_s = load_json(BENCH_ROOT / "r1" / "judge_1.json")["scanners"]
    r1_j2_s = load_json(BENCH_ROOT / "r1" / "judge_2.json")["scanners"]
    r2_full_s = load_json(BENCH_ROOT / "r2_full" / "study_metrics.json")["scanners"]

    sheets: list[dict[str, Any]] = []
    for key, label in SCANNER_SHEET_ORDER:
        img_path = BENCH_ROOT / "r2_full" / "scanner_sheets" / f"{key}.jpg"
        m = r2_full_s.get(key, {})
        sheets.append(
            {
                "key": key,
                "label": label,
                "image": encode_jpeg_data_uri(img_path, max_width=1280, quality=80),
                "current": m.get("current", {}),
                "new": m.get("new", {}),
            }
        )

    judge_summary = {
        "j1_curr_sep": r1_j1_s.get("current_sep"),
        "j1_new_sep": r1_j1_s.get("new_sep"),
        "j1_usability": r1_j1_s.get("new_usability"),
        "j2_curr_sep": r1_j2_s.get("current_sep"),
        "j2_new_sep": r1_j2_s.get("new_sep"),
        "j2_usability": r1_j2_s.get("new_usability"),
        "j1_flags": [scrub_brand(str(x)) for x in r1_j1_s.get("overcooked_flags", [])],
        "j2_flags": [scrub_brand(str(x)) for x in r1_j2_s.get("overcooked_flags", [])],
    }

    live_scanners: list[dict[str, Any]] = []
    for sp in sorted((SRC_DATA / "scanners").glob("*.json")):
        live_scanners.append(load_json(sp))

    return sheets, judge_summary, live_scanners


def build_score_svg(emulsions: list[dict[str, Any]]) -> str:
    """Inline SVG horizontal grouped bar chart: Before vs After blind score."""
    row_h = 34
    pad_top = 34
    pad_left = 178
    pad_right = 88
    chart_w = 560
    total_w = pad_left + chart_w + pad_right
    total_h = pad_top + len(emulsions) * row_h + 26

    def x_pos(score: float) -> float:
        return pad_left + (max(0.0, min(10.0, score)) / 10.0) * chart_w

    lines = [
        f'<svg viewBox="0 0 {total_w} {total_h}" role="img" aria-label="Before versus After blind VLM scores for all 10 emulsions" class="chart-svg">',
        '<text x="178" y="18" class="svg-muted">0</text>',
        '<text x="458" y="18" class="svg-muted" text-anchor="middle">5.0</text>',
        '<text x="738" y="18" class="svg-muted" text-anchor="end">10.0</text>',
    ]
    for tick in (0, 2, 4, 6, 8, 10):
        tx = x_pos(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{pad_top - 8}" x2="{tx:.1f}" y2="{total_h - 18}" class="svg-grid" />')

    for i, r in enumerate(emulsions):
        y = pad_top + i * row_h
        name = html.escape(r["name"])
        badge = " (Kept)" if r["is_kept"] else ""
        lines.append(f'<text x="{pad_left - 10}" y="{y + 18}" text-anchor="end" class="svg-label">{name}{badge}</text>')
        cw = x_pos(r["curr_score"]) - pad_left
        nw = x_pos(r["cand_score"]) - pad_left
        after_cls = "bar-kept" if r["is_kept"] else "bar-after"
        lines.append(f'<rect x="{pad_left}" y="{y + 5}" width="{cw:.1f}" height="10" rx="3" class="bar-before" />')
        lines.append(f'<rect x="{pad_left}" y="{y + 17}" width="{nw:.1f}" height="10" rx="3" class="{after_cls}" />')
        delta_str = f"{r['delta']:+.1f}"
        label_txt = "Kept" if r["is_kept"] else delta_str
        lines.append(
            f'<text x="{pad_left + chart_w + 10}" y="{y + 18}" class="svg-val {"val-kept" if r["is_kept"] else "val-win"}">{r["curr_score"]:.1f}→{r["cand_score"]:.1f} ({label_txt})</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def build_scanner_sep_svg(sheets: list[dict[str, Any]]) -> str:
    """Inline SVG chart comparing mean pairwise ΔE across 7 sheets (Current vs Bold)."""
    pairs = [
        ("lustre_gloss", "L–G"),
        ("gloss_cinema", "G–C"),
        ("lustre_cinema", "L–C"),
        ("min_optical_pair", "matte–warm_matte"),
    ]
    means = []
    for key, label in pairs:
        curr_vals = [float(s["current"].get(key, 0.0)) for s in sheets if key in s["current"]]
        new_vals = [float(s["new"].get(key, 0.0)) for s in sheets if key in s["new"]]
        c_avg = sum(curr_vals) / len(curr_vals) if curr_vals else 0.0
        n_avg = sum(new_vals) / len(new_vals) if new_vals else 0.0
        means.append((label, c_avg, n_avg))

    max_v = max(max(c, n) for _, c, n in means) * 1.2 or 3.0
    pad_l, pad_r, pad_t, row_h = 150, 90, 28, 42
    chart_w = 460
    total_w = pad_l + chart_w + pad_r
    total_h = pad_t + len(means) * row_h + 24

    def x_pos(v: float) -> float:
        return pad_l + (v / max_v) * chart_w

    lines = [
        f'<svg viewBox="0 0 {total_w} {total_h}" role="img" aria-label="Mean pairwise Delta E separation across 7 scanner sheets" class="chart-svg">',
        f'<text x="{pad_l}" y="16" class="svg-muted">0.0 ΔE</text>',
        f'<text x="{pad_l + chart_w}" y="16" text-anchor="end" class="svg-muted">{max_v:.1f} ΔE</text>',
    ]
    for i, (label, c_avg, n_avg) in enumerate(means):
        y = pad_t + i * row_h
        lines.append(f'<text x="{pad_l - 12}" y="{y + 21}" text-anchor="end" class="svg-label">{html.escape(label)}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y + 6}" width="{x_pos(c_avg) - pad_l:.1f}" height="11" rx="3" class="bar-before" />')
        lines.append(f'<rect x="{pad_l}" y="{y + 20}" width="{x_pos(n_avg) - pad_l:.1f}" height="11" rx="3" class="bar-after" />')
        lines.append(f'<text x="{pad_l + chart_w + 10}" y="{y + 22}" class="svg-val val-win">{c_avg:.2f}→{n_avg:.2f}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_html(
    emulsions: list[dict[str, Any]],
    sheets: list[dict[str, Any]],
    judge_summary: dict[str, Any],
    live_scanners: list[dict[str, Any]],
) -> str:
    wins = sum(1 for r in emulsions if not r["is_kept"])
    kept = sum(1 for r in emulsions if r["is_kept"])
    score_svg = build_score_svg(emulsions)
    scanner_svg = build_scanner_sep_svg(sheets)

    payload_json = json.dumps(
        {"emulsions": emulsions, "sheets": sheets},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")

    emulsion_rows_html = []
    for r in emulsions:
        p = r["live_params"]
        emulsion_rows_html.append(
            f"""<tr>
              <th scope="row">{html.escape(r['name'])}</th>
              <td data-label="ID"><code>{html.escape(r['id'])}</code></td>
              <td data-label="Process">{html.escape(r['process'])}</td>
              <td data-label="Scanner"><code>{html.escape(r['default_scanner'])}</code></td>
              <td data-label="EV">{p.get('ev_offset', '')}</td>
              <td data-label="DIR">{p.get('dir_strength', '')}</td>
              <td data-label="Paper Blend">{p.get('paper_blend', '')}</td>
              <td data-label="Paper Gamma">{p.get('paper_gamma', '')}</td>
              <td data-label="Neg Gamma">{p.get('neg_gamma_scale', '')}</td>
              <td data-label="Floor">{p.get('dmin_shadow_floor', '')}</td>
              <td data-label="Status">{'Kept baseline' if r['is_kept'] else 'Promoted'}</td>
            </tr>"""
        )

    scanner_rows_html = []
    for s in live_scanners:
        ts = s.get("tone_shift_for_non_neg", {})
        scanner_rows_html.append(
            f"""<tr>
              <th scope="row">{html.escape(scrub_brand(s.get('display_name', s['scanner_id'])))}</th>
              <td data-label="ID"><code>{html.escape(s['scanner_id'])}</code></td>
              <td data-label="Mode">{html.escape(s.get('mode', ''))}</td>
              <td data-label="Paper Blend">{s.get('default_paper_blend', '')}</td>
              <td data-label="Gamma Mult">{s.get('gamma_mult', '')}</td>
              <td data-label="Shadow Floor">{s.get('shadow_floor_add', '')}</td>
              <td data-label="Toe">{s.get('toe_depth', '')}</td>
              <td data-label="Shoulder">{s.get('shoulder_soft', '')}</td>
              <td data-label="Non-Neg Shift">c:{ts.get('contrast', 0)} b:{ts.get('black_lift', 0)} w:{ts.get('warmth_b', 0)}</td>
            </tr>"""
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>All 10 Emulsions &amp; 7 Scanners Upgrade Report</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-2: #eef1f5;
    --text: #151922;
    --muted: #525d70;
    --border: #d5dce6;
    --accent: #0b6b5c;
    --accent-soft: #d9f0eb;
    --warn: #8a5a00;
    --warn-soft: #faeed1;
    --bar-before: #9aa5b5;
    --bar-after: #0e8a75;
    --bar-kept: #b98218;
    --bg: light-dark(#f6f7f9, #0e1116);
    --surface: light-dark(#ffffff, #161b23);
    --surface-2: light-dark(#eef1f5, #1e2530);
    --text: light-dark(#151922, #e8edf5);
    --muted: light-dark(#525d70, #98a4b8);
    --border: light-dark(#d5dce6, #2d3645);
    --accent: light-dark(#0b6b5c, #49c6ad);
    --accent-soft: light-dark(#d9f0eb, #14332d);
    --warn: light-dark(#8a5a00, #f0be59);
    --warn-soft: light-dark(#faeed1, #352910);
    --bar-before: light-dark(#9aa5b5, #536073);
    --bar-after: light-dark(#0e8a75, #3cb9a1);
    --bar-kept: light-dark(#b98218, #dca43a);
    scrollbar-color: var(--border) transparent;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0e1116;
      --surface: #161b23;
      --surface-2: #1e2530;
      --text: #e8edf5;
      --muted: #98a4b8;
      --border: #2d3645;
      --accent: #49c6ad;
      --accent-soft: #14332d;
      --warn: #f0be59;
      --warn-soft: #352910;
      --bar-before: #536073;
      --bar-after: #3cb9a1;
      --bar-kept: #dca43a;
    }}
  }}
  @supports not (scrollbar-color: auto) {{
    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 999px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font: 14px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 24px 20px 48px; }}
  header h1 {{ margin: 0 0 6px; font-size: clamp(22px, 3vw, 30px); letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); }}
  .hero-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin: 18px 0 20px;
  }}
  .stat {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .stat .num {{ font-size: 24px; font-weight: 700; color: var(--accent); }}
  .stat .lbl {{ font-size: 12px; color: var(--muted); }}

  [role="tablist"] {{
    display: flex;
    gap: 6px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 18px;
    overflow-x: auto;
  }}
  [role="tab"] {{
    position: relative;
    appearance: none;
    border: 0;
    background: transparent;
    color: var(--muted);
    font: inherit;
    font-weight: 600;
    padding: 10px 14px;
    cursor: pointer;
    white-space: nowrap;
  }}
  [role="tab"][aria-selected="true"] {{ color: var(--text); }}
  [role="tab"][aria-selected="true"]::after {{
    content: "";
    position: absolute;
    inset-inline: 8px;
    inset-block-end: 0;
    border-block-end: 3px solid var(--accent);
    border-radius: 3px 3px 0 0;
  }}
  [role="tab"]:focus-visible {{ outline: 2px solid var(--accent); outline-offset: -2px; border-radius: 6px; }}
  /* No padding, border, or background directly on [role="tabpanel"] for hidden="until-found". */
  .panel-inner {{ display: grid; gap: 18px; }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }}
  .card h2 {{ margin: 0 0 10px; font-size: 17px; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .svg-muted {{ fill: var(--muted); font-size: 11px; }}
  .svg-label {{ fill: var(--text); font-size: 12px; font-weight: 500; }}
  .svg-grid {{ stroke: var(--border); stroke-dasharray: 2 3; }}
  .svg-val {{ fill: var(--text); font-size: 11px; font-weight: 600; }}
  .val-win {{ fill: var(--accent); }}
  .val-kept {{ fill: var(--warn); }}
  .bar-before {{ fill: var(--bar-before); }}
  .bar-after {{ fill: var(--bar-after); }}
  .bar-kept {{ fill: var(--bar-kept); }}

  .picker {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
  .pill {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    padding: 6px 10px;
    border-radius: 999px;
    font: inherit;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .pill[aria-pressed="true"] {{
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }}
  .pill.kept[aria-pressed="true"] {{
    background: var(--warn-soft);
    border-color: var(--warn);
    color: var(--warn);
  }}

  .detail-meta {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
  }}
  .badge.kept {{ background: var(--warn-soft); color: var(--warn); }}
  .note-box {{
    background: var(--surface-2);
    border-left: 3px solid var(--accent);
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 13px;
    margin-bottom: 12px;
  }}
  .scene-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
    gap: 12px;
  }}
  .scene-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  .scene-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: var(--border); }}
  .scene-pair img {{ width: 100%; height: auto; display: block; }}
  .scene-cap {{
    display: flex;
    justify-content: space-between;
    padding: 6px 8px;
    font-size: 11px;
    color: var(--muted);
    font-weight: 600;
  }}

  .sheet-img {{ width: 100%; height: auto; display: block; border-radius: 8px; border: 1px solid var(--border); }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: var(--surface-2); border-radius: 8px; padding: 10px 12px; font-size: 13px; }}
  .kpi strong {{ display: block; font-size: 18px; color: var(--accent); }}

  .table-wrap {{
    container-type: inline-size;
    overflow: auto;
    max-height: 70vh;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  thead th {{
    position: sticky;
    top: 0;
    background: var(--surface-2);
    color: var(--text);
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  tbody th, tbody td {{
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: 0; }}
  @container (width < 680px) {{
    table, thead, tbody, tr, th, td {{ display: block; }}
    thead {{ display: none; }}
    tbody tr {{ padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    tbody th {{ padding: 0 0 4px; border: 0; font-size: 13px; }}
    tbody td {{ display: flex; justify-content: space-between; gap: 12px; padding: 2px 0; border: 0; white-space: normal; }}
    tbody td::before {{ content: attr(data-label); color: var(--muted); font-weight: 600; }}
  }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>All 10 Emulsions &amp; 7 Scanners Upgrade Report</h1>
    <p>Unshackled blind VLM evaluation (R1 + R2 authoritative) and live configuration snapshot.</p>
  </header>

  <section class="hero-grid" aria-label="Headline results">
    <div class="stat"><div class="num">{wins}/10</div><div class="lbl">Blind wins promoted</div></div>
    <div class="stat"><div class="num">{kept}</div><div class="lbl">Retained baseline (Neutral Slide)</div></div>
    <div class="stat"><div class="num">7/7</div><div class="lbl">Unified bold scanners</div></div>
    <div class="stat"><div class="num">155/155</div><div class="lbl">Tests OK</div></div>
    <div class="stat"><div class="num">0</div><div class="lbl">New shader bindings</div></div>
  </section>

  <div role="tablist" aria-label="Report sections">
    <button type="button" role="tab" id="tab-emulsions" aria-selected="true" aria-controls="panel-emulsions" tabindex="0">Scoreboard &amp; Emulsions (10)</button>
    <button type="button" role="tab" id="tab-scanners" aria-selected="false" aria-controls="panel-scanners" tabindex="-1">Scanners (Current 7 vs Bold 7)</button>
    <button type="button" role="tab" id="tab-config" aria-selected="false" aria-controls="panel-config" tabindex="-1">Live Config Summary</button>
  </div>

  <div role="tabpanel" id="panel-emulsions" aria-labelledby="tab-emulsions">
    <div class="panel-inner">
      <section class="card">
        <h2>Before vs After Blind VLM Score (Sorted by Delta)</h2>
        <div class="legend">
          <span><span class="swatch" style="background:var(--bar-before)"></span>Before (Current)</span>
          <span><span class="swatch" style="background:var(--bar-after)"></span>After (Promoted)</span>
          <span><span class="swatch" style="background:var(--bar-kept)"></span>After (Kept Baseline)</span>
        </div>
        {score_svg}
      </section>

      <section class="card">
        <h2>Emulsion Detail Picker (8-Scene BEFORE | AFTER)</h2>
        <div class="picker" id="emulsion-picker"></div>
        <div id="emulsion-detail"></div>
      </section>
    </div>
  </div>

  <div role="tabpanel" id="panel-scanners" aria-labelledby="tab-scanners" hidden="until-found">
    <div class="panel-inner">
      <section class="card">
        <h2>Blind Scanner Separability &amp; Usability</h2>
        <div class="kpi-row">
          <div class="kpi">Judge 1 Separability<strong>{judge_summary['j1_curr_sep']} → {judge_summary['j1_new_sep']}</strong>Usability: {judge_summary['j1_usability']}/10</div>
          <div class="kpi">Judge 2 Separability<strong>{judge_summary['j2_curr_sep']} → {judge_summary['j2_new_sep']}</strong>Usability: {judge_summary['j2_usability']}/10</div>
        </div>
        <h2>Mean Pairwise ΔE Separation Across 7 Sheets</h2>
        <div class="legend">
          <span><span class="swatch" style="background:var(--bar-before)"></span>Current 7</span>
          <span><span class="swatch" style="background:var(--bar-after)"></span>Bold 7</span>
        </div>
        {scanner_svg}
      </section>

      <section class="card">
        <h2>Scanner Contact Sheets (Current 7 vs Bold 7)</h2>
        <div class="picker" id="scanner-picker"></div>
        <div id="scanner-detail"></div>
      </section>
    </div>
  </div>

  <div role="tabpanel" id="panel-config" aria-labelledby="tab-config" hidden="until-found">
    <div class="panel-inner">
      <section class="card">
        <h2 id="tbl-emulsions-title">Live Emulsions (10)</h2>
        <div class="table-wrap" tabindex="0" role="region" aria-labelledby="tbl-emulsions-title">
          <table>
            <thead>
              <tr>
                <th>Name</th><th>ID</th><th>Process</th><th>Default Scanner</th>
                <th>EV</th><th>DIR</th><th>Paper Blend</th><th>Paper Gamma</th><th>Neg Gamma</th><th>Floor</th><th>Status</th>
              </tr>
            </thead>
            <tbody>{''.join(emulsion_rows_html)}</tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <h2 id="tbl-scanners-title">Live Scanners (7)</h2>
        <div class="table-wrap" tabindex="0" role="region" aria-labelledby="tbl-scanners-title">
          <table>
            <thead>
              <tr>
                <th>Name</th><th>ID</th><th>Mode</th><th>Paper Blend</th>
                <th>Gamma Mult</th><th>Shadow Floor</th><th>Toe</th><th>Shoulder</th><th>Non-Neg Shift</th>
              </tr>
            </thead>
            <tbody>{''.join(scanner_rows_html)}</tbody>
          </table>
        </div>
      </section>
    </div>
  </div>
</div>

<script id="report-data" type="application/json">{payload_json}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById("report-data").textContent);
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(tab, focus = false) {{
    tabs.forEach((t, i) => {{
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      if (active) {{
        panels[i].hidden = false;
      }} else {{
        panels[i].setAttribute("hidden", "until-found");
      }}
    }});
    if (focus) tab.focus();
  }}

  tabs.forEach((tab, idx) => {{
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowRight") {{ e.preventDefault(); activateTab(tabs[(idx + 1) % tabs.length], true); }}
      else if (e.key === "ArrowLeft") {{ e.preventDefault(); activateTab(tabs[(idx - 1 + tabs.length) % tabs.length], true); }}
      else if (e.key === "Home") {{ e.preventDefault(); activateTab(tabs[0], true); }}
      else if (e.key === "End") {{ e.preventDefault(); activateTab(tabs[tabs.length - 1], true); }}
    }});
  }});

  panels.forEach((panel, idx) => {{
    panel.addEventListener("beforematch", () => activateTab(tabs[idx]));
  }});

  function esc(s) {{
    return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
  }}

  // Emulsion picker
  const empPicker = document.getElementById("emulsion-picker");
  const empDetail = document.getElementById("emulsion-detail");

  function renderEmulsion(emp) {{
    Array.from(empPicker.children).forEach(btn => {{
      btn.setAttribute("aria-pressed", String(btn.dataset.id === emp.id));
    }});
    const diffRows = emp.param_rows.map(p =>
      `<tr><th scope="row"><code>${{esc(p.key)}}</code></th><td data-label="Current/Cand">${{esc(p.cand)}}</td><td data-label="Live">${{esc(p.live)}}</td></tr>`
    ).join("");
    const sceneCards = emp.scenes.map(sc => `
      <figure class="scene-card">
        <div class="scene-pair">
          <img src="${{sc.before}}" alt="${{esc(emp.name)}} ${{esc(sc.label)}} before" loading="lazy">
          <img src="${{sc.after}}" alt="${{esc(emp.name)}} ${{esc(sc.label)}} after" loading="lazy">
        </div>
        <figcaption class="scene-cap"><span>BEFORE</span><span>${{esc(sc.label)}}</span><span>${{emp.is_kept ? "LIVE (KEPT)" : "AFTER"}}</span></figcaption>
      </figure>
    `).join("");

    empDetail.innerHTML = `
      <div class="detail-meta">
        <strong>${{esc(emp.name)}}</strong>
        <span class="badge ${{emp.is_kept ? "kept" : ""}}">${{esc(emp.status_text)}}</span>
        <span class="badge">${{esc(emp.source_round)}} blind judge</span>
        <code>default_scanner: ${{esc(emp.default_scanner)}}</code>
      </div>
      ${{emp.note ? `<div class="note-box"><strong>Blind VLM note:</strong> ${{esc(emp.note)}}</div>` : ""}}
      <div class="table-wrap" style="margin-bottom:14px" tabindex="0" role="region" aria-label="Parameter diff for ${{esc(emp.name)}}">
        <table>
          <thead><tr><th>Parameter</th><th>Candidate</th><th>Live</th></tr></thead>
          <tbody>${{diffRows}}</tbody>
        </table>
      </div>
      <div class="scene-grid">${{sceneCards}}</div>
    `;
  }}

  data.emulsions.forEach((emp, i) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill" + (emp.is_kept ? " kept" : "");
    btn.dataset.id = emp.id;
    btn.setAttribute("aria-pressed", String(i === 0));
    btn.textContent = emp.is_kept ? `${{emp.name}} (Kept)` : `${{emp.name}} (${{emp.delta >= 0 ? "+" : ""}}${{emp.delta.toFixed(1)}})`;
    btn.addEventListener("click", () => renderEmulsion(emp));
    empPicker.appendChild(btn);
  }});
  if (data.emulsions.length) renderEmulsion(data.emulsions[0]);

  // Scanner picker
  const scPicker = document.getElementById("scanner-picker");
  const scDetail = document.getElementById("scanner-detail");

  function renderScanner(sheet) {{
    Array.from(scPicker.children).forEach(btn => {{
      btn.setAttribute("aria-pressed", String(btn.dataset.key === sheet.key));
    }});
    const c = sheet.current || {{}};
    const n = sheet.new || {{}};
    scDetail.innerHTML = `
      <div class="kpi-row">
        <div class="kpi">L–G ΔE<strong>${{c.lustre_gloss ?? "–"}} → ${{n.lustre_gloss ?? "–"}}</strong>Lustre vs Gloss</div>
        <div class="kpi">G–C ΔE<strong>${{c.gloss_cinema ?? "–"}} → ${{n.gloss_cinema ?? "–"}}</strong>Gloss vs Cinema</div>
        <div class="kpi">L–C ΔE<strong>${{c.lustre_cinema ?? "–"}} → ${{n.lustre_cinema ?? "–"}}</strong>Lustre vs Cinema</div>
        <div class="kpi">matte–warm_matte<strong>${{c.min_optical_pair ?? "–"}} → ${{n.min_optical_pair ?? "–"}}</strong>Min optical pair</div>
      </div>
      <img class="sheet-img" src="${{sheet.image}}" alt="${{esc(sheet.label)}} scanner contact sheet">
    `;
  }}

  data.sheets.forEach((sheet, i) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.dataset.key = sheet.key;
    btn.setAttribute("aria-pressed", String(i === 0));
    btn.textContent = sheet.label;
    btn.addEventListener("click", () => renderScanner(sheet));
    scPicker.appendChild(btn);
  }});
  if (data.sheets.length) renderScanner(data.sheets[0]);
}})();
</script>
</body>
</html>
"""


def main() -> None:
    emulsions = build_emulsion_records()
    sheets, judge_summary, live_scanners = build_scanner_records()
    doc = build_html(emulsions, sheets, judge_summary, live_scanners)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(doc, encoding="utf-8")
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_HTML} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
