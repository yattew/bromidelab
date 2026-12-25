#!/usr/bin/env python3
"""Download and SHA-256-verify the public BromideLab benchmark corpus.

Usage:
  uv run python tools/bench/fetch_corpus.py --tier core
  uv run python tools/bench/fetch_corpus.py --tier all --dest .bench/corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "corpus_manifest.json"
DEFAULT_DEST = REPO_ROOT / ".bench" / "corpus"
USER_AGENT = "BromideLab-Bench/0.2 (+https://github.com/yattew/bromidelab)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None) -> tuple[str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        if expected_sha256 is None or digest == expected_sha256:
            return digest, int(dest.stat().st_size)
        print(f"  SHA mismatch on cached {dest.name}; re-downloading...", flush=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        digest = sha256_file(tmp)
        if expected_sha256 is not None and digest != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: got {digest}, expected {expected_sha256}"
            )
        tmp.replace(dest)
        return digest, int(dest.stat().st_size)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch public BromideLab benchmark corpus.")
    ap.add_argument("--tier", choices=["core", "ultra", "all"], default="core")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--only", default="", help="Optional comma-separated file IDs.")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = []
    for entry in manifest["files"]:
        if only_ids and entry["id"] not in only_ids:
            continue
        if not only_ids and args.tier != "all" and entry["tier"] != args.tier:
            continue
        selected.append(entry)

    if not selected:
        print("No matching entries in corpus_manifest.json", file=sys.stderr)
        return 1

    locks_path = args.dest / "fetched_sha256.json"
    locks: dict[str, dict[str, object]] = {}
    if locks_path.is_file():
        locks = json.loads(locks_path.read_text(encoding="utf-8"))

    failures = 0
    for idx, entry in enumerate(selected, 1):
        out_path = args.dest / entry["tier"] / entry["filename"]
        print(
            f"[{idx}/{len(selected)}] {entry['id']} ({entry['brand']} {entry['model']}, "
            f"{entry['mp']} MP, ~{entry['size_mb']} MB, {entry['license']})",
            flush=True,
        )
        if args.verify_only:
            if not out_path.is_file():
                print(f"  MISSING: {out_path}")
                failures += 1
                continue
            digest = sha256_file(out_path)
            exp = entry.get("sha256")
            ok = exp is None or digest == exp
            print(f"  {'OK' if ok else 'FAIL'} sha256={digest[:16]} size={out_path.stat().st_size}")
            if not ok:
                failures += 1
            continue
        try:
            digest, size_b = download_file(entry["url"], out_path, entry.get("sha256"))
            locks[entry["id"]] = {
                "path": str(out_path),
                "sha256": digest,
                "size_bytes": size_b,
                "tier": entry["tier"],
                "license": entry["license"],
            }
            print(f"  OK {size_b / (1024 * 1024):.2f} MB sha256={digest[:16]}", flush=True)
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
            failures += 1

    if not args.verify_only:
        args.dest.mkdir(parents=True, exist_ok=True)
        locks_path.write_text(json.dumps(locks, indent=2), encoding="utf-8")
        print(f"Saved lock file: {locks_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
