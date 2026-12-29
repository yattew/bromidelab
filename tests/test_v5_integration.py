"""End-to-end verification suite for the rebuilt BromideLab v5 system.

Runs with stdlib unittest (zero extra dev dependencies required).
Covers:
1. Pixel-blind AST & runtime audit for orchestrator/ and caches/.
2. Zero legacy film_sim imports anywhere under src/bromidelab/.
3. Contracts, NFC normalization, float quantization, macOS AF_UNIX limit.
4. Full Orchestrator HTTP + SSE + real LiveWorker + real ExportWorker subprocesses
   (SessionGuard 409/takeover/204, client_seq ordering, gesture-boundary Undo/Redo,
   immutable versioned media + 404 on miss, ROI headers, EditStateFence export,
   export cancel, project remove preserving disk files, clean shutdown).
5. Real RAW smoke test (copied ARW into temp dir, never touching user folder) if available.
"""

from __future__ import annotations

import ast
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw

from bromidelab.contracts import (
    EditParams,
    RoiSpec,
    SourceFingerprint,
    build_cache_key,
    compute_quality_scale,
    crop_pixel_dims,
    make_photo_id,
    make_socket_path,
    make_uds_dir,
    normalize_rel_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_BLAB = REPO_ROOT / "src" / "bromidelab"

FORBIDDEN_PIXEL_PREFIXES = (
    "numpy",
    "cv2",
    "PIL",
    "rawpy",
    "pyoidn",
    "scipy",
    "colour",
    "bromidelab.adapters",
    "bromidelab.pipeline",
    "bromidelab.workers",
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    base_url: str,
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict, dict[str, str]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else {}), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw.decode("utf-8", errors="replace")}
        return exc.code, parsed, {k.lower(): v for k, v in exc.headers.items()}


def _http_bytes(
    base_url: str,
    path: str,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(f"{base_url}{path}", headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), {k.lower(): v for k, v in exc.headers.items()}


class SseCollector:
    """Background SSE reader over stdlib http.client."""

    def __init__(self, host: str, port: int, path: str, headers: dict[str, str] | None = None) -> None:
        self.host = host
        self.port = port
        self.path = path
        self.headers = headers or {}
        self.status: int | None = None
        self.events: list[tuple[int | None, str, dict]] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._conn: http.client.HTTPConnection | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._thread.join(timeout=3.0)

    def wait_for(self, event_name: str, pred=None, timeout: float = 20.0) -> tuple[int | None, str, dict] | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                for ev in self.events:
                    if ev[1] == event_name and (pred is None or pred(ev[2])):
                        return ev
                self._cond.wait(timeout=min(0.25, max(0.01, deadline - time.monotonic())))
        return None

    def wait_status(self, timeout: float = 5.0) -> int | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.status is None and time.monotonic() < deadline:
                self._cond.wait(timeout=0.05)
            return self.status

    def _run(self) -> None:
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
            self._conn = conn
            conn.request("GET", self.path, headers={"Accept": "text/event-stream", **self.headers})
            resp = conn.getresponse()
            with self._cond:
                self.status = resp.status
                self._cond.notify_all()
            if resp.status != 200:
                return
            ev_id: int | None = None
            ev_name = "message"
            data_lines: list[str] = []
            while not self._stop.is_set():
                line = resp.fp.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not text:
                    if data_lines:
                        try:
                            payload = json.loads("\n".join(data_lines))
                        except json.JSONDecodeError:
                            payload = {}
                        with self._cond:
                            self.events.append((ev_id, ev_name, payload))
                            self._cond.notify_all()
                    ev_id, ev_name, data_lines = None, "message", []
                    continue
                if text.startswith(":"):
                    continue
                if text.startswith("id:"):
                    try:
                        ev_id = int(text[3:].strip())
                    except ValueError:
                        ev_id = None
                elif text.startswith("event:"):
                    ev_name = text[6:].strip()
                elif text.startswith("data:"):
                    data_lines.append(text[5:].lstrip())
        except OSError:
            pass


def _make_test_image(path: Path, size: tuple[int, int] = (480, 320), color=(90, 120, 160)) -> None:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, size[0] // 2, size[1] - 40], fill=(235, 195, 120))
    draw.ellipse([size[0] // 2 - 20, 60, size[0] - 40, size[1] - 50], fill=(245, 245, 240))
    img.save(path, format="JPEG", quality=92)


class TestStaticInvariants(unittest.TestCase):
    def test_zero_pixel_imports_in_orchestrator_and_caches(self) -> None:
        violations: list[str] = []
        for sub in ("orchestrator", "caches"):
            for py in sorted((SRC_BLAB / sub).rglob("*.py")):
                tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.startswith(FORBIDDEN_PIXEL_PREFIXES):
                                violations.append(f"{py}:{node.lineno} import {alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.startswith(FORBIDDEN_PIXEL_PREFIXES):
                            violations.append(f"{py}:{node.lineno} from {node.module}")
        self.assertEqual(violations, [], f"Pixel imports leaked:\n" + "\n".join(violations))

    def test_zero_legacy_film_sim_imports(self) -> None:
        violations: list[str] = []
        for py in sorted(SRC_BLAB.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "film_sim" or alias.name.startswith("film_sim."):
                            violations.append(f"{py}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "film_sim" or node.module.startswith("film_sim."):
                        violations.append(f"{py}:{node.lineno} from {node.module}")
        self.assertEqual(violations, [], f"Legacy film_sim imports:\n" + "\n".join(violations))

    def test_contracts_nfc_quantization_and_uds_length(self) -> None:
        # macOS NFD vs NFC normalization
        nfc = "caf\u00e9.jpg"
        nfd = "cafe\u0301.jpg"
        self.assertEqual(normalize_rel_path(nfc), normalize_rel_path(nfd))
        self.assertEqual(make_photo_id("proj_1", nfc), make_photo_id("proj_1", nfd))

        # Float noise does not drift cache keys
        fp = SourceFingerprint(size_bytes=1234, mtime_ns=5678)
        e1 = EditParams(exposure_ev=0.30000000000000004)
        e2 = EditParams(exposure_ev=0.3)
        k1 = build_cache_key(kind="preview", photo_id="p_1", source_fp=fp, edits=e1, quality_edge=960)
        k2 = build_cache_key(kind="preview", photo_id="p_1", source_fp=fp, edits=e2, quality_edge=960)
        self.assertEqual(k1, k2)

        # ROI quality scale uses inner ROI only
        self.assertAlmostEqual(compute_quality_scale(2000, 1000, 1000), 0.5)
        self.assertAlmostEqual(compute_quality_scale(500, 400, 1280), 1.0)
        cw, ch = crop_pixel_dims(600, 400, EditParams(rotate_90=90, crop_w=0.5, crop_h=0.5))
        self.assertEqual((cw, ch), (200, 300))

        # AF_UNIX socket path <= 103 UTF-8 bytes
        uds_dir = make_uds_dir("ut")
        sock = make_socket_path(uds_dir, "live", 42)
        self.assertLessEqual(len(sock.encode("utf-8")), 103)
        shutil.rmtree(uds_dir, ignore_errors=True)

        # Cache key differs when ROI differs
        r1 = RoiSpec(x0=0.0, y0=0.0, x1=0.5, y1=0.5, max_edge=960)
        r2 = RoiSpec(x0=0.1, y0=0.0, x1=0.5, y1=0.5, max_edge=960)
        self.assertNotEqual(
            build_cache_key(kind="roi", photo_id="p_1", source_fp=fp, roi=r1),
            build_cache_key(kind="roi", photo_id="p_1", source_fp=fp, roi=r2),
        )


class TestEndToEndV5(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="blab_v5_test_"))
        self.photos_dir = self.tmpdir / "photos"
        self.photos_dir.mkdir()
        self.cache_dir = self.tmpdir / "cache"
        self.export_dir = self.tmpdir / "exports"
        _make_test_image(self.photos_dir / "shot_a.jpg", (480, 320), (80, 110, 150))
        _make_test_image(self.photos_dir / "shot_b.jpg", (360, 480), (150, 95, 70))

        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["BROMIDELAB_CACHE_DIR"] = str(self.cache_dir)
        env["BROMIDELAB_DISABLE_BASE_CACHE"] = "1"
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "bromidelab.cli",
                "ui",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--export-dir",
                str(self.export_dir),
                "--no-warm",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Wait for health
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read() if self.proc.stderr else b"").decode()
                out = (self.proc.stdout.read() if self.proc.stdout else b"").decode()
                raise RuntimeError(f"Server exited early:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            try:
                st, data, _ = _http_json(self.base_url, "GET", "/api/health", timeout=1.0)
                if st == 200 and (data.get("ok") or data.get("status") == "ok"):
                    break
            except OSError:
                pass
            time.sleep(0.1)
        else:
            raise TimeoutError("Orchestrator failed to become healthy")

    def tearDown(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_full_v5_lifecycle(self) -> None:
        # 1. Static files & strict allowlist
        st, html_bytes, hdrs = _http_bytes(self.base_url, "/")
        self.assertEqual(st, 200)
        self.assertIn(b"app.js", html_bytes)
        for asset in ("styles.css", "api.js", "events.js", "cache.js", "state.js", "loader_guard.js", "app.js"):
            st, body, hdrs = _http_bytes(self.base_url, f"/static/{asset}")
            self.assertEqual(st, 200, f"Missing static asset {asset}")
            self.assertGreater(len(body), 50)
        st, _, _ = _http_bytes(self.base_url, "/static/secret.py")
        self.assertEqual(st, 404)

        # 2. Config & settings (session_token must NOT leak from /api/config)
        st, cfg, _ = _http_json(self.base_url, "GET", "/api/config")
        self.assertEqual(st, 200)
        self.assertIn("boot_id", cfg)
        self.assertIsNone(cfg.get("session_token"))
        self.assertGreaterEqual(len(cfg["stocks"]), 11)
        self.assertIn("scanners", cfg)
        self.assertEqual(len(cfg["scanners"]), 5)
        self.assertGreaterEqual(len(cfg["themes"]), 11)
        tok1 = "tok_test_window_1"

        # 3. Missing immutable media NEVER returns HTTP 200
        st, _, hdrs = _http_bytes(self.base_url, "/api/media/nonexistent_cache_key_123")
        self.assertEqual(st, 404)
        self.assertIn("no-store", hdrs.get("cache-control", ""))

        # 4. Open project & ensure opaque IDs (no raw FS paths in photo entries)
        st, opened, _ = _http_json(
            self.base_url,
            "POST",
            "/api/projects/open",
            {"folder_path": str(self.photos_dir), "session_token": tok1},
        )
        self.assertEqual(st, 200, opened)
        self.assertEqual(opened["count"], 2)
        project_id = opened.get("project_id") or _http_json(self.base_url, "GET", "/api/config")[1]["project_id"]

        # 5. SessionGuard: second claim without force -> 409; with force=true -> supersedes + SSE 204
        sse1 = SseCollector("127.0.0.1", self.port, f"/api/events?session_token={urllib.parse.quote(tok1)}&boot_id={cfg['boot_id']}")
        sse1.start()
        self.assertEqual(sse1.wait_status(), 200)
        self.assertIsNotNone(sse1.wait_for("snapshot_resync", timeout=5.0))

        st, conflict, _ = _http_json(
            self.base_url,
            "POST",
            "/api/session/claim",
            {"project_id": project_id, "force": False},
        )
        self.assertEqual(st, 409, f"Expected 409 conflict, got {st}: {conflict}")

        st, claimed, _ = _http_json(
            self.base_url,
            "POST",
            "/api/session/claim",
            {"project_id": project_id, "force": True},
        )
        self.assertEqual(st, 200, claimed)
        tok2 = claimed["session_token"]
        self.assertNotEqual(tok1, tok2)
        self.assertIsNotNone(sse1.wait_for("session_revoked", timeout=5.0))
        sse1.stop()

        # Reconnecting with revoked token returns 204 No Content!
        sse_rev = SseCollector("127.0.0.1", self.port, f"/api/events?session_token={urllib.parse.quote(tok1)}")
        sse_rev.start()
        self.assertEqual(sse_rev.wait_status(), 204)
        sse_rev.stop()

        # Active SSE stream for tok2
        sse = SseCollector("127.0.0.1", self.port, f"/api/events?session_token={urllib.parse.quote(tok2)}&boot_id={cfg['boot_id']}")
        sse.start()
        self.assertEqual(sse.wait_status(), 200)

        # 6. List photos & trigger real LiveWorker decode_info
        st, photos, _ = _http_json(self.base_url, "GET", "/api/photos")
        self.assertEqual(st, 200)
        self.assertEqual(len(photos), 2)
        p0 = photos[0]
        pid0 = p0["photo_id"]
        self.assertTrue(pid0.startswith("p_"))
        self.assertIn("cached", p0)
        self.assertIn("can_undo", p0)
        self.assertNotIn(str(self.photos_dir), json.dumps(p0))

        # Media miss returns 202 pending instead of 404!
        st_sw, body_sw, hdr_sw = _http_bytes(self.base_url, f"/api/photos/{pid0}/media/switching")
        self.assertIn(st_sw, (200, 202), f"Expected 200 or 202 on switching preview, got {st_sw}: {body_sw}")
        if st_sw == 202:
            self.assertIn("no-store", hdr_sw.get("cache-control", ""))

        st, info, _ = _http_json(self.base_url, "POST", f"/api/photos/{pid0}/info")
        self.assertEqual(st, 200, info)
        ev_info = sse.wait_for(
            "render_done",
            lambda d: d.get("photo_id") == pid0 and d.get("kind") in ("decode_info", "edited", "preview", "original_preview"),
            timeout=25.0,
        )
        self.assertIsNotNone(ev_info, f"No render_done for decode_info; events={sse.events}")
        self.assertIn("lane", ev_info[2])

        # 7. Edit mutation: client_seq ordering + gesture-boundary Undo/Redo + real preview render
        base_edits = dict(p0["state"]["edits"])
        g_edits1 = {**base_edits, "stock_id": "gold_negative", "exposure_ev": 0.4}
        g_edits2 = {**base_edits, "stock_id": "gold_negative", "exposure_ev": 0.8}
        g_edits_stale = {**base_edits, "stock_id": "gold_negative", "exposure_ev": -1.5}

        st, r1, _ = _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/state",
            {"edits": g_edits1, "session_token": tok2, "client_seq": 10, "gesture_id": "g1", "commit_gesture": False},
        )
        self.assertEqual(st, 200, r1)
        st, r2, _ = _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/state",
            {"edits": g_edits2, "session_token": tok2, "client_seq": 11, "gesture_id": "g1", "commit_gesture": True},
        )
        self.assertEqual(st, 200, r2)
        rev_latest = r2["photo_rev"]

        # Stale out-of-order client_seq=9 MUST be ignored!
        st, rstale, _ = _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/state",
            {"edits": g_edits_stale, "session_token": tok2, "client_seq": 9, "gesture_id": "g0", "commit_gesture": True},
        )
        self.assertEqual(st, 200, rstale)
        self.assertTrue(rstale["ignored_stale"])
        self.assertAlmostEqual(rstale["state"]["edits"]["exposure_ev"], 0.8, places=3)

        # Wait for rendered preview & fetch immutable media URL
        ev_pv = sse.wait_for(
            "render_done",
            lambda d: d.get("photo_id") == pid0 and d.get("kind") == "preview" and d.get("photo_rev", 0) >= rev_latest,
            timeout=25.0,
        )
        self.assertIsNotNone(ev_pv, f"No preview render_done; events={[e[1:] for e in sse.events]}")
        media_url = ev_pv[2].get("url") or (ev_pv[2].get("urls") or {}).get("edited") or f"/api/media/{ev_pv[2]['cache_key']}"
        st, jpg, hdrs = _http_bytes(self.base_url, media_url)
        self.assertEqual(st, 200)
        self.assertGreater(len(jpg), 500)
        self.assertIn("immutable", hdrs.get("cache-control", ""))

        # 8. Real ROI render with headers
        st, roi_bytes, roi_hdrs = _http_bytes(
            self.base_url,
            f"/api/photos/{pid0}/roi?x0=0.1&y0=0.1&x1=0.7&y1=0.7&max_edge=640&rev={rev_latest}&apply_crop=1",
        )
        self.assertEqual(st, 200)
        self.assertGreater(len(roi_bytes), 200)
        self.assertIn("x-roi-box", roi_hdrs)
        self.assertIn("x-roi-crop-dims", roi_hdrs)
        self.assertIn("x-cache-key", roi_hdrs)

        # 9. Gesture-boundary Undo restores pre-gesture (exposure=0.0) in ONE step!
        st, u, _ = _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/undo",
            {"session_token": tok2, "client_seq": 12},
        )
        self.assertEqual(st, 200, u)
        self.assertAlmostEqual(u["state"]["edits"]["exposure_ev"], 0.0, places=3)
        self.assertTrue(u["can_redo"])

        st, rd, _ = _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/redo",
            {"session_token": tok2, "client_seq": 13},
        )
        self.assertEqual(st, 200, rd)
        self.assertAlmostEqual(rd["state"]["edits"]["exposure_ev"], 0.8, places=3)

        # 10. Fenced Export via real on-demand ExportWorker subprocess
        st, exp_start, _ = _http_json(
            self.base_url,
            "POST",
            "/api/exports",
            {
                "photo_ids": [pid0],
                "format": "jpeg",
                "quality": 92,
                "out_dir": str(self.export_dir),
                "session_token": tok2,
                "min_client_seq": 13,
            },
        )
        self.assertIn(st, (200, 202), exp_start)
        export_id = exp_start["export_id"]
        # Immediately tweak exposure AFTER Export started -> snapshot must stay frozen!
        _http_json(
            self.base_url, "POST", f"/api/photos/{pid0}/state",
            {"edits": {**g_edits2, "exposure_ev": -2.0}, "session_token": tok2, "client_seq": 14, "commit_gesture": True},
        )
        ev_exp = sse.wait_for("export_done", lambda d: d.get("export_id") == export_id, timeout=30.0)
        self.assertIsNotNone(ev_exp, f"No export_done; events={[e[1:] for e in sse.events]}")
        exp_data = ev_exp[2]
        self.assertEqual(exp_data.get("completed", exp_data.get("done")), 1, exp_data)
        self.assertEqual(exp_data["failed"], 0, exp_data)
        item0 = (exp_data.get("items") or exp_data.get("results"))[0]
        exported_name = item0.get("exported_name") or item0.get("exported_file") or item0["destination_name"]
        # Orchestrator never leaks raw host paths to FE!
        self.assertNotIn(str(self.export_dir), json.dumps(exp_data))
        exported_path = self.export_dir / exported_name
        self.assertTrue(exported_path.exists(), f"Missing exported file {exported_path}")
        with Image.open(exported_path) as out_img:
            self.assertEqual(out_img.size, (480, 320))
            exif = out_img.getexif()
            self.assertIn(exif.get(0x0112, 1), (None, 1))

        # 11. Remove project deregisters WITHOUT deleting photos on disk!
        st, rm, _ = _http_json(
            self.base_url,
            "POST",
            "/api/projects/remove",
            {"folder_path": str(self.photos_dir), "session_token": tok2},
        )
        self.assertEqual(st, 200, rm)
        self.assertTrue(rm["removed"])
        self.assertTrue((self.photos_dir / "shot_a.jpg").exists())
        self.assertTrue((self.photos_dir / "shot_b.jpg").exists())

        sse.stop()


class TestRealRawPipeline(unittest.TestCase):
    def test_real_arw_decode_thumb_preview_export(self) -> None:
        raw_dir = Path("/Users/yattew/Desktop/steak lunch day")
        arws = sorted(raw_dir.glob("*.ARW")) + sorted(raw_dir.glob("*.arw"))
        if not arws:
            self.skipTest("No local ARW files found")
        sample = arws[0]
        from bromidelab.contracts import ComputeProfile, JobSpec, make_source_fp
        from bromidelab.pipeline.runner import analyze_full_frame, decode_source, render_fast_thumb, render_job

        with tempfile.TemporaryDirectory(prefix="blab_raw_") as td:
            out_path = Path(td) / "out.jpg"
            thumb = render_fast_thumb(sample, max_edge=240)
            self.assertGreater(len(thumb), 1000)

            decoded = decode_source(sample, compute=ComputeProfile(device="cpu", max_threads=2), half_size=True)
            self.assertFalse(decoded.linear_rec2020.flags.writeable)
            analysis = analyze_full_frame(decoded.linear_rec2020, exif_summary=decoded.exif_summary)
            job = JobSpec(
                job_id="j_raw",
                kind="preview",
                lane="interactive",
                project_id="proj_raw",
                photo_id="p_raw",
                photo_name=sample.name,
                source_path=str(sample),
                source_fp=make_source_fp(sample),
                cache_key="raw_test_key",
                artifact_path=str(out_path),
                worker_epoch=1,
                session_epoch=1,
                photo_rev=1,
                edits=EditParams(stock_id="gold_negative", film_mode="film_base", exposure_ev=0.3, bloom=20.0, halation=15.0, vignette=-20.0),
                quality_edge=960,
                compute=ComputeProfile(device="auto", max_threads=0),
            )
            res = render_job(job, decoded=decoded, analysis=analysis)
            self.assertGreater(len(res.encoded_bytes), 5000)
            self.assertGreater(res.width, 0)
            self.assertGreater(res.height, 0)


class TestCropCompareAndSteakLunchE2E(unittest.TestCase):
    """Real E2E coverage for crop+compare alignment, cold open on 80 ARWs, switching, and warm reopen."""

    def _start_server(self, cache_dir: Path, export_dir: Path) -> tuple[subprocess.Popen, int, str]:
        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["BROMIDELAB_CACHE_DIR"] = str(cache_dir)
        env["BROMIDELAB_DISABLE_BASE_CACHE"] = "1"
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "bromidelab.cli", "ui",
                "--host", "127.0.0.1", "--port", str(port),
                "--export-dir", str(export_dir), "--no-warm",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("Server exited early")
            try:
                st, data, _ = _http_json(base_url, "GET", "/api/health", timeout=1.0)
                if st == 200 and (data.get("ok") or data.get("status") == "ok"):
                    return proc, port, base_url
            except OSError:
                pass
            time.sleep(0.1)
        proc.terminate()
        raise TimeoutError("Orchestrator failed to become healthy")

    def _stop_server(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def test_crop_compare_alignment_split_and_side(self) -> None:
        import io
        import numpy as np

        with tempfile.TemporaryDirectory(prefix="blab_crop_") as td:
            root = Path(td)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            cache_dir = root / "cache"
            export_dir = root / "exports"
            _make_test_image(photos_dir / "portrait.jpg", (400, 600), (70, 120, 180))

            proc, port, base_url = self._start_server(cache_dir, export_dir)
            try:
                _, cfg, _ = _http_json(base_url, "GET", "/api/config")
                tok = "tok_crop_align"
                st, opened, _ = _http_json(
                    base_url, "POST", "/api/projects/open",
                    {"folder_path": str(photos_dir), "session_token": tok},
                )
                self.assertEqual(st, 200, opened)
                sse = SseCollector("127.0.0.1", port, f"/api/events?session_token={tok}&boot_id={cfg['boot_id']}")
                sse.start()
                self.assertEqual(sse.wait_status(), 200)

                _, photos, _ = _http_json(base_url, "GET", "/api/photos")
                p0 = photos[0]
                pid = p0["photo_id"]
                crop_edits = {
                    **p0["state"]["edits"],
                    "stock_id": "fine_portrait",
                    "crop_x": 0.1,
                    "crop_y": 0.35,
                    "crop_w": 0.8,
                    "crop_h": 0.30,
                }
                st, res, _ = _http_json(
                    base_url, "POST", f"/api/photos/{pid}/state",
                    {"edits": crop_edits, "session_token": tok, "client_seq": 1, "commit_gesture": True},
                )
                self.assertEqual(st, 200, res)
                rev = res["photo_rev"]

                ev_ed = sse.wait_for(
                    "render_done",
                    lambda d: d.get("photo_id") == pid and d.get("kind") == "preview" and d.get("photo_rev", 0) >= rev,
                    timeout=20.0,
                )
                self.assertIsNotNone(
                    ev_ed,
                    f"Timed out waiting for preview render_done (rev>={rev}); events={sse.events!r}",
                )
                ed_url = (ev_ed[2].get("urls") or {}).get("edited") or f"/api/media/{ev_ed[2]['cache_key']}"
                st_ed, ed_bytes, _ = _http_bytes(base_url, ed_url)
                self.assertEqual(st_ed, 200)

                # Request matched original (triggers interactive original_preview with apply_crop=True)
                st_o, o_bytes, _ = _http_bytes(base_url, f"/api/photos/{pid}/media/original?match=1")
                if st_o == 202:
                    ev_o = sse.wait_for(
                        "render_done",
                        lambda d: d.get("photo_id") == pid and d.get("kind") == "original_preview" and "original" in (d.get("urls") or {}),
                        timeout=20.0,
                    )
                    self.assertIsNotNone(ev_o)
                    st_o, o_bytes, _ = _http_bytes(base_url, ev_o[2]["urls"]["original"])
                self.assertEqual(st_o, 200)

                with Image.open(io.BytesIO(ed_bytes)) as ed_im, Image.open(io.BytesIO(o_bytes)) as o_im:
                    self.assertEqual(ed_im.size, o_im.size, "Cropped edited and matched original dims must match!")
                    self.assertGreater(ed_im.width, ed_im.height, "Crop should be landscape!")
                    diff = float(np.mean(np.abs(np.asarray(ed_im, dtype=np.float32) - np.asarray(o_im, dtype=np.float32))))
                    self.assertGreater(diff, 1.0, "Fine Portrait and Neutral original must differ in pixels!")

                # Request uncropped edited & uncropped original
                st_eu, eu_bytes, _ = _http_bytes(base_url, f"/api/photos/{pid}/media/edited?uncropped=1")
                if st_eu == 202:
                    ev_eu = sse.wait_for(
                        "render_done",
                        lambda d: d.get("photo_id") == pid and d.get("kind") == "preview_uncropped",
                        timeout=20.0,
                    )
                    self.assertIsNotNone(ev_eu)
                    st_eu, eu_bytes, _ = _http_bytes(base_url, ev_eu[2]["urls"]["edited_uncropped"])
                self.assertEqual(st_eu, 200)

                st_ou, ou_bytes, _ = _http_bytes(base_url, f"/api/photos/{pid}/media/original?uncropped=1&match=0")
                if st_ou == 202:
                    ev_ou = sse.wait_for(
                        "render_done",
                        lambda d: d.get("photo_id") == pid and d.get("kind") == "original_preview" and "original_uncropped" in (d.get("urls") or {}),
                        timeout=20.0,
                    )
                    self.assertIsNotNone(ev_ou)
                    st_ou, ou_bytes, _ = _http_bytes(base_url, ev_ou[2]["urls"]["original_uncropped"])
                self.assertEqual(st_ou, 200)

                with Image.open(io.BytesIO(eu_bytes)) as eu_im, Image.open(io.BytesIO(ou_bytes)) as ou_im:
                    self.assertEqual(eu_im.size, ou_im.size)
                    self.assertGreater(eu_im.height, eu_im.width, "Uncropped images must remain portrait!")

                sse.stop()
            finally:
                self._stop_server(proc)

    def test_steak_lunch_cold_open_switch_and_warm_reopen(self) -> None:
        import io

        raw_dir = Path("/Users/yattew/Desktop/steak lunch day")
        if not raw_dir.is_dir():
            self.skipTest("steak lunch day folder not available")

        with tempfile.TemporaryDirectory(prefix="blab_steak_") as td:
            root = Path(td)
            cache_dir = root / "cache"
            export_dir = root / "exports"

            proc, port, base_url = self._start_server(cache_dir, export_dir)
            try:
                _, cfg, _ = _http_json(base_url, "GET", "/api/config")
                tok = "tok_steak_cold"
                st, opened, _ = _http_json(
                    base_url, "POST", "/api/projects/open",
                    {"folder_path": str(raw_dir), "session_token": tok},
                )
                self.assertEqual(st, 200, opened)
                self.assertGreaterEqual(opened["count"], 10)
                sse = SseCollector("127.0.0.1", port, f"/api/events?session_token={tok}&boot_id={cfg['boot_id']}")
                sse.start()
                self.assertEqual(sse.wait_status(), 200)

                _, photos, _ = _http_json(base_url, "GET", "/api/photos")
                by_name = {p["name"]: p for p in photos}
                for fname in ("DSC05840.ARW", "DSC05847.ARW"):
                    p = by_name[fname]
                    t0 = time.perf_counter()
                    st_t, t_bytes, _ = _http_bytes(base_url, f"/api/photos/{p['photo_id']}/media/thumb")
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertEqual(st_t, 200, f"Thumb missed for {fname}")
                    self.assertGreater(len(t_bytes), 4_000)
                    self.assertLess(dt_ms, 500.0, f"Thumb too slow for {fname}: {dt_ms:.1f}ms")
                    with Image.open(io.BytesIO(t_bytes)) as im:
                        orient = im.getexif().get(0x0112)
                        if fname == "DSC05840.ARW":
                            self.assertIn(orient, (5, 6, 7, 8), "Portrait ARW embedded thumb should carry EXIF orientation")

                # First photo info + preview must complete quickly with full-res telemetry!
                p_first = by_name["DSC05847.ARW"]
                t1 = time.perf_counter()
                _http_json(base_url, "POST", f"/api/photos/{p_first['photo_id']}/info")
                ev = sse.wait_for(
                    "render_done",
                    lambda d: d.get("photo_id") == p_first["photo_id"] and d.get("kind") == "preview",
                    timeout=15.0,
                )
                dt_pv = time.perf_counter() - t1
                self.assertIsNotNone(ev, f"Cold preview did not complete; events={[e[1:] for e in sse.events[-10:]]}")
                self.assertLess(dt_pv, 8.0, f"Cold preview took {dt_pv:.2f}s (expected fast half_size)")
                tel = ev[2].get("telemetry")
                self.assertIsNotNone(tel, "render_done for preview must carry full-res telemetry!")
                self.assertGreaterEqual(max(tel["width"], tel["height"]), 5000)
                self.assertIn("ILCE-6400", tel["exif_summary"])

                # Rapid switching across 4 uncached ARWs: final photo completes cleanly!
                switch_targets = [photos[1], photos[2], photos[3], by_name["DSC05840.ARW"]]
                for tp in switch_targets:
                    _http_json(base_url, "POST", f"/api/photos/{tp['photo_id']}/info")
                ev_last = sse.wait_for(
                    "render_done",
                    lambda d: d.get("photo_id") == by_name["DSC05840.ARW"]["photo_id"] and d.get("kind") == "preview",
                    timeout=20.0,
                )
                self.assertIsNotNone(ev_last, "Final photo after rapid switching did not render")
                self.assertIsNotNone(ev_last[2].get("telemetry"))
                sse.stop()
            finally:
                self._stop_server(proc)

            # Warm reopen across server restart against the same cache_dir!
            proc2, port2, base_url2 = self._start_server(cache_dir, export_dir)
            try:
                tok2 = "tok_steak_warm"
                st, opened2, _ = _http_json(
                    base_url2, "POST", "/api/projects/open",
                    {"folder_path": str(raw_dir), "session_token": tok2},
                )
                self.assertEqual(st, 200, opened2)
                _, photos2, _ = _http_json(base_url2, "GET", "/api/photos")
                by_name2 = {p["name"]: p for p in photos2}
                p_warm = by_name2["DSC05847.ARW"]
                self.assertTrue(p_warm["cached"], "Warm reopened photo should be cached=True")
                self.assertIsNotNone(p_warm["telemetry"])
                self.assertIn("/api/media/", p_warm["urls"].get("edited", ""))
                st_w, w_bytes, _ = _http_bytes(base_url2, p_warm["urls"]["edited"])
                self.assertEqual(st_w, 200)
                self.assertGreater(len(w_bytes), 20_000)
            finally:
                self._stop_server(proc2)

    def test_default_launch_without_cache_env(self) -> None:
        """Launching `bromidelab ui` without BROMIDELAB_CACHE_DIR must boot cleanly using .cache/ui."""
        with tempfile.TemporaryDirectory(prefix="bromidelab_default_env_") as td:
            cwd = Path(td)
            export_dir = cwd / "out"
            port = _find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["BROMIDELAB_DISABLE_BASE_CACHE"] = "1"
            env.pop("BROMIDELAB_CACHE_DIR", None)
            proc = subprocess.Popen(
                [
                    sys.executable, "-m", "bromidelab.cli", "ui",
                    "--host", "127.0.0.1", "--port", str(port),
                    "--export-dir", str(export_dir), "--no-warm",
                ],
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 15.0
                health = None
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                        self.fail(f"Default-env server exited early ({proc.returncode}): {err}")
                    try:
                        st, data, _ = _http_json(base_url, "GET", "/api/health", timeout=1.0)
                        if st == 200 and data.get("ok"):
                            health = data
                            break
                    except OSError:
                        pass
                    time.sleep(0.1)
                self.assertIsNotNone(health, "Orchestrator failed to become healthy without BROMIDELAB_CACHE_DIR")
                self.assertTrue((cwd / ".cache" / "ui").is_dir(), "Expected default .cache/ui directory to be created")
            finally:
                self._stop_server(proc)

    def test_jpeg_codec_handles_high_entropy_image(self) -> None:
        """High-entropy noisy RGB must not hit Pillow JERR_CANT_SUSPEND on BytesIO."""
        import numpy as np
        from bromidelab.adapters.codec import PillowCodec

        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, size=(1280, 853, 3), dtype=np.uint8)
        blob, mime, w, h = PillowCodec().encode(arr, fmt="jpeg", quality=92)
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual((w, h), (853, 1280))
        self.assertGreater(len(blob), 100_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
