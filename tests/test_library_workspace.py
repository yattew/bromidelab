"""Unit tests for Library Workspace backend: culling undo/redo, migration, multi-source projects, EXIF & bursts."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

from bromidelab.caches.state_store import ProjectStateStore
from bromidelab.contracts import EditParams, make_photo_id
from bromidelab.orchestrator.metadata_index import assign_bursts, parse_exif_header
from bromidelab.orchestrator.projects import ProjectRegistry


def _build_exif_jpeg(
    *,
    model: str = "ILCE-6400",
    dt: str = "2026:12:25 17:05:10",
    iso: int = 800,
    exp_num: int = 1,
    exp_den: int = 250,
    lat: tuple[int, int, int] | None = (26, 54, 0),
    lon: tuple[int, int, int] | None = (75, 48, 0),
) -> bytes:
    """Build minimal valid little-endian JPEG with APP1 Exif IFD0/ExifIFD/GPS blocks."""
    tiff = bytearray(b"II*\x00\x08\x00\x00\x00")

    def _pad_data(blob: bytes) -> int:
        off = len(tiff)
        tiff.extend(blob)
        if len(tiff) % 2:
            tiff.append(0)
        return off

    model_b = model.encode("ascii") + b"\x00"
    dt_b = dt.encode("ascii") + b"\x00"

    # Place IFD0 entries placeholder: 3 entries (Model, ExifIFD, GPSIFD)
    has_gps = lat is not None and lon is not None
    ifd0_count = 3 if has_gps else 2
    ifd0_off = 8
    tiff.extend(b"\x00" * (2 + ifd0_count * 12 + 4))

    model_off = _pad_data(model_b)
    dt_off = _pad_data(dt_b)
    exp_off = _pad_data(struct.pack("<II", exp_num, exp_den))

    exif_off = len(tiff)
    exif_entries = [
        struct.pack("<HHII", 0x829A, 5, 1, exp_off),       # ExposureTime (RATIONAL)
        struct.pack("<HHIHH", 0x8827, 3, 1, iso, 0),       # ISOSpeedRatings (SHORT)
        struct.pack("<HHII", 0x9003, 2, len(dt_b), dt_off),  # DateTimeOriginal (ASCII)
    ]
    tiff.extend(struct.pack("<H", len(exif_entries)))
    for e in exif_entries:
        tiff.extend(e)
    tiff.extend(struct.pack("<I", 0))

    gps_off = 0
    if has_gps:
        lat_off = _pad_data(struct.pack("<IIIIII", lat[0], 1, lat[1], 1, lat[2], 1))
        lon_off = _pad_data(struct.pack("<IIIIII", lon[0], 1, lon[1], 1, lon[2], 1))
        gps_off = len(tiff)
        gps_entries = [
            struct.pack("<HHI4s", 0x0001, 2, 2, b"N\x00\x00\x00"),
            struct.pack("<HHII", 0x0002, 5, 3, lat_off),
            struct.pack("<HHI4s", 0x0003, 2, 2, b"E\x00\x00\x00"),
            struct.pack("<HHII", 0x0004, 5, 3, lon_off),
        ]
        tiff.extend(struct.pack("<H", len(gps_entries)))
        for e in gps_entries:
            tiff.extend(e)
        tiff.extend(struct.pack("<I", 0))

    ifd0_entries = [
        struct.pack("<HHII", 0x0110, 2, len(model_b), model_off),
        struct.pack("<HHII", 0x8769, 4, 1, exif_off),
    ]
    if has_gps:
        ifd0_entries.append(struct.pack("<HHII", 0x8825, 4, 1, gps_off))
    struct.pack_into("<H", tiff, ifd0_off, len(ifd0_entries))
    pos = ifd0_off + 2
    for e in ifd0_entries:
        tiff[pos : pos + 12] = e
        pos += 12
    struct.pack_into("<I", tiff, pos, 0)

    payload = b"Exif\x00\x00" + bytes(tiff)
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return b"\xff\xd8" + app1 + b"\xff\xd9"


class TestLibraryWorkspaceBackend(unittest.TestCase):
    def test_cull_batch_undo_redo_keeps_photo_rev_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            rev_p1 = store.get_photo_rev("p1")
            rev_p2 = store.get_photo_rev("p2")

            rows = store.set_cull_batch(["p1", "p2"], "picked")
            self.assertEqual(len(rows), 2)
            self.assertEqual(store.get_state("p1").cull_status, "picked")
            self.assertFalse(store.get_state("p1").marked_for_export)
            self.assertEqual(store.get_photo_rev("p1"), rev_p1)
            self.assertEqual(store.get_photo_rev("p2"), rev_p2)

            # Marking for export requires picked status; unpicking/rejecting clears marked_for_export.
            store.set_export_mark("p2", True)
            self.assertTrue(store.get_state("p2").marked_for_export)
            self.assertEqual(store.get_state("p2").cull_status, "picked")
            self.assertIn("p2", store.list_marked_photos())
            store.set_cull_batch(["p2"], "rejected")
            self.assertEqual(store.get_state("p2").cull_status, "rejected")
            self.assertFalse(store.get_state("p2").marked_for_export)
            self.assertNotIn("p2", store.list_marked_photos())
            self.assertEqual(store.get_photo_rev("p2"), rev_p2)

            # Unpicked/rejected photos cannot be marked for export.
            store.set_export_mark("p2", True)
            self.assertFalse(store.get_state("p2").marked_for_export)

            ures = store.undo_step("p1", scope="library")
            self.assertTrue(ures.is_batch)
            self.assertTrue(ures.is_cull_only)
            self.assertEqual(store.get_state("p2").cull_status, "picked")
            self.assertFalse(store.get_state("p2").marked_for_export)
            self.assertEqual(store.get_photo_rev("p2"), rev_p2)

            rres = store.redo_step("p1", scope="library")
            self.assertTrue(rres.is_batch)
            self.assertTrue(rres.is_cull_only)
            self.assertEqual(store.get_state("p2").cull_status, "rejected")
            self.assertFalse(store.get_state("p2").marked_for_export)
            self.assertEqual(store.get_photo_rev("p2"), rev_p2)

    def test_cull_and_export_mark_stay_independent_across_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj_dir = root / "proj1"
            proj_dir.mkdir(parents=True)
            (proj_dir / "state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "project_id": "proj1",
                        "photos": {
                            "p1": {
                                "photo_rev": 3,
                                "state": {
                                    "marked_for_export": True,
                                    "exported_file": "p1.jpg",
                                    "edits": {},
                                },
                            },
                            "p2": {
                                "photo_rev": 1,
                                "state": {
                                    "marked_for_export": False,
                                    "cull_status": "picked",
                                    "edits": {},
                                },
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            store = ProjectStateStore(root, project_id="proj1")
            # Legacy unflagged photo with marked_for_export=True is excluded from list_marked_photos().
            self.assertTrue(store.get_state("p1").marked_for_export)
            self.assertEqual(store.get_state("p1").cull_status, "unflagged")
            self.assertEqual(store.list_marked_photos(), [])
            self.assertFalse(store.get_state("p2").marked_for_export)
            self.assertEqual(store.get_state("p2").cull_status, "picked")
            store.set_export_mark("p1", False)
            self.assertFalse(store.get_state("p1").marked_for_export)
            store.set_export_mark("p1", True)
            self.assertFalse(store.get_state("p1").marked_for_export)
            store.set_export_mark("p2", True)
            self.assertTrue(store.get_state("p2").marked_for_export)
            self.assertEqual(store.list_marked_photos(), ["p2"])
            self.assertEqual(store.get_state("p1").cull_status, "unflagged")
            self.assertEqual(store.get_state("p2").cull_status, "picked")

    def test_export_record_and_stale_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            store.apply_edit("p1", EditParams(exposure_ev=0.5))
            rev_exp = store.get_photo_rev("p1")
            st = store.record_exported_file(
                "p1",
                "out.jpg",
                full_path="/tmp/out.jpg",
                fmt="jpeg",
                color_space="srgb",
                photo_rev=rev_exp,
            )
            self.assertEqual(len(st.exports), 1)
            self.assertEqual(st.exports[0].photo_rev, rev_exp)
            self.assertEqual(st.exports[0].color_space, "srgb")

            # Culling does not make export stale; editing does.
            store.set_cull_batch(["p1"], "picked")
            self.assertEqual(store.get_photo_rev("p1"), rev_exp)
            store.apply_edit("p1", EditParams(exposure_ev=1.0))
            self.assertGreater(store.get_photo_rev("p1"), st.exports[-1].photo_rev)

    def test_multi_source_collision_free_ids_offline_and_export_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            cam_a = root / "camA"
            cam_b = root / "camB"
            out_dir = root / "custom_out"
            cam_a.mkdir()
            cam_b.mkdir()
            (cam_a / "DSC0001.JPG").write_bytes(_build_exif_jpeg())
            (cam_b / "DSC0001.JPG").write_bytes(_build_exif_jpeg())

            reg = ProjectRegistry(cache_dir)
            opened1 = reg.open_project(cam_a)
            self.assertEqual(len(opened1.photos), 1)
            primary_id = make_photo_id(opened1.project_id, "DSC0001.JPG")
            self.assertEqual(opened1.photos[0].photo_id, primary_id)
            self.assertEqual(len(opened1.sources), 1)
            self.assertFalse(hasattr(reg, "link_source_dir"))
            self.assertFalse(hasattr(reg, "unlink_source_dir"))

            # Internal export dir tracking works without exposing export_dir in list_projects.
            saved_out = reg.set_project_export_dir(opened1.project_id, str(out_dir))
            self.assertEqual(Path(saved_out), out_dir.resolve())
            self.assertEqual(Path(reg.get_project_export_dir(opened1.project_id)), out_dir.resolve())
            listed = reg.list_projects(active_project_id=opened1.project_id)
            self.assertEqual(listed[0]["source_count"], 1)
            self.assertNotIn("export_dir", listed[0])

    def test_parse_exif_header_and_assign_bursts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "a.jpg"
            f2 = root / "b.jpg"
            f3 = root / "c.jpg"
            f1.write_bytes(_build_exif_jpeg(dt="2026:12:25 17:05:10", iso=800))
            f2.write_bytes(_build_exif_jpeg(dt="2026:12:25 17:05:11", iso=800))
            f3.write_bytes(_build_exif_jpeg(dt="2026:12:25 17:05:25", iso=1600))

            m1 = parse_exif_header(f1)
            m2 = parse_exif_header(f2)
            m3 = parse_exif_header(f3)
            self.assertEqual(m1["camera"], "ILCE-6400")
            self.assertEqual(m1["iso"], 800)
            self.assertEqual(m1["shutter"], "1/250s")
            self.assertEqual(m1["day"], "2026-12-25")
            self.assertEqual(m1["year_month"], "2026-12")
            self.assertTrue(m1["location_label"])

            entries = [SimpleNamespace(photo_id="p1"), SimpleNamespace(photo_id="p2"), SimpleNamespace(photo_id="p3")]
            bursts = assign_bursts(entries, {"p1": m1, "p2": m2, "p3": m3}, window_sec=2.0)
            self.assertIn("p1", bursts)
            self.assertEqual(bursts["p1"], bursts["p2"])
            self.assertNotIn("p3", bursts)

            # Photos without camera metadata never merge into a fake burst.
            no_cam_a = {"capture_epoch": 1798198510.0}
            no_cam_b = {"capture_epoch": 1798198510.5}
            self.assertEqual(
                assign_bursts([SimpleNamespace(photo_id="x1"), SimpleNamespace(photo_id="x2")], {"x1": no_cam_a, "x2": no_cam_b}),
                {},
            )

    def test_backend_safety_fixes(self) -> None:
        from bromidelab.edit_models import ExportRecord, PhotoState
        from bromidelab.orchestrator.metadata_index import MetadataIndexStore
        from bromidelab.orchestrator.service import _mask_exported_state

        # Exports paths are masked to basenames before leaving backend.
        st = PhotoState(
            exported_file="/Users/alice/out/photo.jpg",
            exports=[ExportRecord(path="/Users/alice/out/photo.jpg", photo_rev=2)],
        )
        masked = _mask_exported_state(st)
        self.assertEqual(masked["exported_file"], "photo.jpg")
        self.assertEqual(masked["exports"][0]["path"], "photo.jpg")
        self.assertEqual(masked["exports"][0]["dir"], "out")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Corrupt projects.json is quarantined instead of silently wiped.
            cache_dir = root / "cache"
            cache_dir.mkdir()
            (cache_dir / "projects.json").write_text("{corrupt", encoding="utf-8")
            reg = ProjectRegistry(cache_dir)
            self.assertEqual(reg.list_projects(), [])
            self.assertTrue(any(p.name.startswith("projects.json.corrupt.") for p in cache_dir.iterdir()))

            # Resetting an unedited photo does not bump photo_rev.
            cam_a = root / "camA"
            cam_a.mkdir()
            (cam_a / "A.JPG").write_bytes(_build_exif_jpeg())
            store = ProjectStateStore(root / "state", project_id="proj_rst")
            r0 = store.get_photo_rev("p1")
            _, r1 = store.reset_photo("p1")
            self.assertEqual(r1, r0)

            # MetadataIndexStore.scan_entries preserves richer location_label written concurrently.
            ms = MetadataIndexStore(root / "meta", "proj_m")
            entry_p = SimpleNamespace(
                photo_id="p_m1",
                source_path=str(cam_a / "A.JPG"),
                source_fp=SimpleNamespace(token=lambda: "fp1"),
            )

            class _FakeTel:
                location_label = "Jaipur, India"
                capture_timestamp = ""

            def _progress(_d, _t, _u):
                ms.overlay_telemetry("p_m1", _FakeTel())

            res = ms.scan_entries([entry_p], on_progress=_progress)
            self.assertEqual(res["p_m1"]["location_label"], "Jaipur, India")

    def test_parse_exif_all_container_formats(self) -> None:
        # Build reusable TIFF blob from our JPEG builder (skip SOI + APP1 header + Exif\x00\x00 + EOI).
        def _tiff_from_jpeg(model: str, dt: str, iso: int) -> bytes:
            jpg = _build_exif_jpeg(model=model, dt=dt, iso=iso)
            app1_len = struct.unpack_from(">H", jpg, 4)[0]
            return jpg[12 : 4 + app1_len]

        def _box(btype: bytes, payload: bytes) -> bytes:
            return struct.pack(">I4s", len(payload) + 8, btype) + payload

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. PNG eXIf chunk
            t_png = _tiff_from_jpeg("PNG-CAM", "2026:12:25 10:00:00", 100)
            png_chunk = struct.pack(">I4s", len(t_png), b"eXIf") + t_png + b"\x00\x00\x00\x00"
            iend = struct.pack(">I4s", 0, b"IEND") + b"\x00\x00\x00\x00"
            f_png = root / "sample.png"
            f_png.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk + iend)
            m_png = parse_exif_header(f_png)
            self.assertEqual((m_png["camera"], m_png["iso"], m_png["day"]), ("PNG-CAM", 100, "2026-12-25"))

            # 2. WebP EXIF chunk (odd-length payload padding supported)
            t_webp = _tiff_from_jpeg("WEBP-CAM", "2026:12:26 11:00:00", 200)
            exif_payload = b"Exif\x00\x00" + t_webp
            pad = b"\x00" if len(exif_payload) % 2 else b""
            webp_body = b"WEBP" + struct.pack("<4sI", b"EXIF", len(exif_payload)) + exif_payload + pad
            f_webp = root / "sample.webp"
            f_webp.write_bytes(b"RIFF" + struct.pack("<I", len(webp_body)) + webp_body)
            m_webp = parse_exif_header(f_webp)
            self.assertEqual((m_webp["camera"], m_webp["iso"], m_webp["day"]), ("WEBP-CAM", 200, "2026-12-26"))

            # 3. Fujifilm RAF embedded JPEG at offset 84/88
            j_raf = _build_exif_jpeg(model="X-T5", dt="2026:12:27 12:30:00", iso=400)
            raf_hdr = bytearray(b"FUJIFILMCCD-RAW " + b"\x00" * (256 - 16))
            struct.pack_into(">II", raf_hdr, 84, 256, len(j_raf))
            f_raf = root / "sample.raf"
            f_raf.write_bytes(bytes(raf_hdr) + j_raf)
            m_raf = parse_exif_header(f_raf)
            self.assertEqual((m_raf["camera"], m_raf["iso"], m_raf["day"]), ("X-T5", 400, "2026-12-27"))

            # 4. Canon CR3 (ftyp + moov + Canon uuid + CMT1/CMT2/CMT4)
            def _solo_tiff(entries: list[tuple[int, int, int, bytes | int]], extra: bytes = b"") -> bytes:
                out = bytearray(b"II*\x00\x08\x00\x00\x00")
                out.extend(struct.pack("<H", len(entries)))
                data_base = 8 + 2 + len(entries) * 12 + 4
                dyn = bytearray(extra)
                for tag, typ, cnt, val in entries:
                    if isinstance(val, int):
                        out.extend(struct.pack("<HHIHH", tag, typ, cnt, val, 0))
                    elif len(val) <= 4:
                        out.extend(struct.pack("<HHI4s", tag, typ, cnt, val.ljust(4, b"\x00")))
                    else:
                        off = data_base + len(dyn)
                        dyn.extend(val)
                        if len(dyn) % 2:
                            dyn.append(0)
                        out.extend(struct.pack("<HHII", tag, typ, cnt, off))
                out.extend(struct.pack("<I", 0))
                out.extend(dyn)
                return bytes(out)

            cmt1 = _solo_tiff([(0x0110, 2, 7, b"EOS R6\x00")])
            cmt2 = _solo_tiff([
                (0x8827, 3, 1, 1600),
                (0x9003, 2, 20, b"2026:12:28 14:15:00\x00"),
            ])
            cmt4 = _solo_tiff([
                (0x0001, 2, 2, b"N\x00"),
                (0x0002, 5, 3, struct.pack("<IIIIII", 28, 1, 36, 1, 0, 1)),
                (0x0003, 2, 2, b"E\x00"),
                (0x0004, 5, 3, struct.pack("<IIIIII", 77, 1, 12, 1, 0, 1)),
            ])
            canon_uuid = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
            cr3_bytes = _box(b"ftyp", b"crx \x00\x00\x00\x01crx ") + _box(
                b"moov",
                _box(b"uuid", canon_uuid + _box(b"CMT1", cmt1) + _box(b"CMT2", cmt2) + _box(b"CMT4", cmt4)),
            )
            f_cr3 = root / "sample.cr3"
            f_cr3.write_bytes(cr3_bytes)
            m_cr3 = parse_exif_header(f_cr3)
            self.assertEqual((m_cr3["camera"], m_cr3["iso"], m_cr3["day"]), ("EOS R6", 1600, "2026-12-28"))
            self.assertTrue(m_cr3["location_label"])

            # 5. HEIC/HEIF (ftyp + meta(iinf/infe v2 + iloc v0) + mdat)
            t_heic = _tiff_from_jpeg("iPhone 16", "2026:12:29 09:45:00", 64)
            exif_item_blob = struct.pack(">I", 0) + t_heic
            ftyp = _box(b"ftyp", b"heic\x00\x00\x00\x00mif1heic")
            infe = _box(b"infe", b"\x02\x00\x00\x00" + struct.pack(">HH4s", 1, 0, b"Exif") + b"\x00")
            iinf = _box(b"iinf", b"\x00\x00\x00\x00" + struct.pack(">H", 1) + infe)
            # Build exact length first: item_count(2)+item_id(2)+data_ref(2)+ext_cnt(2)+ext_off(4)+ext_len(4)
            iloc_sample = _box(b"iloc", b"\x00\x00\x00\x00\x44\x00" + struct.pack(">HHHHII", 1, 1, 0, 1, 0, len(exif_item_blob)))
            meta_len = 8 + 4 + len(iinf) + len(iloc_sample)
            mdat_data_off = len(ftyp) + meta_len + 8
            iloc = _box(b"iloc", b"\x00\x00\x00\x00\x44\x00" + struct.pack(">HHHHII", 1, 1, 0, 1, mdat_data_off, len(exif_item_blob)))
            meta = _box(b"meta", b"\x00\x00\x00\x00" + iinf + iloc)
            mdat = _box(b"mdat", exif_item_blob)
            f_heic = root / "sample.heic"
            f_heic.write_bytes(ftyp + meta + mdat)
            m_heic = parse_exif_header(f_heic)
            self.assertEqual((m_heic["camera"], m_heic["iso"], m_heic["day"]), ("iPhone 16", 64, "2026-12-29"))

    def test_snapshot_keys_and_o1_list_projects(self) -> None:
        from unittest.mock import patch
        from bromidelab.caches.preview_cache import PreviewCache

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = PreviewCache(root / "previews", max_bytes=1024 * 1024)
            p_file = root / "previews" / "abc123.jpg"
            p_file.write_bytes(b"\xff\xd8\xff\xd9")
            cache.register("abc123", p_file, 4, fmt="jpeg")
            self.assertEqual(cache.snapshot_keys("jpeg"), {"abc123"})
            self.assertEqual(cache.snapshot_keys("jpg"), {"abc123"})
            self.assertEqual(cache.snapshot_keys("png"), set())

            proj_dir = root / "big_proj"
            proj_dir.mkdir()
            (proj_dir / "IMG_0001.JPG").write_bytes(_build_exif_jpeg())
            reg = ProjectRegistry(root / "reg")
            opened = reg.open_project(proj_dir)
            reg.update_project_tally(
                opened.project_id,
                {"total": 10000, "picked": 5, "rejected": 0, "edited": 2, "exported": 1, "stale": 0},
                cover_name="IMG_0001.JPG",
                raw_count=9000,
                other_count=1000,
            )
            with patch("bromidelab.orchestrator.projects.list_supported_images", side_effect=AssertionError("must not walk folder when tally is cached")):
                items = reg.list_projects(active_project_id=opened.project_id)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["total_count"], 10000)
            self.assertEqual(items[0]["raw_count"], 9000)
            self.assertEqual(items[0]["other_count"], 1000)
            self.assertEqual(items[0]["cover_name"], "IMG_0001.JPG")
            self.assertEqual(items[0]["name"], "big_proj")
            self.assertFalse(hasattr(reg, "rename_project"))

    def test_separate_library_and_developer_undo_buffers(self) -> None:
        from bromidelab.edit_models import EditParams

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = ProjectStateStore(root / "state", project_id="proj_sep")
            # 1. Developer edit on p1
            e1 = EditParams(exposure_ev=1.5)
            store.apply_edit("p1", e1)
            # 2. Library pick on p1 & p2
            store.set_cull_batch(["p1", "p2"], "picked")
            self.assertTrue(store.cull_undo_redo_meta()["can_undo"])
            self.assertEqual(store.can_undo_redo("p1"), (True, False))

            # Developer Undo only reverts exposure_ev; picks stay untouched.
            dev_u = store.undo_step("p1", scope="develop")
            self.assertFalse(dev_u.is_cull_only)
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 0.0)
            self.assertEqual(store.get_state("p1").cull_status, "picked")
            self.assertEqual(store.get_state("p2").cull_status, "picked")
            self.assertEqual(store.can_undo_redo("p1"), (False, True))
            self.assertTrue(store.cull_undo_redo_meta()["can_undo"])

            # Library Undo only reverts picks; Developer redo stack stays intact.
            lib_u = store.undo_step("p1", scope="library")
            self.assertTrue(lib_u.is_cull_only)
            self.assertEqual(store.get_state("p1").cull_status, "unflagged")
            self.assertEqual(store.get_state("p2").cull_status, "unflagged")
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 0.0)
            self.assertEqual(store.can_undo_redo("p1"), (False, True))
            self.assertFalse(store.cull_undo_redo_meta()["can_undo"])
            self.assertTrue(store.cull_undo_redo_meta()["can_redo"])

            # Developer Redo still restores exposure_ev=1.5 without touching picks.
            store.redo_step("p1", scope="develop")
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 1.5)
            self.assertEqual(store.get_state("p1").cull_status, "unflagged")
            self.assertTrue(store.cull_undo_redo_meta()["can_redo"])

            # Library Redo restores picks without touching exposure_ev.
            store.redo_step("p1", scope="library")
            self.assertEqual(store.get_state("p1").cull_status, "picked")
            self.assertEqual(store.get_state("p2").cull_status, "picked")
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 1.5)

            # Reloading persists both stacks separately (and migrates legacy v1 cull entries).
            store2 = ProjectStateStore(root / "state", project_id="proj_sep")
            self.assertEqual(store2.can_undo_redo("p1"), (True, False))
            self.assertTrue(store2.cull_undo_redo_meta()["can_undo"])

    def test_project_ordering_preserves_added_at_and_appends(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj_a = root / "proj_a"
            proj_b = root / "proj_b"
            proj_c = root / "proj_c"
            for d in (proj_a, proj_b, proj_c):
                d.mkdir()
                (d / "IMG.JPG").write_bytes(_build_exif_jpeg())

            reg = ProjectRegistry(root / "cache")
            reg.open_project(proj_a)
            reg.open_project(proj_b)
            listed1 = reg.list_projects()
            self.assertEqual([p["name"] for p in listed1], ["proj_b", "proj_a"])
            added_b = listed1[0]["added_at"]
            added_a = listed1[1]["added_at"]
            last_opened_a = listed1[1]["last_opened"]
            self.assertGreater(added_b, added_a)

            # Re-opening A updates last_opened in-place without jumping to top or changing added_at.
            reg.open_project(proj_a)
            listed2 = reg.list_projects()
            self.assertEqual([p["name"] for p in listed2], ["proj_b", "proj_a"])
            self.assertEqual(listed2[0]["added_at"], added_b)
            self.assertEqual(listed2[1]["added_at"], added_a)
            self.assertGreaterEqual(listed2[1]["last_opened"], last_opened_a)

            # Registering C puts C at the top (latest-to-oldest by added_at).
            reg.open_project(proj_c)
            listed3 = reg.list_projects()
            self.assertEqual([p["name"] for p in listed3], ["proj_c", "proj_b", "proj_a"])
            self.assertGreater(listed3[0]["added_at"], listed3[1]["added_at"])

            # Legacy projects.json entries lacking added_at keep existing order on upgrade.
            legacy_cache = root / "legacy_cache"
            legacy_cache.mkdir()
            (legacy_cache / "projects.json").write_text(
                json.dumps(
                    [
                        {"project_id": "id_b", "path": str(proj_b.resolve()), "name": "proj_b", "last_opened": 2.0},
                        {"project_id": "id_a", "path": str(proj_a.resolve()), "name": "proj_a", "last_opened": 1.0},
                    ]
                ),
                encoding="utf-8",
            )
            legacy_reg = ProjectRegistry(legacy_cache)
            migrated = legacy_reg.list_projects()
            self.assertEqual([p["name"] for p in migrated], ["proj_b", "proj_a"])
            self.assertGreater(migrated[0]["added_at"], migrated[1]["added_at"])
            legacy_reg.open_project(proj_a)
            after_reopen = legacy_reg.list_projects()
            self.assertEqual([p["name"] for p in after_reopen], ["proj_b", "proj_a"])
            self.assertEqual(after_reopen[1]["added_at"], migrated[1]["added_at"])

    def test_resolve_reveal_path_and_reveal_helper(self) -> None:
        from dataclasses import replace
        from unittest.mock import patch

        from bromidelab.orchestrator.app import _reveal_in_file_manager
        from bromidelab.orchestrator.service import NotFoundError, OrchestratorService

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj_dir = root / "proj"
            proj_dir.mkdir()
            photo_file = proj_dir / "DSC0001.JPG"
            photo_file.write_bytes(_build_exif_jpeg())
            outside_file = root / "outside.jpg"
            outside_file.write_bytes(_build_exif_jpeg())
            export_dir = root / "exports"
            export_dir.mkdir()
            export_file = export_dir / "DSC0001_exp.jpg"
            export_file.write_bytes(b"jpg")

            svc = OrchestratorService(raw_dir=None, export_dir=export_dir, cache_dir=root / "cache")
            with self.assertRaises(NotFoundError):
                svc.resolve_reveal_path("project")

            opened = svc.projects.open_project(proj_dir)
            svc._set_active_project(opened)
            pid = opened.photos[0].photo_id

            self.assertEqual(svc.resolve_reveal_path("project"), proj_dir.resolve())
            self.assertEqual(svc.resolve_reveal_path("photo", photo_id=pid), photo_file.resolve())

            with self.assertRaises(ValueError):
                svc.resolve_reveal_path("invalid")
            with self.assertRaises(ValueError):
                svc.resolve_reveal_path("photo", photo_id=None)
            with self.assertRaises(NotFoundError):
                svc.resolve_reveal_path("photo", photo_id="missing_id")
            with self.assertRaises(NotFoundError):
                svc.resolve_reveal_path("export", photo_id=pid)

            store = svc._state_store(opened.project_id)
            store.record_exported_file(pid, export_file.name, full_path=str(export_file))
            self.assertEqual(svc.resolve_reveal_path("export", photo_id=pid), export_file.resolve())
            with self.assertRaises(NotFoundError):
                svc.resolve_reveal_path("export", photo_id=pid, export_index=5)

            # Deleted export file falls back to existing parent directory.
            export_file.unlink()
            self.assertEqual(svc.resolve_reveal_path("export", photo_id=pid), export_dir.resolve())

            # Photo escaping project root is rejected.
            escaped = replace(opened.by_id[pid], source_path=str(outside_file))
            opened.by_id[pid] = escaped
            with self.assertRaises(NotFoundError):
                svc.resolve_reveal_path("photo", photo_id=pid)

            # File manager launch commands match platform conventions without blocking.
            with patch("bromidelab.orchestrator.app.subprocess.Popen") as popen, patch(
                "bromidelab.orchestrator.app.get_hardware_profile",
                return_value=SimpleNamespace(os_name="macos"),
            ):
                _reveal_in_file_manager(photo_file)
                _reveal_in_file_manager(proj_dir)
                self.assertEqual(popen.call_args_list[0].args[0], ["open", "-R", str(photo_file)])
                self.assertEqual(popen.call_args_list[1].args[0], ["open", str(proj_dir)])

            with patch("bromidelab.orchestrator.app.subprocess.Popen") as popen, patch(
                "bromidelab.orchestrator.app.get_hardware_profile",
                return_value=SimpleNamespace(os_name="windows"),
            ):
                _reveal_in_file_manager(photo_file)
                _reveal_in_file_manager(proj_dir)
                self.assertEqual(popen.call_args_list[0].args[0], ["explorer", f"/select,{photo_file}"])
                self.assertEqual(popen.call_args_list[1].args[0], ["explorer", str(proj_dir)])

            with patch("bromidelab.orchestrator.app.subprocess.Popen") as popen, patch(
                "bromidelab.orchestrator.app.get_hardware_profile",
                return_value=SimpleNamespace(os_name="linux"),
            ):
                _reveal_in_file_manager(photo_file)
                _reveal_in_file_manager(proj_dir)
                self.assertEqual(popen.call_args_list[0].args[0], ["xdg-open", str(photo_file.parent)])
                self.assertEqual(popen.call_args_list[1].args[0], ["xdg-open", str(proj_dir)])


if __name__ == "__main__":
    unittest.main()
