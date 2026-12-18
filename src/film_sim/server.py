"""FastAPI Darkroom server for Lightroom-style RAW editing with Film Simulations."""

from collections import OrderedDict
import hashlib
import io
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from film_sim.denoise import recommend_nr_for_sigma, run_oidn_subgrid
from film_sim.engine import apply_geometry, render_photo
from film_sim.models import (
    HSL_BANDS,
    STOCK_SPECS,
    EditParams,
    PhotoState,
    SceneTelemetry,
    get_stock_spec,
)
from film_sim.pipeline import process_image
from film_sim.raw_io import (
    RAW_EXTENSIONS,
    downsample_proxy,
    extract_telemetry,
    linear_rec2020_to_srgb_uint8,
    load_linear_frame,
)

STATIC_DIR = Path(__file__).parent / "static"


class BatchApplyRequest(BaseModel):
    edits: EditParams
    target_names: list[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    format: Literal["jpeg", "png", "tiff", "webp"] = "jpeg"
    quality: int = Field(default=96, ge=60, le=100)
    max_edge: int | None = Field(default=None, ge=512, le=12000)
    out_dir: str | None = None


class OpenFolderRequest(BaseModel):
    folder_path: str


class WorkbenchService:
    """Manages cached 1024px linear proxies, live Lightroom state, and full-res exports."""

    def __init__(
        self,
        raw_dir: Path,
        *,
        export_dir: Path = Path("out/ui"),
        cache_dir: Path = Path(".cache/ui"),
    ) -> None:
        self._initial_raw_dir = raw_dir.resolve()
        self.raw_dir = raw_dir
        self.export_dir = export_dir
        self.cache_root = cache_dir
        self.cache_dir = cache_dir

        self._decode_sem = threading.Semaphore(2)
        self._photo_locks: dict[str, threading.RLock] = {}
        self._photo_locks_guard = threading.Lock()
        self._proxy_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._oidn_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lru_lock = threading.Lock()

    def switch_folder(self, new_dir: Path) -> None:
        """Switch active RAW/image folder cleanly with isolated proxy cache."""
        resolved = new_dir.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a valid folder: {new_dir}")
        self.raw_dir = resolved
        if resolved == self._initial_raw_dir:
            self.cache_dir = self.cache_root
        else:
            key = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
            self.cache_dir = self.cache_root / "_folders" / f"{resolved.name}_{key}"
        with self._lru_lock:
            self._proxy_lru.clear()
            self._oidn_lru.clear()

    def _lru_key(self, path: Path) -> str:
        return f"{self.cache_dir}::{path.name}"

    def _get_lock(self, path: Path) -> threading.RLock:
        k = self._lru_key(path)
        with self._photo_locks_guard:
            if k not in self._photo_locks:
                self._photo_locks[k] = threading.RLock()
            return self._photo_locks[k]

    def list_raw_files(self) -> list[Path]:
        if not self.raw_dir.exists():
            return []
        allowed = RAW_EXTENSIONS | {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
        return sorted(
            p for p in self.raw_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed
        )

    def resolve_photo(self, name: str) -> Path:
        for p in self.list_raw_files():
            if p.name == name:
                return p
        raise HTTPException(status_code=404, detail=f"Photo not found: {name}")

    def _photo_cache_dir(self, path: Path) -> Path:
        d = self.cache_dir / path.stem
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _ensure_cached(
        self, path: Path, *, force_reanalyze: bool = False
    ) -> tuple[np.ndarray, SceneTelemetry]:
        """Decode RAW into cached 1024px linear proxy, original preview, thumb, and telemetry."""
        cdir = self._photo_cache_dir(path)
        proxy_path = cdir / "proxy.npy"
        tel_path = cdir / "telemetry.json"
        orig_path = cdir / "original.jpg"
        thumb_path = cdir / "thumb.jpg"
        v3_marker = cdir / ".cache_v3_dht"
        lkey = self._lru_key(path)

        with self._get_lock(path):
            if (
                not force_reanalyze
                and v3_marker.exists()
                and proxy_path.exists()
                and tel_path.exists()
                and orig_path.exists()
                and thumb_path.exists()
            ):
                with self._lru_lock:
                    if lkey in self._proxy_lru:
                        self._proxy_lru.move_to_end(lkey)
                        proxy = self._proxy_lru[lkey]
                    else:
                        proxy = np.load(proxy_path)
                        self._proxy_lru[lkey] = proxy
                        if len(self._proxy_lru) > 8:
                            self._proxy_lru.popitem(last=False)
                tel = SceneTelemetry.model_validate_json(tel_path.read_text(encoding="utf-8"))
                return proxy, tel

            with self._decode_sem:
                frame = load_linear_frame(path)
                tel = extract_telemetry(frame)
                proxy = downsample_proxy(frame.linear_rec2020, max_edge=1024)
                neutral_u8 = linear_rec2020_to_srgb_uint8(proxy)

                np.save(proxy_path, proxy)
                tel_path.write_text(tel.model_dump_json(indent=2), encoding="utf-8")

                orig_im = Image.fromarray(neutral_u8)
                orig_im.save(orig_path, format="JPEG", quality=92)
                thumb_im = orig_im.copy()
                thumb_im.thumbnail((280, 280), Image.Resampling.LANCZOS)
                thumb_im.save(thumb_path, format="JPEG", quality=82)

                # Clear stale artifacts whenever RAW decode cache upgrades or re-decodes
                for stale in (cdir / "proxy_oidn.npy", cdir / "edited.jpg", cdir / "thumb_edited.jpg"):
                    if stale.exists():
                        stale.unlink()
                with self._lru_lock:
                    self._oidn_lru.pop(lkey, None)

                if not v3_marker.exists():
                    state_path = cdir / "state.json"
                    if state_path.exists():
                        st = self.load_state(path)
                        spec = get_stock_spec(st.edits.stock_id)
                        st.edits.halation = spec.default_halation
                        st.edits.halation_threshold = spec.default_halation_thresh
                        st.edits.halation_spread = spec.default_halation_spread
                        self.save_state(path, st)
                    v3_marker.write_text("3", encoding="utf-8")

            with self._lru_lock:
                self._proxy_lru[lkey] = proxy
                self._proxy_lru.move_to_end(lkey)
                if len(self._proxy_lru) > 8:
                    self._proxy_lru.popitem(last=False)
            return proxy, tel

    def _ensure_oidn_proxy(self, path: Path, proxy: np.ndarray) -> np.ndarray:
        """Lazily compute and cache the 2x2 subgrid Metal OIDN base proxy once per RAW."""
        cdir = self._photo_cache_dir(path)
        oidn_path = cdir / "proxy_oidn.npy"
        lkey = self._lru_key(path)
        with self._get_lock(path):
            with self._lru_lock:
                if lkey in self._oidn_lru:
                    self._oidn_lru.move_to_end(lkey)
                    return self._oidn_lru[lkey]
            if oidn_path.exists():
                oidn_proxy = np.load(oidn_path)
            else:
                oidn_proxy = run_oidn_subgrid(proxy, is_proxy=True)
                np.save(oidn_path, oidn_proxy)
            with self._lru_lock:
                self._oidn_lru[lkey] = oidn_proxy
                self._oidn_lru.move_to_end(lkey)
                if len(self._oidn_lru) > 8:
                    self._oidn_lru.popitem(last=False)
            return oidn_proxy

    def load_state(self, path: Path) -> PhotoState:
        """Load PhotoState cleanly, resetting legacy grain/AI schemas to clean defaults."""
        cdir = self._photo_cache_dir(path)
        state_path = cdir / "state.json"
        if state_path.exists():
            try:
                raw_obj = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(raw_obj, dict) and "edits" in raw_obj:
                    st = PhotoState.model_validate(raw_obj)
                    st.edits = EditParams.sanitize(st.edits.model_dump())
                    return st
                # Clean migration away from legacy grain/AI state schema
                stock_id = raw_obj.get("stock_id", "neutral") if isinstance(raw_obj, dict) else "neutral"
                if stock_id not in STOCK_SPECS:
                    stock_id = "neutral"
                st = PhotoState(edits=EditParams(stock_id=stock_id))
                state_path.write_text(st.model_dump_json(indent=2), encoding="utf-8")
                # Remove stale AI/grain edited preview so clean version renders freshly
                edited_path = cdir / "edited.jpg"
                if edited_path.exists():
                    edited_path.unlink()
                return st
            except Exception:
                pass

        st = PhotoState()
        state_path.write_text(st.model_dump_json(indent=2), encoding="utf-8")
        return st

    def save_state(self, path: Path, state: PhotoState) -> None:
        cdir = self._photo_cache_dir(path)
        (cdir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    def render_edited_proxy(
        self, path: Path, state: PhotoState, *, persist: bool = True, apply_crop: bool = True
    ) -> bytes:
        with self._get_lock(path):
            proxy, _ = self._ensure_cached(path)
            oidn_proxy = None
            if state.edits.chroma_nr > 1e-3 or state.edits.luma_nr > 1e-3:
                oidn_proxy = self._ensure_oidn_proxy(path, proxy)
            t0 = time.perf_counter()
            edited_u8 = render_photo(
                proxy,
                edits=state.edits,
                is_proxy=True,
                apply_crop=apply_crop,
                oidn_linear=oidn_proxy,
            )
            state.last_render_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            buf = io.BytesIO()
            edited_im = Image.fromarray(edited_u8)
            edited_im.save(buf, format="JPEG", quality=92)
            jpg_bytes = buf.getvalue()

            if persist and apply_crop:
                cdir = self._photo_cache_dir(path)
                (cdir / "edited.jpg").write_bytes(jpg_bytes)
                thumb_im = edited_im.copy()
                thumb_im.thumbnail((240, 240), Image.Resampling.LANCZOS)
                thumb_im.save(cdir / "thumb_edited.jpg", format="JPEG", quality=80)
                self.save_state(path, state)
            return jpg_bytes

    def get_edited_bytes(self, path: Path, *, uncropped: bool = False) -> bytes:
        if uncropped:
            state = self.load_state(path)
            return self.render_edited_proxy(path, state, persist=False, apply_crop=False)
        edited_path = self._photo_cache_dir(path) / "edited.jpg"
        if edited_path.exists():
            return edited_path.read_bytes()
        state = self.load_state(path)
        return self.render_edited_proxy(path, state)

    def reset_photo(self, path: Path) -> PhotoState:
        with self._get_lock(path):
            state = PhotoState(edits=EditParams())
            self.render_edited_proxy(path, state)
            return state

    def reset_all(self) -> int:
        files = self.list_raw_files()
        for p in files:
            self.reset_photo(p)
        return len(files)

    def warm_all(self) -> None:
        for path in self.list_raw_files():
            self._ensure_cached(path)
            state = self.load_state(path)
            edited_path = self._photo_cache_dir(path) / "edited.jpg"
            if not edited_path.exists():
                self.render_edited_proxy(path, state)


def create_app(
    raw_dir: Path = Path("sample-raws"),
    export_dir: Path = Path("out/ui"),
    cache_dir: Path = Path(".cache/ui"),
) -> FastAPI:
    """Create the FastAPI Lightroom + Film Simulation Studio app."""
    svc = WorkbenchService(
        raw_dir=raw_dir,
        export_dir=export_dir,
        cache_dir=cache_dir,
    )
    app = FastAPI(title="Lumen Darkroom · Film Simulation Studio")
    app.state.svc = svc

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/{asset_name}")
    def get_static_asset(asset_name: str) -> FileResponse:
        if "/" in asset_name or "\\" in asset_name or asset_name not in ("styles.css", "app.js"):
            raise HTTPException(status_code=404, detail="Asset not found")
        media = "text/css" if asset_name.endswith(".css") else "application/javascript"
        return FileResponse(
            STATIC_DIR / asset_name,
            media_type=media,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/config")
    def get_config() -> Response:
        payload = {
            "raw_dir": str(svc.raw_dir),
            "export_dir": str(svc.export_dir),
            "hsl_bands": list(HSL_BANDS),
            "default_edits": EditParams().model_dump(),
            "stocks": [s.model_dump() for s in STOCK_SPECS.values()],
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos")
    def list_photos() -> list[dict]:
        items: list[dict] = []
        for path in svc.list_raw_files():
            _, tel = svc._ensure_cached(path)
            state = svc.load_state(path)
            acc_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=False)
            mod_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=True)
            items.append(
                {
                    "name": path.name,
                    "stem": path.stem,
                    "telemetry": tel.model_dump(),
                    "recommended_nr": {
                        "accurate": {"chroma_nr": acc_nr[0], "luma_nr": acc_nr[1]},
                        "modern": {"chroma_nr": mod_nr[0], "luma_nr": mod_nr[1]},
                    },
                    "state": state.model_dump(),
                }
            )
        return items

    @app.post("/api/folder/pick")
    def pick_folder_macos() -> dict:
        try:
            chosen = subprocess.check_output(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose folder with prompt "Select RAW Photos Folder")',
                ],
                text=True,
                stderr=subprocess.PIPE,
                timeout=120.0,
            ).strip()
        except subprocess.CalledProcessError:
            return {"cancelled": True}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Folder picker failed: {exc}")

        if not chosen:
            return {"cancelled": True}
        svc.switch_folder(Path(chosen))
        return {"cancelled": False, "raw_dir": str(svc.raw_dir), "count": len(svc.list_raw_files())}

    @app.post("/api/folder/open")
    def open_folder_path(req: OpenFolderRequest) -> dict:
        svc.switch_folder(Path(req.folder_path))
        return {"raw_dir": str(svc.raw_dir), "count": len(svc.list_raw_files())}

    @app.post("/api/reset-all")
    def reset_all_photos() -> dict:
        return {"reset_count": svc.reset_all()}

    @app.get("/api/photos/{name}/thumb")
    def get_thumb(name: str) -> Response:
        p = svc.resolve_photo(name)
        svc._ensure_cached(p)
        cdir = svc._photo_cache_dir(p)
        ed_thumb = cdir / "thumb_edited.jpg"
        fp = ed_thumb if ed_thumb.exists() else (cdir / "thumb.jpg")
        return Response(
            content=fp.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos/{name}/original")
    def get_original(name: str, match: int = Query(default=0)) -> Response:
        p = svc.resolve_photo(name)
        svc._ensure_cached(p)
        orig_bytes = (svc._photo_cache_dir(p) / "original.jpg").read_bytes()
        if match:
            state = svc.load_state(p)
            orig_u8 = np.asarray(Image.open(io.BytesIO(orig_bytes)).convert("RGB"), dtype=np.uint8)
            aligned = apply_geometry(orig_u8, state.edits)
            buf = io.BytesIO()
            Image.fromarray(aligned).save(buf, format="JPEG", quality=92)
            orig_bytes = buf.getvalue()
        return Response(
            content=orig_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos/{name}/edited")
    def get_edited(name: str, uncropped: int = Query(default=0)) -> Response:
        p = svc.resolve_photo(name)
        data = svc.get_edited_bytes(p, uncropped=bool(uncropped))
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/photos/{name}/reanalyze")
    def reanalyze_photo(name: str) -> dict:
        p = svc.resolve_photo(name)
        _, tel = svc._ensure_cached(p, force_reanalyze=True)
        state = svc.load_state(p)
        svc.render_edited_proxy(p, state)
        acc_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=False)
        mod_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=True)
        return {
            "telemetry": tel.model_dump(),
            "recommended_nr": {
                "accurate": {"chroma_nr": acc_nr[0], "luma_nr": acc_nr[1]},
                "modern": {"chroma_nr": mod_nr[0], "luma_nr": mod_nr[1]},
            },
            "state": state.model_dump(),
        }

    @app.post("/api/photos/{name}/reset")
    def reset_single_photo(name: str) -> dict:
        p = svc.resolve_photo(name)
        return {"state": svc.reset_photo(p).model_dump()}

    @app.post("/api/photos/{name}/state")
    def update_state(name: str, req: EditParams) -> dict:
        p = svc.resolve_photo(name)
        clean_edits = EditParams.sanitize(req.model_dump())
        with svc._get_lock(p):
            prev = svc.load_state(p)
            state = PhotoState(
                edits=clean_edits,
                exported_file=prev.exported_file,
            )
            svc.render_edited_proxy(p, state)
        return {"state": state.model_dump()}

    @app.post("/api/batch/apply")
    def batch_apply_edits(req: BatchApplyRequest) -> dict:
        clean_edits = EditParams.sanitize(req.edits.model_dump())
        targets = [svc.resolve_photo(n) for n in req.target_names] if req.target_names else svc.list_raw_files()
        updated = []
        for p in targets:
            with svc._get_lock(p):
                prev = svc.load_state(p)
                # Copy develop/film tweaks cleanly without overwriting another photo's specific crop/orientation
                per_photo = clean_edits.model_copy(
                    update={
                        "rotate_deg": prev.edits.rotate_deg,
                        "rotate_90": prev.edits.rotate_90,
                        "flip_h": prev.edits.flip_h,
                        "crop_x": prev.edits.crop_x,
                        "crop_y": prev.edits.crop_y,
                        "crop_w": prev.edits.crop_w,
                        "crop_h": prev.edits.crop_h,
                        "crop_aspect": prev.edits.crop_aspect,
                    }
                )
                state = PhotoState(
                    edits=per_photo,
                    exported_file=prev.exported_file,
                )
                svc.render_edited_proxy(p, state)
                updated.append({"name": p.name, "state": state.model_dump()})
        return {"count": len(updated), "updated": updated}

    @app.post("/api/photos/{name}/export")
    def export_fullres(name: str, req: ExportRequest | None = None) -> dict:
        req = req or ExportRequest()
        p = svc.resolve_photo(name)
        state = svc.load_state(p)
        spec = get_stock_spec(state.edits.stock_id)
        out_root = Path(req.out_dir).expanduser() if req.out_dir else svc.export_dir
        ext = "jpg" if req.format == "jpeg" else ("tif" if req.format == "tiff" else req.format)
        out_path = out_root / f"{p.stem}_{spec.stock_id}.{ext}"

        res = process_image(
            p,
            out_path,
            edits=state.edits,
            fmt=req.format,
            quality=req.quality,
            max_edge=req.max_edge,
        )
        with svc._get_lock(p):
            state.exported_file = str(out_path)
            svc.save_state(p, state)

        return {
            "exported_file": str(out_path),
            "width": res.width,
            "height": res.height,
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "elapsed_s": res.elapsed_s,
        }

    return app
