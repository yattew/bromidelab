"""FastAPI Darkroom server for BromideLab RAW editing with Film Simulations."""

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
    ALLOWED_IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    downsample_proxy,
    extract_fast_thumbnail,
    extract_telemetry,
    linear_rec2020_to_srgb_uint8,
    list_supported_images,
    load_linear_frame,
)

STATIC_DIR = Path(__file__).parent / "static"
MAX_RECENT_PROJECTS = 25
PREVIEW_THUMB_LRU_LIMIT = 256
_DEFAULT_EDITS = EditParams()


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
    """Manages cached 1024px linear proxies, live Lightroom state, projects, and full-res exports."""

    def __init__(
        self,
        raw_dir: Path | None = None,
        *,
        export_dir: Path = Path("out/ui"),
        cache_dir: Path = Path(".cache/ui"),
    ) -> None:
        self.cache_root = cache_dir.expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.cache_root
        self._legacy_sample_dir = (Path.cwd() / "sample-raws").resolve()
        self.projects_file = self.cache_root / "projects.json"

        self.raw_dir: Path | None = None
        self.export_dir = export_dir.expanduser().resolve()

        self._decode_sem = threading.Semaphore(2)
        self._photo_locks: dict[str, threading.RLock] = {}
        self._photo_locks_guard = threading.Lock()
        self._projects_lock = threading.Lock()
        self._proxy_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._oidn_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._preview_thumb_lru: OrderedDict[str, bytes] = OrderedDict()
        self._lru_lock = threading.Lock()

        self._seed_projects_if_needed()
        if raw_dir is not None:
            self.switch_folder(raw_dir)

    def _has_legacy_sample_cache(self) -> bool:
        for child in self.cache_root.iterdir():
            if not child.is_dir() or child.name == "_folders":
                continue
            if (child / "state.json").exists() or (child / ".cache_v3_dht").exists():
                return True
        return False

    def _project_cache_dir(self, resolved_dir: Path) -> Path:
        key = hashlib.sha1(str(resolved_dir).encode("utf-8")).hexdigest()[:12]
        hashed = self.cache_root / "_folders" / f"{resolved_dir.name}_{key}"
        if not hashed.exists() and resolved_dir == self._legacy_sample_dir and self._has_legacy_sample_cache():
            return self.cache_root
        return hashed

    def _load_projects_locked(self) -> list[dict]:
        if not self.projects_file.exists():
            return []
        try:
            raw = json.loads(self.projects_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict) and isinstance(x.get("path"), str)]
        except Exception:
            pass
        return []

    def _write_projects_locked(self, items: list[dict]) -> None:
        tmp = self.projects_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(items[:MAX_RECENT_PROJECTS], indent=2), encoding="utf-8")
        tmp.replace(self.projects_file)

    def _seed_projects_if_needed(self) -> None:
        with self._projects_lock:
            if self.projects_file.exists():
                return
            initial: list[dict] = []
            if self._legacy_sample_dir.is_dir() and list_supported_images(self._legacy_sample_dir):
                initial.append(
                    {
                        "path": str(self._legacy_sample_dir),
                        "name": self._legacy_sample_dir.name,
                        "last_opened": time.time(),
                    }
                )
            self._write_projects_locked(initial)

    def _record_project(self, resolved_dir: Path) -> None:
        with self._projects_lock:
            items = self._load_projects_locked()
            target = str(resolved_dir)
            filtered = [x for x in items if str(Path(x["path"]).expanduser().resolve()) != target]
            filtered.insert(
                0,
                {
                    "path": target,
                    "name": resolved_dir.name or target,
                    "last_opened": time.time(),
                },
            )
            self._write_projects_locked(filtered)

    def remove_project(self, folder_path: str) -> None:
        raw_str = str(folder_path).strip()
        try:
            resolved_str = str(Path(raw_str).expanduser().resolve())
        except Exception:
            resolved_str = raw_str
        with self._projects_lock:
            items = self._load_projects_locked()
            kept = [
                x
                for x in items
                if x.get("path") != raw_str and str(Path(x["path"]).expanduser()) != resolved_str
            ]
            self._write_projects_locked(kept)

    def _read_custom_edit_stock(self, state_path: Path) -> tuple[bool, str, bool, float]:
        """Return (has_custom_edit, stock_id, modern_film, mtime) for an existing state.json."""
        if not state_path.exists():
            return False, "neutral", False, 0.0
        try:
            obj = json.loads(state_path.read_text(encoding="utf-8"))
            edits = obj.get("edits") if isinstance(obj, dict) else None
            exported = obj.get("exported_file") if isinstance(obj, dict) else None
            if not isinstance(edits, dict):
                return False, "neutral", False, 0.0
            parsed = EditParams.sanitize(edits)
            stock_id = parsed.stock_id
            changed = bool(exported) or parsed != _DEFAULT_EDITS
            return changed, stock_id, bool(parsed.modern_film), state_path.stat().st_mtime
        except Exception:
            pass
        return False, "neutral", False, 0.0

    def _inspect_folder_summary(self, target_dir: Path) -> dict:
        expanded = target_dir.expanduser()
        exists = expanded.exists() and expanded.is_dir()
        if not exists:
            return {
                "path": str(expanded),
                "name": expanded.name or str(expanded),
                "exists": False,
                "active": False,
                "total_count": 0,
                "raw_count": 0,
                "other_count": 0,
                "edited_count": 0,
                "last_stock_name": None,
                "files": [],
                "cache_dir": None,
                "photo_meta": {},
            }

        resolved = expanded.resolve()
        files = list_supported_images(resolved)
        raw_count = sum(1 for f in files if f.suffix.lower() in RAW_EXTENSIONS)
        pcache = self._project_cache_dir(resolved)
        edited_count = 0
        latest_stock: tuple[float, str | None] = (0.0, None)
        photo_meta: dict[str, dict] = {}

        if pcache.exists():
            for f in files:
                has_edit, stock_id, modern_film, mtime = self._read_custom_edit_stock(pcache / f.stem / "state.json")
                photo_meta[f.stem] = {
                    "has_edit": has_edit,
                    "stock_id": stock_id,
                    "modern_film": modern_film,
                }
                if has_edit:
                    edited_count += 1
                    if mtime >= latest_stock[0] and stock_id in STOCK_SPECS:
                        latest_stock = (mtime, get_stock_spec(stock_id).display_name)

        return {
            "path": str(resolved),
            "name": resolved.name or str(resolved),
            "exists": True,
            "active": self.raw_dir is not None and resolved == self.raw_dir,
            "total_count": len(files),
            "raw_count": raw_count,
            "other_count": len(files) - raw_count,
            "edited_count": edited_count,
            "last_stock_name": latest_stock[1],
            "files": files,
            "cache_dir": pcache,
            "photo_meta": photo_meta,
        }

    def list_projects(self) -> list[dict]:
        with self._projects_lock:
            entries = self._load_projects_locked()
        out: list[dict] = []
        for entry in entries:
            info = self._inspect_folder_summary(Path(entry["path"]))
            out.append(
                {
                    "path": info["path"],
                    "name": info["name"] or entry.get("name") or info["path"],
                    "last_opened": entry.get("last_opened", 0),
                    "exists": info["exists"],
                    "active": info["active"],
                    "total_count": info["total_count"],
                    "raw_count": info["raw_count"],
                    "other_count": info["other_count"],
                    "edited_count": info["edited_count"],
                    "last_stock_name": info["last_stock_name"],
                }
            )
        return out

    def preview_project(self, folder_path: Path, limit: int = 12) -> dict:
        info = self._inspect_folder_summary(folder_path)
        files: list[Path] = info["files"]
        photo_meta: dict[str, dict] = info.get("photo_meta", {})
        shown = files[:limit]
        items = []
        for f in shown:
            meta = photo_meta.get(f.stem, {})
            spec = get_stock_spec(meta.get("stock_id", "neutral"))
            items.append(
                {
                    "name": f.name,
                    "stem": f.stem,
                    "is_raw": f.suffix.lower() in RAW_EXTENSIONS,
                    "has_edit": bool(meta.get("has_edit", False)),
                    "stock_id": spec.stock_id,
                    "stock_name": spec.display_name,
                    "stock_color": spec.swatches[0],
                    "modern_film": bool(meta.get("modern_film", False)),
                }
            )
        return {
            "path": info["path"],
            "name": info["name"],
            "exists": info["exists"],
            "active": info["active"],
            "total_count": info["total_count"],
            "raw_count": info["raw_count"],
            "other_count": info["other_count"],
            "edited_count": info["edited_count"],
            "last_stock_name": info["last_stock_name"],
            "remaining_count": max(0, len(files) - len(shown)),
            "items": items,
        }

    def get_project_thumb_bytes(self, folder_path: Path, name: str) -> bytes:
        resolved_dir = folder_path.expanduser().resolve()
        if not resolved_dir.exists() or not resolved_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project folder not found: {folder_path}")

        target = (resolved_dir / name).resolve()
        if (
            target.parent != resolved_dir
            or not target.is_file()
            or target.name.startswith(".")
            or target.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
        ):
            raise HTTPException(status_code=404, detail=f"Photo not found: {name}")

        cdir = self._project_cache_dir(resolved_dir) / target.stem
        ed_thumb = cdir / "thumb_edited.jpg"
        if ed_thumb.exists():
            return ed_thumb.read_bytes()
        orig_thumb = cdir / "thumb.jpg"
        if orig_thumb.exists():
            return orig_thumb.read_bytes()

        stat = target.stat()
        lru_key = f"{target}::{stat.st_mtime_ns}::{stat.st_size}"
        with self._lru_lock:
            if lru_key in self._preview_thumb_lru:
                self._preview_thumb_lru.move_to_end(lru_key)
                return self._preview_thumb_lru[lru_key]

        data = extract_fast_thumbnail(target, max_edge=280)
        with self._lru_lock:
            self._preview_thumb_lru[lru_key] = data
            self._preview_thumb_lru.move_to_end(lru_key)
            if len(self._preview_thumb_lru) > PREVIEW_THUMB_LRU_LIMIT:
                self._preview_thumb_lru.popitem(last=False)
        return data

    def switch_folder(self, new_dir: Path) -> None:
        """Switch active RAW/image folder cleanly with isolated proxy cache."""
        resolved = new_dir.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a valid folder: {new_dir}")
        self.raw_dir = resolved
        self.cache_dir = self._project_cache_dir(resolved)
        self._record_project(resolved)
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
        if self.raw_dir is None:
            return []
        return list_supported_images(self.raw_dir)

    def resolve_photo(self, name: str) -> Path:
        for p in self.list_raw_files():
            if p.name == name:
                return p
        raise HTTPException(status_code=404, detail=f"Photo not found: {name}")

    def _photo_cache_dir(self, path: Path) -> Path:
        d = self.cache_dir / path.stem
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_photo_payload(self, path: Path, *, ensure_decoded: bool = False) -> dict:
        """Return photo telemetry & state; avoid heavy RAW decoding on list unless cached."""
        cdir = self.cache_dir / path.stem
        is_cached = all(
            (cdir / fname).exists()
            for fname in (".cache_v3_dht", "proxy.npy", "telemetry.json", "original.jpg", "thumb.jpg")
        )
        if ensure_decoded or is_cached:
            _, tel = self._ensure_cached(path)
            state = self.load_state(path)
            acc_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=False)
            mod_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=True)
            return {
                "name": path.name,
                "stem": path.stem,
                "cached": True,
                "telemetry": tel.model_dump(),
                "recommended_nr": {
                    "accurate": {"chroma_nr": acc_nr[0], "luma_nr": acc_nr[1]},
                    "modern": {"chroma_nr": mod_nr[0], "luma_nr": mod_nr[1]},
                },
                "state": state.model_dump(),
            }

        state_path = cdir / "state.json"
        if state_path.exists():
            state = self.load_state(path)
        else:
            state = PhotoState()
        return {
            "name": path.name,
            "stem": path.stem,
            "cached": False,
            "telemetry": None,
            "recommended_nr": None,
            "state": state.model_dump(),
        }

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
    raw_dir: Path | None = None,
    export_dir: Path = Path("out/ui"),
    cache_dir: Path = Path(".cache/ui"),
) -> FastAPI:
    """Create the BromideLab RAW + Film Simulation Darkroom app."""
    svc = WorkbenchService(
        raw_dir=raw_dir,
        export_dir=export_dir,
        cache_dir=cache_dir,
    )
    app = FastAPI(title="BromideLab · Film Simulation Darkroom")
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
            "raw_dir": str(svc.raw_dir) if svc.raw_dir else None,
            "project_name": (svc.raw_dir.name or str(svc.raw_dir)) if svc.raw_dir else None,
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

    @app.get("/api/projects")
    def list_projects() -> Response:
        payload = {
            "active_path": str(svc.raw_dir) if svc.raw_dir else None,
            "projects": svc.list_projects(),
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/projects/preview")
    def preview_project(
        path: str = Query(...),
        limit: int = Query(default=12, ge=1, le=24),
    ) -> Response:
        payload = svc.preview_project(Path(path), limit=limit)
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/projects/thumb")
    def get_project_thumb(path: str = Query(...), name: str = Query(...)) -> Response:
        data = svc.get_project_thumb_bytes(Path(path), name)
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/projects/open")
    def open_project(req: OpenFolderRequest) -> dict:
        svc.switch_folder(Path(req.folder_path))
        return {
            "raw_dir": str(svc.raw_dir),
            "project_name": (svc.raw_dir.name or str(svc.raw_dir)) if svc.raw_dir else None,
            "count": len(svc.list_raw_files()),
        }

    @app.post("/api/projects/remove")
    def remove_recent_project(req: OpenFolderRequest) -> dict:
        svc.remove_project(req.folder_path)
        return {"removed": True, "projects": svc.list_projects()}

    @app.get("/api/photos")
    def list_photos() -> list[dict]:
        return [svc.get_photo_payload(p, ensure_decoded=False) for p in svc.list_raw_files()]

    @app.get("/api/photos/{name}/info")
    def get_photo_info(name: str) -> dict:
        p = svc.resolve_photo(name)
        return svc.get_photo_payload(p, ensure_decoded=True)

    @app.post("/api/folder/pick")
    def pick_folder_macos(open_now: bool = Query(default=True)) -> dict:
        try:
            chosen = subprocess.check_output(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose folder with prompt "Select Project Folder (Folder of Images)")',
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
        resolved = str(Path(chosen).expanduser().resolve())
        if open_now:
            svc.switch_folder(Path(resolved))
            return {
                "cancelled": False,
                "folder_path": resolved,
                "raw_dir": str(svc.raw_dir),
                "count": len(svc.list_raw_files()),
            }
        return {"cancelled": False, "folder_path": resolved}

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
        assert svc.raw_dir is not None
        return Response(
            content=svc.get_project_thumb_bytes(svc.raw_dir, p.name),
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
