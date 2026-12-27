"""Pixel-blind FastAPI application for BromideLab v5 Orchestrator."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
import json
import os
from pathlib import Path
import subprocess
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from bromidelab.contracts import (
    ComputeDeviceMode,
    EditMutation,
    EditParams,
    ExportStartRequest,
)
from bromidelab.hardware import get_hardware_profile
from bromidelab.orchestrator.service import (
    EditFenceTimeoutError,
    NotFoundError,
    OrchestratorService,
    SessionConflictError,
)

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

STATIC_ALLOWLIST: dict[str, str] = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "api.js": "application/javascript; charset=utf-8",
    "events.js": "application/javascript; charset=utf-8",
    "cache.js": "application/javascript; charset=utf-8",
    "state.js": "application/javascript; charset=utf-8",
}

_IMMUTABLE_HEADERS = {"Cache-Control": "public, max-age=31536000, immutable"}
_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _extract_host_port(raw_host: str) -> tuple[str, int | None]:
    h = raw_host.strip().lower()
    if not h:
        return "", None
    if h.startswith("["):
        end = h.find("]")
        if end < 0:
            return h, None
        host_part = h[1:end]
        rest = h[end + 1 :]
        if rest.startswith(":") and rest[1:].isdigit():
            return host_part, int(rest[1:])
        return host_part, None
    if h.count(":") == 1:
        host_part, port_str = h.rsplit(":", 1)
        if port_str.isdigit():
            return host_part, int(port_str)
    return h, None


async def _await_with_disconnect(request: Request, coro: Any) -> Any:
    """Run coro until completion or client disconnect; cancel cleanly on disconnect."""
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            if await request.is_disconnected():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                return None
            await asyncio.wait({task}, timeout=0.05)
        return await task
    except asyncio.CancelledError:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        raise


class SessionClaimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_token: str = ""
    force: bool = False
    force_takeover: bool = False
    project_id: str | None = None


class OpenProjectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    folder_path: str
    session_token: str = ""


class RemoveProjectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    folder_path: str
    session_token: str = ""


class WarmWindowRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    photo_ids: list[str] = Field(default_factory=list)
    max_jobs: int = Field(default=240, ge=1, le=300)


class SessionSeqRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_token: str = ""
    client_seq: int = 0


class ExportMarkRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    marked_for_export: bool
    session_token: str = ""


class BatchExportMarkRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    marked_for_export: bool
    target_ids: list[str] = Field(default_factory=list)
    target_names: list[str] = Field(default_factory=list)
    session_token: str = ""


class BatchApplyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    edits: EditParams
    target_ids: list[str] = Field(default_factory=list)
    target_names: list[str] = Field(default_factory=list)
    session_token: str = ""
    client_seq: int = 0


def _json_no_store(payload: Any, status_code: int = 200) -> Response:
    return Response(
        content=json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        status_code=status_code,
        media_type="application/json",
        headers=_NO_STORE_HEADERS,
    )


class _PinnedFdStream:
    """Streams a pinned preview-cache fd and guarantees release even if never iterated."""

    def __init__(self, svc: OrchestratorService, cache_key: str, fd: int) -> None:
        self._svc = svc
        self._cache_key = cache_key
        self._fd = fd
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            try:
                self._svc.preview_cache.release(self._cache_key, self._fd)
            except Exception:
                pass

    def __iter__(self) -> Iterator[bytes]:
        try:
            while True:
                chunk = os.read(self._fd, 65536)
                if not chunk:
                    break
                yield chunk
        finally:
            self.release()

    def __del__(self) -> None:
        self.release()


def _pinned_streaming_response(
    svc: OrchestratorService,
    cache_key: str,
    fd: int,
    size: int,
    mime: str,
    headers: dict[str, str],
) -> StreamingResponse:
    stream = _PinnedFdStream(svc, cache_key, fd)
    return StreamingResponse(
        stream,
        media_type=mime,
        headers={
            **headers,
            "Content-Length": str(size),
            "X-Cache-Key": cache_key,
        },
        background=BackgroundTask(stream.release),
    )


def create_app(
    raw_dir: Path | None = None,
    *,
    export_dir: Path = Path("out/ui"),
    cache_dir: Path | None = Path(".cache/ui"),
    device: ComputeDeviceMode = "auto",
    render_backend: str = "auto",
    max_threads: int = 0,
) -> FastAPI:
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(".cache/ui")
    svc = OrchestratorService(
        raw_dir=raw_dir,
        export_dir=export_dir,
        cache_dir=resolved_cache_dir,
        device=device,
        render_backend=render_backend,
        max_threads=max_threads,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await svc.start()
        try:
            yield
        finally:
            await svc.shutdown()

    app = FastAPI(title="BromideLab Orchestrator", lifespan=_lifespan)
    app.state.svc = svc

    @app.middleware("http")
    async def _loopback_guard(request: Request, call_next: Any) -> Response:
        req_host, req_port = _extract_host_port(request.headers.get("host", ""))
        if req_host not in _LOOPBACK_HOSTS:
            return _json_no_store({"detail": "Forbidden host"}, status_code=403)
        if request.method in _MUTATING_METHODS:
            origin = request.headers.get("origin", "").strip()
            if origin:
                parsed = urlsplit(origin)
                orig_host = (parsed.hostname or "").lower()
                if parsed.scheme not in ("http", "https") or orig_host not in _LOOPBACK_HOSTS or orig_host != req_host:
                    return _json_no_store({"detail": "Cross-origin request rejected"}, status_code=403)
                if req_port is not None:
                    orig_port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
                    if orig_port != req_port:
                        return _json_no_store({"detail": "Cross-origin request rejected"}, status_code=403)
        return await call_next(request)

    # --- Static Frontend ---

    @app.get("/")
    def index() -> Response:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            return HTMLResponse("<h1>BromideLab web UI not installed</h1>", status_code=503, headers=_NO_STORE_HEADERS)
        return FileResponse(index_path, media_type="text/html; charset=utf-8", headers=_NO_STORE_HEADERS)

    @app.get("/static/{asset}")
    def static_asset(asset: str) -> Response:
        mime = STATIC_ALLOWLIST.get(asset)
        if mime is None:
            raise HTTPException(status_code=404, detail="Static asset not found")
        target = WEB_DIR / asset
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Static asset missing")
        return FileResponse(target, media_type=mime, headers={"Cache-Control": "no-cache"})

    # --- Health / Config / Session ---

    @app.get("/api/health")
    def health() -> Response:
        return _json_no_store(svc.health_payload())

    @app.get("/api/config")
    def get_config() -> Response:
        return _json_no_store(svc.get_config_payload())

    @app.get("/api/runtime")
    def get_runtime() -> Response:
        return _json_no_store(svc.get_runtime_payload())

    @app.post("/api/session/claim")
    async def claim_session(req: SessionClaimRequest | None = None) -> Response:
        body = req or SessionClaimRequest()
        try:
            data = await svc.claim_session(
                requested_token=body.session_token,
                force=body.force or body.force_takeover,
                project_id=body.project_id,
            )
            return _json_no_store(data)
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)

    # --- Settings & Themes ---

    @app.get("/api/settings")
    def get_settings() -> Response:
        return _json_no_store({"settings": svc.settings.get_settings().model_dump()})

    @app.post("/api/settings")
    def update_settings(patch: dict[str, Any]) -> Response:
        updated = svc.settings.update_settings(patch)
        return _json_no_store({"settings": updated.model_dump()})

    @app.post("/api/settings/reset")
    def reset_settings() -> Response:
        defaults = svc.settings.reset_settings()
        return _json_no_store({"settings": defaults.model_dump()})

    @app.get("/api/themes")
    def list_themes() -> Response:
        return _json_no_store(
            {
                "themes": svc.settings.list_themes(),
                "custom_themes_dir": str(svc.settings.custom_themes_dir),
            }
        )

    @app.post("/api/themes/reload")
    def reload_themes() -> Response:
        return _json_no_store(
            {
                "themes": svc.settings.reload_themes(),
                "custom_themes_dir": str(svc.settings.custom_themes_dir),
            }
        )

    # --- Projects & Folder Picker ---

    @app.get("/api/projects")
    def list_projects() -> Response:
        proj = svc.active_project()
        return _json_no_store(
            {
                "active_path": proj.folder_path if proj else None,
                "active_project_id": proj.project_id if proj else None,
                "projects": svc.projects.list_projects(active_project_id=proj.project_id if proj else None),
            }
        )

    @app.get("/api/projects/preview")
    def preview_project(
        path: str = Query(...),
        limit: int = Query(default=12, ge=1, le=24),
    ) -> Response:
        proj = svc.active_project()
        try:
            return _json_no_store(
                svc.projects.preview_project(
                    path,
                    limit=limit,
                    active_project_id=proj.project_id if proj else None,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/thumb")
    def get_project_thumb(path: str = Query(...), name: str = Query(...)) -> Response:
        result = svc.projects.get_project_thumb_bytes(path, name)
        if result is None:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        data, mime = result
        return Response(content=data, media_type=mime, headers=_NO_STORE_HEADERS)

    @app.post("/api/projects/open")
    async def open_project(req: OpenProjectRequest) -> Response:
        try:
            payload = await svc.open_project(req.folder_path, session_token=req.session_token)
            return _json_no_store(payload)
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/remove")
    async def remove_project(req: RemoveProjectRequest) -> Response:
        try:
            return _json_no_store(await svc.remove_project(req.folder_path, session_token=req.session_token))
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)

    @app.post("/api/folder/pick")
    async def pick_folder(
        request: Request,
        open_now: int = Query(default=1),
        session_token: str = Query(default=""),
    ) -> Response:
        ct = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct and ct != "application/json":
            raise HTTPException(status_code=415, detail="Content-Type must be application/json")
        tok = session_token.strip()
        raw_body = await request.body()
        if raw_body:
            if ct != "application/json":
                raise HTTPException(status_code=415, detail="Content-Type must be application/json")
            try:
                parsed = json.loads(raw_body)
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
            if isinstance(parsed, dict) and not tok:
                val = parsed.get("session_token")
                if isinstance(val, str):
                    tok = val.strip()

        try:
            if get_hardware_profile().os_name == "windows":
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    "$f.Description = 'Select Project Folder (Folder of Images)'; "
                    "$f.ShowNewFolderButton = $false; "
                    "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }"
                )
                chosen = await asyncio.to_thread(
                    lambda: subprocess.check_output(
                        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                        text=True,
                        stderr=subprocess.PIPE,
                        timeout=120.0,
                    ).strip()
                )
            else:
                chosen = await asyncio.to_thread(
                    lambda: subprocess.check_output(
                        [
                            "osascript",
                            "-e",
                            'POSIX path of (choose folder with prompt "Select Project Folder (Folder of Images)")',
                        ],
                        text=True,
                        stderr=subprocess.PIPE,
                        timeout=120.0,
                    ).strip()
                )
        except subprocess.CalledProcessError:
            return _json_no_store({"cancelled": True})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Folder picker failed: {type(exc).__name__}") from exc

        if not chosen:
            return _json_no_store({"cancelled": True})
        resolved = str(Path(chosen).expanduser().resolve())
        if open_now:
            try:
                payload = await svc.open_project(resolved, session_token=tok)
            except SessionConflictError as exc:
                return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return _json_no_store({"cancelled": False, "folder_path": resolved, **payload})
        return _json_no_store({"cancelled": False, "folder_path": resolved})

    @app.post("/api/projects/warm")
    async def warm_project() -> Response:
        try:
            return _json_no_store(await svc.warm_project())
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/warm-window")
    async def warm_window(req: WarmWindowRequest) -> Response:
        try:
            return _json_no_store(await svc.warm_thumb_window(req.photo_ids, max_jobs=req.max_jobs))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Photos & Edits ---

    @app.get("/api/photos")
    async def list_photos() -> Response:
        return _json_no_store(await asyncio.to_thread(svc.list_photos_payload))

    @app.get("/api/photos/{photo_id}/info")
    async def get_photo_info_get(photo_id: str) -> Response:
        try:
            return _json_no_store(await svc.get_photo_info(photo_id, dispatch_jobs=False))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/info")
    async def get_photo_info_post(photo_id: str) -> Response:
        try:
            return _json_no_store(await svc.get_photo_info(photo_id, dispatch_jobs=True))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/warm")
    async def warm_photo_base(photo_id: str) -> Response:
        try:
            return _json_no_store(await svc.warm_photo_base(photo_id), status_code=202)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/state")
    async def update_photo_state(photo_id: str, mutation: EditMutation) -> Response:
        try:
            return _json_no_store(await svc.apply_edit(photo_id, mutation))
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/undo")
    async def undo_photo(photo_id: str, req: SessionSeqRequest | None = None) -> Response:
        body = req or SessionSeqRequest()
        try:
            return _json_no_store(
                await svc.undo_photo(photo_id, session_token=body.session_token, client_seq=body.client_seq)
            )
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/redo")
    async def redo_photo(photo_id: str, req: SessionSeqRequest | None = None) -> Response:
        body = req or SessionSeqRequest()
        try:
            return _json_no_store(
                await svc.redo_photo(photo_id, session_token=body.session_token, client_seq=body.client_seq)
            )
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/reanalyze")
    async def reanalyze_photo(photo_id: str, req: SessionSeqRequest | None = None) -> Response:
        body = req or SessionSeqRequest()
        try:
            return _json_no_store(await svc.reanalyze_photo(photo_id, session_token=body.session_token))
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/reset")
    async def reset_photo(photo_id: str, req: SessionSeqRequest | None = None) -> Response:
        body = req or SessionSeqRequest()
        try:
            return _json_no_store(await svc.reset_photo(photo_id, session_token=body.session_token))
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/photos/{photo_id}/export-mark")
    def set_export_mark(photo_id: str, req: ExportMarkRequest) -> Response:
        try:
            return _json_no_store(
                svc.set_export_mark(photo_id, req.marked_for_export, session_token=req.session_token)
            )
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/batch/export-mark")
    def batch_export_mark(req: BatchExportMarkRequest) -> Response:
        try:
            ids = list(req.target_ids)
            if not ids and req.target_names:
                proj = svc.active_project()
                if proj is not None:
                    name_map = {e.rel_name: e.photo_id for e in proj.photos}
                    ids = [name_map[n] for n in req.target_names if n in name_map]
            return _json_no_store(
                svc.batch_export_mark(req.marked_for_export, ids, session_token=req.session_token)
            )
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/batch/apply")
    async def batch_apply(req: BatchApplyRequest) -> Response:
        try:
            ids = list(req.target_ids)
            if not ids and req.target_names:
                proj = svc.active_project()
                if proj is not None:
                    name_map = {e.rel_name: e.photo_id for e in proj.photos}
                    ids = [name_map[n] for n in req.target_names if n in name_map]
            return _json_no_store(
                await svc.batch_apply(
                    req.edits,
                    ids,
                    session_token=req.session_token,
                    client_seq=req.client_seq,
                )
            )
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/reset-all")
    async def reset_all(req: SessionSeqRequest | None = None) -> Response:
        body = req or SessionSeqRequest()
        try:
            return _json_no_store(await svc.reset_all(session_token=body.session_token))
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Jobs & Exports ---

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> Response:
        return _json_no_store(await svc.cancel_job(job_id))

    @app.post("/api/exports")
    async def start_export(req: ExportStartRequest) -> Response:
        try:
            return _json_no_store(await svc.start_export(req), status_code=202)
        except EditFenceTimeoutError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except SessionConflictError as exc:
            return _json_no_store({"detail": str(exc), "code": exc.code}, status_code=409)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/exports/{export_id}")
    async def get_export(export_id: str) -> Response:
        try:
            return _json_no_store(svc.get_export_status(export_id))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/exports/{export_id}/cancel")
    async def cancel_export(export_id: str) -> Response:
        try:
            return _json_no_store(await svc.cancel_export(export_id))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- SSE Control Stream ---

    @app.get("/api/events")
    async def sse_events(
        request: Request,
        session_token: str = Query(default=""),
        boot_id: str = Query(default=""),
    ) -> Response:
        if svc.is_stream_revoked(session_token):
            return Response(status_code=204, headers=_NO_STORE_HEADERS)

        last_raw = request.headers.get("last-event-id")
        last_event_id: int | None = None
        if last_raw is not None:
            try:
                last_event_id = int(last_raw.strip())
            except ValueError:
                last_event_id = None

        q, initial, channel = svc.open_sse_subscription(
            session_token,
            last_event_id=last_event_id,
            client_boot_id=boot_id or request.headers.get("x-boot-id"),
        )

        async def _gen() -> AsyncIterator[str]:
            try:
                for ev in initial:
                    yield ev.format_sse()
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    yield item.format_sse()
            finally:
                svc.close_sse_subscription(channel, q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Immutable Media & ROI ---

    @app.get("/api/media/{cache_key}")
    def get_media(cache_key: str) -> Response:
        try:
            opened = svc.open_media_pinned(cache_key)
        except ValueError:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        if opened is None:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        fd, size, mime = opened
        return _pinned_streaming_response(svc, cache_key, fd, size, mime, _IMMUTABLE_HEADERS)

    @app.get("/api/photos/{photo_id}/fast-preview")
    async def get_photo_fast_preview(photo_id: str) -> Response:
        try:
            res = await asyncio.to_thread(svc.get_fast_embedded_thumb, photo_id)
        except NotFoundError:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        if res is None:
            return Response(status_code=204, headers=_NO_STORE_HEADERS)
        blob, mime = res
        return Response(
            content=blob,
            media_type=mime,
            headers={"Cache-Control": "private, max-age=60"},
        )

    @app.get("/api/photos/{photo_id}/media/{kind}")
    async def get_photo_media(
        photo_id: str,
        kind: str,
        uncropped: int = Query(default=0),
        match: int = Query(default=1),
        prefetch: int = Query(default=0),
    ) -> Response:
        if kind not in ("thumb", "switching", "edited", "edited_uncropped", "preview_uncropped", "original", "original_uncropped"):
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        is_uncropped = bool(uncropped) or kind in ("edited_uncropped", "preview_uncropped", "original_uncropped")
        is_match = bool(match) and not is_uncropped
        try:
            hit = svc.resolve_and_open_photo_media(photo_id, kind, uncropped=is_uncropped, match=is_match)
        except NotFoundError:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        if hit is not None:
            cache_key, fd, size, mime = hit
            return _pinned_streaming_response(svc, cache_key, fd, size, mime, _NO_STORE_HEADERS)
        try:
            job_id = await svc.dispatch_media_job(
                photo_id,
                kind,
                uncropped=is_uncropped,
                match=is_match,
                prefetch=bool(prefetch),
            )
        except NotFoundError:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        # Instant upright small embedded JPEG fallback on thumb misses (zero blank cards, avoids huge full-res JPEGs)
        if kind == "thumb":
            try:
                fast = await asyncio.to_thread(svc.get_fast_filmstrip_thumb, photo_id)
                if fast is not None:
                    blob, mime = fast
                    return Response(content=blob, media_type=mime, headers=_NO_STORE_HEADERS)
            except NotFoundError:
                pass
        if job_id is None:
            if svc.is_photo_quarantined(photo_id):
                return _json_no_store({"status": "quarantined", "job_id": None}, status_code=409)
            return _json_no_store({"status": "backpressured", "job_id": None}, status_code=503)
        return _json_no_store({"status": "pending", "job_id": job_id}, status_code=202)

    @app.get("/api/photos/{photo_id}/roi")
    async def get_photo_roi(
        request: Request,
        photo_id: str,
        x0: float = Query(..., ge=0.0, le=1.0),
        y0: float = Query(..., ge=0.0, le=1.0),
        x1: float = Query(..., ge=0.0, le=1.0),
        y1: float = Query(..., ge=0.0, le=1.0),
        max_edge: int = Query(default=1280, ge=128, le=4096),
        apply_crop: int = Query(default=1),
    ) -> Response:
        try:
            roi_data = await _await_with_disconnect(
                request,
                svc.render_roi(
                    photo_id,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    max_edge=max_edge,
                    apply_crop=bool(apply_crop),
                ),
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if roi_data is None:
            return Response(status_code=204, headers=_NO_STORE_HEADERS)

        ax0, ay0, ax1, ay1 = roi_data["roi_box"]
        cw, ch = roi_data["crop_dims"]
        nw, nh = roi_data["native_dims"]
        return Response(
            content=roi_data["bytes"],
            media_type="image/jpeg",
            headers={
                **_NO_STORE_HEADERS,
                "X-ROI-Box": f"{ax0:.6f},{ay0:.6f},{ax1:.6f},{ay1:.6f}",
                "X-ROI-Crop-Dims": f"{cw}x{ch}",
                "X-ROI-Native-Dims": f"{nw}x{nh}",
                "X-ROI-Render-Ms": f"{roi_data['render_ms']:.1f}",
                "X-Photo-Rev": str(roi_data["photo_rev"]),
                "X-Cache-Key": str(roi_data["cache_key"]),
            },
        )

    @app.get("/api/photos/{photo_id}/tile")
    async def get_photo_tile(
        request: Request,
        photo_id: str,
        level: int = Query(default=0, ge=0, le=3),
        tx: int = Query(..., ge=0),
        ty: int = Query(..., ge=0),
        tile_size: int = Query(default=512, ge=128, le=1024),
        prefetch: int = Query(default=0),
    ) -> Response:
        try:
            tile_data = await _await_with_disconnect(
                request,
                svc.render_tile(
                    photo_id,
                    level=level,
                    tx=tx,
                    ty=ty,
                    tile_size=tile_size,
                    prefetch=bool(prefetch),
                ),
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if tile_data is None:
            return Response(status_code=204, headers=_NO_STORE_HEADERS)

        headers: dict[str, str] = {
            **_NO_STORE_HEADERS,
            "X-Tile-Level": str(tile_data["level"]),
            "X-Tile-Coords": f"{tile_data['tx']},{tile_data['ty']}",
            "X-Tile-Size": str(tile_data["tile_size"]),
            "X-Tile-Render-Ms": f"{tile_data['render_ms']:.1f}",
            "X-Tile-Cache-Hit": "1" if tile_data["cache_hit"] else "0",
            "X-Photo-Rev": str(tile_data["photo_rev"]),
            "X-Cache-Key": str(tile_data["cache_key"]),
        }
        tile_box = tile_data.get("tile_box")
        if tile_box is not None:
            ax0, ay0, ax1, ay1 = tile_box
            headers["X-Tile-Box"] = f"{ax0:.6f},{ay0:.6f},{ax1:.6f},{ay1:.6f}"
        return Response(
            content=tile_data["bytes"],
            media_type="image/jpeg",
            headers=headers,
        )

    return app
