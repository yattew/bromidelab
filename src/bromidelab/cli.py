"""Typer CLI entrypoint for BromideLab v5 darkroom desktop app, orchestrator UI, and batch render."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import time
from typing import Literal

import typer
import uvicorn

from bromidelab import models
from bromidelab.models import get_stocks_content_hash, reload_stock_specs
from bromidelab.contracts import (
    ComputeDeviceMode,
    ComputeProfile,
    EditParams,
    JobSpec,
    build_cache_key,
    make_photo_id,
    make_project_id,
    make_source_fp,
    normalize_rel_path,
    recommend_nr_for_sigma,
)
from bromidelab.orchestrator.app import create_app
from bromidelab.orchestrator.projects import list_supported_images
from bromidelab.version import APP_VERSION

app = typer.Typer(
    name="bromidelab",
    help=f"BromideLab {APP_VERSION} · Photochemical darkroom RAW editor.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"BromideLab {APP_VERSION}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show BromideLab version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """BromideLab · Photochemical darkroom RAW photo editor with Film Emulsion Core."""


@app.command()
def stocks(
    stocks_dir: Path | None = typer.Option(
        None,
        "--stocks-dir",
        help="Optional directory of JSON film stock presets to load.",
    ),
) -> None:
    """List available grain-free film emulsions."""
    if stocks_dir is not None:
        reload_stock_specs(stocks_dir)
    for sid in models.STOCK_ORDER:
        s = models.STOCK_SPECS[sid]
        typer.echo(f"{s.stock_id:22s} | {s.category:13s} | {s.display_name} — {s.tagline}")


def _resolve_render_backend(gpu: bool, cpu: bool) -> Literal["auto", "cpu", "wgpu"]:
    if gpu and cpu:
        raise typer.BadParameter("Cannot specify both --gpu and --cpu.")
    if gpu:
        return "wgpu"
    if cpu:
        return "cpu"
    env_val = os.environ.get("BROMIDELAB_RENDER_BACKEND", "").strip().lower()
    if env_val in ("cpu", "wgpu", "auto"):
        return env_val  # type: ignore[return-value]
    return "auto"


@app.command()
def render(
    source: Path = typer.Argument(..., help="Input RAW or image file, or folder of images."),
    stock: str = typer.Option("gold_negative", "--stock", "-s", help="Emulsion ID."),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output directory."),
    fmt: Literal["jpeg", "png", "tiff", "webp"] = typer.Option("jpeg", "--format", "-f", help="Export format."),
    quality: int = typer.Option(96, "--quality", "-q", min=1, max=100, help="JPEG/WebP quality (1-100)."),
    max_edge: int | None = typer.Option(None, "--max-edge", min=64, max=16384, help="Optional maximum output edge in pixels."),
    ev: float = typer.Option(0.0, "--ev", help="Exposure shift (-3.0..+3.0 EV)."),
    film_base: bool = typer.Option(False, "--film-base/--film-sim", help="Legacy wide-DR base flag (prefer --scanner flat)."),
    chroma_nr: float | None = typer.Option(None, "--chroma-nr", help="Chroma noise reduction (0-100)."),
    luma_nr: float | None = typer.Option(None, "--luma-nr", help="Luminance noise reduction (0-100)."),
    auto_nr: bool | None = typer.Option(None, "--auto-nr/--no-auto-nr", help="Auto-enable noise-calibrated OIDN + wavelet NR."),
    device: ComputeDeviceMode = typer.Option("auto", "--device", help="Compute device mode: auto, metal, cpu."),
    gpu: bool = typer.Option(False, "--gpu", help="Force WebGPU (wgpu) render backend when supported."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU render backend."),
    max_threads: int = typer.Option(0, "--max-threads", min=0, max=64, help="Thread cap (0 = default)."),
    stocks_dir: Path | None = typer.Option(None, "--stocks-dir", help="Optional directory of JSON film stock presets to load."),
    scanner: str | None = typer.Option(None, "--scanner", help="Optional finish ID (neutral, flat, matte, gloss, lustre, warm_matte, cinema)."),
) -> None:
    """Render a file or folder through the BromideLab aligned 9-stage pipeline."""
    if stocks_dir is not None:
        reload_stock_specs(stocks_dir)
    if not source.exists():
        typer.echo(f"Error: {source} not found.", err=True)
        raise typer.Exit(code=1)
    if stock not in models.STOCK_SPECS:
        typer.echo(f"Unknown stock '{stock}'. Run `bromidelab stocks` to see options.", err=True)
        raise typer.Exit(code=1)

    files = [source] if source.is_file() else list_supported_images(source)
    if not files:
        typer.echo(f"No supported images in {source}.", err=True)
        raise typer.Exit(code=1)

    # Lazy import so orchestrator/UI startup stays completely pixel-blind.
    from bromidelab.caches.export_store import ExportOutputStore
    from bromidelab.pipeline.runner import analyze_full_frame, decode_source, render_job

    render_backend = _resolve_render_backend(gpu, cpu)
    export_store = ExportOutputStore(out)
    compute = ComputeProfile(
        device="cpu" if cpu else device,
        max_threads=max(0, int(max_threads)),
        render_backend=render_backend,
    )
    film_mode = "film_base" if film_base else "film_sim"
    use_auto_nr = auto_nr if auto_nr is not None else (film_base and chroma_nr is None and luma_nr is None)
    base_dir = source.parent if source.is_file() else source
    project_id = make_project_id(base_dir)

    for path in files:
        t0 = time.perf_counter()
        decoded = decode_source(path, compute=compute)
        analysis = analyze_full_frame(
            decoded.linear_rec2020,
            exif_summary=decoded.exif_summary,
            orig_w=decoded.width,
            orig_h=decoded.height,
        )
        c_nr = float(chroma_nr or 0.0)
        l_nr = float(luma_nr or 0.0)
        if use_auto_nr and chroma_nr is None and luma_nr is None:
            c_nr, l_nr = recommend_nr_for_sigma(analysis.noise_sigma, film_mode=film_mode)

        edits = EditParams.sanitize(
            {
                "stock_id": stock,
                "scanner_id": scanner,
                "exposure_ev": ev,
                "film_mode": film_mode,
                "chroma_nr": c_nr,
                "luma_nr": l_nr,
            }
        )
        rel_name = normalize_rel_path(path.name)
        photo_id = make_photo_id(project_id, rel_name)
        source_fp = make_source_fp(path)
        dest = export_store.resolve_destination(path.stem, stock, fmt, out_dir=str(out))
        cache_key = build_cache_key(
            kind="export",
            photo_id=photo_id,
            source_fp=source_fp,
            edits=edits,
            quality_edge=max_edge or 0,
            plugin_ver=f"stocks-{get_stocks_content_hash()}",
            fmt=fmt,
            fmt_quality=quality,
        )
        job = JobSpec(
            job_id=f"cli_{photo_id}",
            kind="export",
            lane="export",
            project_id=project_id,
            photo_id=photo_id,
            photo_name=rel_name,
            source_path=str(path.resolve()),
            source_fp=source_fp,
            cache_key=cache_key,
            artifact_path=str(dest),
            worker_epoch=1,
            session_epoch=1,
            photo_rev=0,
            edits=edits,
            quality_edge=max_edge or 0,
            plugin_ver=f"stocks-{get_stocks_content_hash()}",
            fmt=fmt,
            fmt_quality=quality,
            max_edge=max_edge,
            compute=compute,
        )
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        try:
            output = render_job(job, decoded=decoded, analysis=analysis)
            if not output.encoded_bytes:
                raise RuntimeError(f"Empty render output for {path.name}")
            with tmp.open("wb") as fh:
                fh.write(output.encoded_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            export_store.release_reservation(dest)
            raise
        export_store.record_export(
            job.job_id,
            {"path": str(dest), "width": output.width, "height": output.height},
        )
        elapsed_s = time.perf_counter() - t0
        typer.echo(f"{path.name} -> {dest} ({output.width}x{output.height}) in {elapsed_s:.2f}s")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    source: Path | None = typer.Option(None, "--source", "-s", help="Optional project folder to open on launch."),
    export_dir: Path = typer.Option(Path("out/ui"), "--export-dir", help="Default export folder."),
    no_warm: bool = typer.Option(False, "--no-warm", help="Skip queuing thumbnail/prep warm jobs when --source is set."),
    device: ComputeDeviceMode = typer.Option("auto", "--device", help="Preferred LiveWorker device: auto, metal, cpu."),
    gpu: bool = typer.Option(False, "--gpu", help="Force WebGPU (wgpu) tile render backend for LiveWorker."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU tile render backend for LiveWorker."),
    max_threads: int = typer.Option(0, "--max-threads", help="LiveWorker thread cap (0 = default)."),
) -> None:
    """Start the BromideLab pixel-blind Orchestrator server."""
    render_backend = _resolve_render_backend(gpu, cpu)
    env_cache = os.environ.get("BROMIDELAB_CACHE_DIR", "").strip()
    cache_dir_path = Path(env_cache) if env_cache else Path(".cache/ui")
    app_asgi = create_app(
        raw_dir=source,
        export_dir=export_dir,
        cache_dir=cache_dir_path,
        device="cpu" if cpu else device,
        render_backend=render_backend,
        max_threads=max_threads,
    )
    if source is not None and not no_warm:
        # Keep boot instant even on 10k-photo folders; UI drives viewport-windowed thumb warming
        # via POST /api/projects/warm-window as the user scrolls.
        pass

    uvicorn.run(app_asgi, host=host, port=port, log_level="warning")


def _brand_macos_electron_bundle(electron_dir: Path) -> None:
    """Ensure the Electron macOS bundle displays 'BromideLab' instead of 'Electron'."""
    if sys.platform != "darwin":
        return
    dist_dir = electron_dir / "node_modules" / "electron" / "dist"
    electron_app = dist_dir / "Electron.app"
    branded_app = dist_dir / "BromideLab.app"
    path_txt = electron_dir / "node_modules" / "electron" / "path.txt"
    changed = False
    try:
        if electron_app.exists() and not branded_app.exists():
            electron_app.rename(branded_app)
            changed = True
        bundle = branded_app if branded_app.exists() else electron_app
        plist_path = bundle / "Contents" / "Info.plist"
        if not plist_path.exists():
            return
        macos_dir = bundle / "Contents" / "MacOS"
        exec_name = "Electron"
        if bundle == branded_app:
            old_exec = macos_dir / "Electron"
            new_exec = macos_dir / "BromideLab"
            if old_exec.exists() and not new_exec.exists():
                old_exec.rename(new_exec)
                changed = True
            if new_exec.exists():
                exec_name = "BromideLab"
        with plist_path.open("rb") as f:
            plist = plistlib.load(f)
        desired = {
            "CFBundleName": "BromideLab",
            "CFBundleDisplayName": "BromideLab",
            "CFBundleIdentifier": "com.bromidelab.desktop",
            "CFBundleIconFile": "bromidelab",
            "CFBundleExecutable": exec_name,
        }
        if any(plist.get(k) != v for k, v in desired.items()):
            plist.update(desired)
            with plist_path.open("wb") as f:
                plistlib.dump(plist, f, sort_keys=False)
            changed = True
        rel_exec = f"{bundle.name}/Contents/MacOS/{exec_name}"
        if (dist_dir / rel_exec).exists():
            cur_rel = path_txt.read_text(encoding="utf-8") if path_txt.exists() else ""
            if cur_rel != rel_exec:
                path_txt.write_text(rel_exec, encoding="utf-8")
                changed = True
        icon_src = electron_dir / "assets" / "icon.icns"
        res_dir = bundle / "Contents" / "Resources"
        if icon_src.is_file() and res_dir.is_dir():
            import shutil

            for target_name in ("bromidelab.icns", "electron.icns"):
                dst = res_dir / target_name
                if not dst.is_file() or dst.stat().st_size != icon_src.stat().st_size:
                    shutil.copy2(icon_src, dst)
                    changed = True
        if changed:
            os.utime(bundle, None)
    except OSError:
        pass


def _sanitize_electron_env(base_env: dict[str, str]) -> dict[str, str]:
    """Remove Node.js flags rejected by Electron (e.g. --use-openssl-ca)."""
    env = base_env.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    raw_opts = env.get("NODE_OPTIONS", "")
    if raw_opts:
        import shlex

        try:
            tokens = shlex.split(raw_opts)
        except ValueError:
            tokens = raw_opts.split()
        blocked = {"--use-openssl-ca", "--use-bundled-ca"}
        filtered = [t for t in tokens if t not in blocked]
        if filtered:
            env["NODE_OPTIONS"] = " ".join(shlex.quote(t) for t in filtered)
        else:
            env.pop("NODE_OPTIONS", None)
    return env


@app.command(name="app")
def desktop_app(
    source: Path | None = typer.Option(None, "--source", "-s", help="Optional project folder to open directly."),
    port: int = typer.Option(8765, "--port", help="Local BromideLab backend port."),
    cdp_port: int | None = typer.Option(None, "--cdp-port", help="Chromium remote debugging (CDP) port (default: 9222 with --dev, else 0/disabled)."),
    ui_url: str | None = typer.Option(None, "--ui-url", help="Override frontend URL loaded inside Electron."),
    dev: bool = typer.Option(False, "--dev", help="Open Chromium DevTools automatically on startup."),
    gpu: bool = typer.Option(False, "--gpu", help="Force WebGPU (wgpu) tile render backend for LiveWorker."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU tile render backend for LiveWorker."),
) -> None:
    """Launch the BromideLab Electron desktop darkroom."""
    render_backend = _resolve_render_backend(gpu, cpu)
    electron_dir = Path(__file__).resolve().parents[2] / "electron"
    _brand_macos_electron_bundle(electron_dir)
    bin_dir = electron_dir / "node_modules" / ".bin"
    electron_bin = bin_dir / ("electron.cmd" if os.name == "nt" and (bin_dir / "electron.cmd").exists() else "electron")
    if not electron_bin.exists():
        typer.secho(
            f"Electron binary not found at {electron_bin}. Run `npm --prefix electron install` first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    env = _sanitize_electron_env(os.environ)
    effective_cdp = cdp_port if cdp_port is not None else (9222 if dev else 0)
    cmd = [
        str(electron_bin),
        ".",
        f"--port={port}",
        f"--cdp-port={effective_cdp}",
    ]
    if source is not None:
        cmd.append(f"--source={source.expanduser().resolve()}")
    if dev:
        cmd.append("--dev")
    if ui_url:
        cmd.append(f"--ui-url={ui_url}")
    if render_backend == "wgpu":
        cmd.append("--gpu")
        env["BROMIDELAB_RENDER_BACKEND"] = "wgpu"
    elif render_backend == "cpu":
        cmd.append("--cpu")
        env["BROMIDELAB_RENDER_BACKEND"] = "cpu"

    child = subprocess.Popen(cmd, cwd=electron_dir, env=env)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _forward_signal(_signum: int, _frame: object) -> None:
        if child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, _forward_signal)
    signal.signal(signal.SIGINT, _forward_signal)
    try:
        rc = child.wait()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
    if rc:
        raise typer.Exit(code=rc)


if __name__ == "__main__":
    app()
