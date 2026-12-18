"""CLI entrypoint for BromideLab darkroom RAW editor and batch renderer."""

import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import typer
import uvicorn

from film_sim.models import STOCK_SPECS, EditParams
from film_sim.pipeline import process_image
from film_sim.raw_io import list_supported_images
from film_sim.server import create_app

app = typer.Typer(
    name="bromidelab",
    help="BromideLab · Photochemical darkroom RAW photo editor with calibrated film simulations at its core.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """BromideLab · Photochemical darkroom RAW photo editor with calibrated film simulations at its core."""


@app.command()
def stocks() -> None:
    """List available grain-free film simulations."""
    for s in STOCK_SPECS.values():
        typer.echo(f"{s.stock_id:22s} | {s.category:13s} | {s.display_name} — {s.tagline}")


@app.command()
def render(
    source: Path = typer.Argument(..., help="Input RAW or image file, or folder of images."),
    stock: str = typer.Option("kodak_gold_200", "--stock", "-s", help="Film simulation ID."),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output directory."),
    fmt: str = typer.Option("jpeg", "--format", "-f", help="Export format: jpeg, png, tiff, webp."),
    quality: int = typer.Option(96, "--quality", "-q", help="JPEG/WebP quality (60-100)."),
    ev: float = typer.Option(0.0, "--ev", help="Exposure shift (-3.0..+3.0 EV)."),
    modern: bool = typer.Option(False, "--modern/--accurate", help="Use Modern Film refined recreation vs. Accurate analog."),
    chroma_nr: float | None = typer.Option(None, "--chroma-nr", help="Chroma noise reduction (0-100)."),
    luma_nr: float | None = typer.Option(None, "--luma-nr", help="Luminance noise reduction (0-100)."),
    auto_nr: bool = typer.Option(False, "--auto-nr/--no-auto-nr", help="Auto-enable noise-calibrated OIDN + wavelet NR."),
) -> None:
    """Batch-render a file or folder cleanly using a chosen Film Simulation."""
    if not source.exists():
        typer.echo(f"Error: {source} not found.", err=True)
        raise typer.Exit(code=1)
    if stock not in STOCK_SPECS:
        typer.echo(f"Unknown stock '{stock}'. Run `bromidelab stocks` to see options.", err=True)
        raise typer.Exit(code=1)

    files = [source] if source.is_file() else list_supported_images(source)
    if not files:
        typer.echo(f"No supported images in {source}.", err=True)
        raise typer.Exit(code=1)

    ext = "jpg" if fmt.lower() in ("jpg", "jpeg") else fmt.lower()
    use_auto_nr = auto_nr or (modern and chroma_nr is None and luma_nr is None)
    edits = EditParams(
        stock_id=stock,
        exposure_ev=ev,
        modern_film=modern,
        chroma_nr=float(chroma_nr or 0.0),
        luma_nr=float(luma_nr or 0.0),
    )
    for path in files:
        out_path = out / f"{path.stem}_{stock}.{ext}"
        res = process_image(
            path,
            out_path,
            edits=edits,
            fmt=fmt,
            quality=quality,
            auto_nr=use_auto_nr,
        )
        typer.echo(f"{path.name} -> {out_path} ({res.width}x{res.height}) in {res.elapsed_s}s")


@app.command()
def ui(
    source: Path | None = typer.Option(None, "--source", "-s", help="Optional RAW project folder to open on launch."),
    export_dir: Path = typer.Option(Path("out/ui"), "--export-dir", help="Default export folder."),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    warm: bool = typer.Option(True, "--warm/--no-warm", help="Pre-warm thumbnails/proxies when --source is set."),
) -> None:
    """Start the BromideLab Darkroom RAW photo studio UI."""
    app_asgi = create_app(raw_dir=source, export_dir=export_dir)
    if warm and source is not None:
        typer.echo(f"Warming preview cache for {source}...")
        app_asgi.state.svc.warm_all()
        typer.echo("Cache ready.")
    uvicorn.run(app_asgi, host=host, port=port, log_level="warning")


def _brand_macos_electron_bundle(electron_dir: Path) -> None:
    """Ensure the Electron macOS bundle displays 'BromideLab' instead of 'Electron' in the menu bar."""
    if sys.platform != "darwin":
        return
    bundle = electron_dir / "node_modules" / "electron" / "dist" / "Electron.app"
    plist_path = bundle / "Contents" / "Info.plist"
    if not plist_path.exists():
        return
    try:
        with plist_path.open("rb") as f:
            plist = plistlib.load(f)
        desired = {
            "CFBundleName": "BromideLab",
            "CFBundleDisplayName": "BromideLab",
            "CFBundleIdentifier": "com.bromidelab.desktop",
        }
        if any(plist.get(k) != v for k, v in desired.items()):
            plist.update(desired)
            with plist_path.open("wb") as f:
                plistlib.dump(plist, f, sort_keys=False)
            os.utime(bundle, None)
    except OSError:
        pass


@app.command(name="app")
def desktop_app(
    source: Path | None = typer.Option(None, "--source", "-s", help="Optional project folder to open directly, bypassing Select Project."),
    port: int = typer.Option(8765, "--port", help="Local BromideLab backend port."),
    cdp_port: int = typer.Option(9222, "--cdp-port", help="Chromium remote debugging (CDP) port (0 disables)."),
    ui_url: str | None = typer.Option(None, "--ui-url", help="Override frontend URL loaded inside Electron (e.g., Vite dev server)."),
    dev: bool = typer.Option(False, "--dev", help="Open Chromium DevTools automatically on startup."),
) -> None:
    """Launch the BromideLab Electron desktop darkroom."""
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

    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    cmd = [
        str(electron_bin),
        ".",
        f"--port={port}",
        f"--cdp-port={cdp_port}",
    ]
    if source is not None:
        cmd.append(f"--source={source.expanduser().resolve()}")
    if dev:
        cmd.append("--dev")
    if ui_url:
        cmd.append(f"--ui-url={ui_url}")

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
