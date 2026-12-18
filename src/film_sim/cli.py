"""CLI entrypoint for BromideLab darkroom RAW editor and batch renderer."""

from pathlib import Path
import typer
import uvicorn

from film_sim.models import STOCK_SPECS, EditParams
from film_sim.pipeline import process_image
from film_sim.raw_io import RAW_EXTENSIONS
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

    allowed = RAW_EXTENSIONS | {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
    files = [source] if source.is_file() else sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in allowed)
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
    source: Path = typer.Option(Path("sample-raws"), "--source", "-s", help="RAW folder to browse."),
    export_dir: Path = typer.Option(Path("out/ui"), "--export-dir", help="Default export folder."),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    warm: bool = typer.Option(True, "--warm/--no-warm", help="Pre-warm thumbnails/proxies before serving."),
) -> None:
    """Start the BromideLab Darkroom RAW photo studio UI."""
    app_asgi = create_app(raw_dir=source, export_dir=export_dir)
    if warm:
        typer.echo(f"Warming preview cache for {source}...")
        app_asgi.state.svc.warm_all()
        typer.echo("Cache ready.")
    uvicorn.run(app_asgi, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
