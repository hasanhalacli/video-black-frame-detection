"""Command-line interface for black frame detection."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .core.detector import BlackFrameDetector
from .exporters.json_exporter import JSONExporter
from .exporters.srt_exporter import SRTExporter

app = typer.Typer(
    name="blackframe-detect",
    help="Detect black frames in video for scene transitions and ad breaks.",
)

console = Console()


@app.command()
def detect(
    file_path: Path = typer.Argument(..., help="Path to video file"),
    method: str = typer.Option("ffmpeg", help="Detection method: ffmpeg, opencv, combined"),
    min_duration: float = typer.Option(0.1, "--min-duration", "-m", help="Minimum black duration (seconds)"),
    max_duration: Optional[float] = typer.Option(None, "--max-duration", "-M", help="Maximum duration"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path"),
    format: str = typer.Option("json", "--format", "-f", help="Output format: json, srt"),
):
    """Detect black frame segments in a video file.

    Examples:

        # Basic detection
        blackframe-detect video.mp4

        # Detect longer black segments (scene breaks)
        blackframe-detect video.mp4 -m 0.5

        # Export to SRT for video editing
        blackframe-detect video.mp4 -f srt -o blacks.srt
    """
    if not file_path.exists():
        console.print(f"[red]Error: File not found: {file_path}[/red]")
        raise typer.Exit(1)

    console.print(f"[blue]Analyzing:[/blue] {file_path}")
    console.print(f"[blue]Method:[/blue] {method}")

    detector = BlackFrameDetector()

    with console.status("[bold green]Detecting black frames..."):
        result = detector.detect(
            file_path,
            method=method,
            min_duration=min_duration,
            max_duration=max_duration,
        )

    console.print(f"\n[green]Found {len(result.segments)} black frame segments[/green]")

    if result.segments:
        table = Table(title="Black Frame Segments")
        table.add_column("#", style="cyan")
        table.add_column("Start", style="green")
        table.add_column("End", style="green")
        table.add_column("Duration", style="yellow")

        for i, seg in enumerate(result.segments[:20], 1):
            table.add_row(
                str(i),
                f"{seg.start:.3f}s",
                f"{seg.end:.3f}s",
                f"{seg.duration:.3f}s",
            )

        if len(result.segments) > 20:
            table.add_row("...", "...", "...", "...")

        console.print(table)

    if output or format:
        output_path = output or file_path.with_suffix(f".black.{format}")

        if format == "json":
            exporter = JSONExporter()
            exporter.export(result, output_path)
        else:
            exporter = SRTExporter()
            exporter.export(result, output_path)

        console.print(f"\n[green]Exported to:[/green] {output_path}")


@app.command()
def ad_breaks(
    file_path: Path = typer.Argument(..., help="Path to video file"),
    num_breaks: int = typer.Option(4, "--breaks", "-n", help="Number of ad breaks"),
    min_duration: float = typer.Option(0.5, "--min-duration", "-m", help="Minimum black duration"),
    method: str = typer.Option("ffmpeg", help="Detection method"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output JSON file"),
):
    """Find optimal ad break insertion points.

    Examples:

        blackframe-detect ad-breaks video.mp4 -n 4
    """
    if not file_path.exists():
        console.print(f"[red]Error: File not found: {file_path}[/red]")
        raise typer.Exit(1)

    console.print(f"[blue]Finding {num_breaks} ad break points in:[/blue] {file_path}")

    detector = BlackFrameDetector()

    with console.status("[bold green]Analyzing..."):
        result = detector.detect(file_path, method=method, min_duration=min_duration)
        break_points = result.get_ad_break_points(num_breaks)

    console.print(f"\n[green]Found {len(break_points)} ad break points[/green]")

    if break_points:
        table = Table(title="Recommended Ad Break Points")
        table.add_column("Break #", style="cyan")
        table.add_column("Position", style="green")
        table.add_column("Timecode", style="yellow")

        for i, pos in enumerate(break_points, 1):
            hours = int(pos // 3600)
            minutes = int((pos % 3600) // 60)
            seconds = pos % 60
            timecode = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
            table.add_row(str(i), f"{pos:.3f}s", timecode)

        console.print(table)

    if output:
        exporter = JSONExporter()
        exporter.export(result, output)
        console.print(f"\n[green]Exported to:[/green] {output}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Host to bind"),
    port: int = typer.Option(8001, help="Port to bind"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
):
    """Start the REST API server."""
    import uvicorn

    console.print(f"[green]Starting server at http://{host}:{port}[/green]")
    uvicorn.run("blackframe_detection.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
