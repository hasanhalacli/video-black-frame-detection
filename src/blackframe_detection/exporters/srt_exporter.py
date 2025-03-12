"""SRT subtitle export for black frame detection results."""

from pathlib import Path
from typing import Optional

from ..core.detector import DetectionResult


class SRTExporter:
    """Export black frame detection results to SRT subtitle format."""

    def __init__(self, mode: str = "black_markers"):
        """Initialize SRT exporter.

        Args:
            mode: Export mode (black_markers, ad_breaks, scene_boundaries, all).
        """
        self.mode = mode

    def export(
        self,
        result: DetectionResult,
        output_path: Optional[Path] = None,
    ) -> str:
        """Export detection result to SRT format."""
        entries = []
        index = 1

        if self.mode in ("black_markers", "all"):
            for segment in result.segments:
                entries.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": f"[BLACK] Duration: {segment.duration:.2f}s",
                })

        if self.mode in ("ad_breaks", "all"):
            break_points = result.get_ad_break_points(5)
            for i, pos in enumerate(break_points):
                entries.append({
                    "start": max(0, pos - 1.5),
                    "end": pos + 1.5,
                    "text": f">>> AD BREAK {i + 1} <<<",
                })

        if self.mode in ("scene_boundaries", "all"):
            for i, pos in enumerate(result.get_scene_boundaries()):
                entries.append({
                    "start": pos,
                    "end": pos + 2.0,
                    "text": f"[SCENE {i + 1}]",
                })

        # Sort by start time
        entries.sort(key=lambda e: e["start"])

        # Format SRT
        srt_content = []
        for i, entry in enumerate(entries, 1):
            start_time = self._format_srt_time(entry["start"])
            end_time = self._format_srt_time(entry["end"])
            srt_content.append(f"{i}\n{start_time} --> {end_time}\n{entry['text']}\n")

        srt_str = "\n".join(srt_content)

        if output_path:
            Path(output_path).write_text(srt_str, encoding="utf-8")

        return srt_str

    def _format_srt_time(self, seconds: float) -> str:
        """Format seconds as SRT timestamp."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
