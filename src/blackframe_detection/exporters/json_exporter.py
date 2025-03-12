"""JSON export for black frame detection results."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..core.detector import DetectionResult


class JSONExporter:
    """Export black frame detection results to JSON format."""

    def __init__(self, pretty: bool = True, include_metadata: bool = True):
        """Initialize JSON exporter."""
        self.pretty = pretty
        self.include_metadata = include_metadata

    def export(
        self,
        result: DetectionResult,
        output_path: Optional[Path] = None,
    ) -> str:
        """Export detection result to JSON."""
        data = result.to_dict()

        if self.include_metadata:
            data["export_metadata"] = {
                "exported_at": datetime.now().isoformat(),
                "format": "json",
                "version": "1.0",
            }

            data["ad_break_suggestions"] = [
                {"position": pos, "position_formatted": self._format_time(pos)}
                for pos in result.get_ad_break_points(5)
            ]

            data["scene_boundaries"] = [
                {"position": pos, "position_formatted": self._format_time(pos)}
                for pos in result.get_scene_boundaries()
            ]

        for segment in data["segments"]:
            segment["start_formatted"] = self._format_time(segment["start"])
            segment["end_formatted"] = self._format_time(segment["end"])

        json_str = json.dumps(
            data,
            indent=2 if self.pretty else None,
            ensure_ascii=False,
        )

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json_str, encoding="utf-8")

        return json_str

    def _format_time(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS.mmm."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
