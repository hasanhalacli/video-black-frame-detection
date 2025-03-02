"""FFmpeg-based black frame detection."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import json

from loguru import logger


@dataclass
class BlackFrameSegment:
    """Detected black frame segment."""

    start: float
    end: float
    duration: float

    @property
    def midpoint(self) -> float:
        """Get midpoint of black segment."""
        return self.start + (self.duration / 2)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "midpoint": round(self.midpoint, 3),
        }


class FFmpegBlackDetector:
    """FFmpeg-based black frame detection.

    Uses FFmpeg's blackdetect filter for fast, accurate detection.

    Black Detection Parameters:
    --------------------------
    - black_min_duration: Minimum duration of black (seconds)
      - 0.1s: Single black frames (scene cuts)
      - 0.5s: Short fades
      - 1.0s: Deliberate black segments
      - 2.0s+: Ad break markers

    - picture_black_ratio_th: Ratio of black pixels required (0.0-1.0)
      - 0.90: Allow some noise/logos
      - 0.95: Near-complete black
      - 0.98: Almost perfect black (default)
      - 1.00: 100% black only

    - pixel_black_th: Pixel luminance threshold (0.0-1.0)
      - 0.05: Very strict (only true black)
      - 0.10: Standard threshold (default)
      - 0.15: Allow dark grays
      - 0.20: Include very dark scenes
    """

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
    ):
        """Initialize FFmpeg detector.

        Args:
            ffmpeg_path: Path to ffmpeg binary.
            ffprobe_path: Path to ffprobe binary.
        """
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path
        self._verify_ffmpeg()

    def _verify_ffmpeg(self) -> None:
        """Verify FFmpeg is available."""
        try:
            subprocess.run(
                [self.ffmpeg_path, "-version"],
                capture_output=True,
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(f"FFmpeg not found at {self.ffmpeg_path}: {e}")

    def get_video_info(self, file_path: Path) -> dict:
        """Get video file information.

        Args:
            file_path: Path to video file.

        Returns:
            Video information dictionary.
        """
        cmd = [
            self.ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(file_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    def detect(
        self,
        file_path: Path,
        min_duration: float = 0.1,
        picture_black_ratio: float = 0.98,
        pixel_black_threshold: float = 0.10,
        max_duration: Optional[float] = None,
    ) -> List[BlackFrameSegment]:
        """Detect black frame segments in video.

        Args:
            file_path: Path to video file.
            min_duration: Minimum black duration in seconds.
            picture_black_ratio: Ratio of frame that must be black (0.0-1.0).
            pixel_black_threshold: Luminance threshold for black pixels.
            max_duration: Maximum segment duration to consider.

        Returns:
            List of detected black frame segments.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Analyzing: {file_path}")
        logger.info(
            f"Settings: min_duration={min_duration}s, "
            f"ratio={picture_black_ratio}, threshold={pixel_black_threshold}"
        )

        # Build blackdetect filter
        filter_str = (
            f"blackdetect="
            f"d={min_duration}:"
            f"pic_th={picture_black_ratio}:"
            f"pix_th={pixel_black_threshold}"
        )

        cmd = [
            self.ffmpeg_path,
            "-i", str(file_path),
            "-vf", filter_str,
            "-an",
            "-f", "null",
            "-",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        # Parse output from stderr
        segments = self._parse_blackdetect_output(result.stderr)

        # Filter by max duration if specified
        if max_duration is not None:
            segments = [s for s in segments if s.duration <= max_duration]

        logger.info(f"Found {len(segments)} black frame segments")
        return segments

    def _parse_blackdetect_output(self, output: str) -> List[BlackFrameSegment]:
        """Parse FFmpeg blackdetect output.

        Args:
            output: FFmpeg stderr output.

        Returns:
            List of black frame segments.
        """
        segments = []

        # Pattern: black_start:X black_end:Y black_duration:Z
        pattern = re.compile(
            r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)"
        )

        for match in pattern.finditer(output):
            segments.append(BlackFrameSegment(
                start=float(match.group(1)),
                end=float(match.group(2)),
                duration=float(match.group(3)),
            ))

        return segments

    def detect_scene_changes(
        self,
        file_path: Path,
        threshold: float = 0.4,
    ) -> List[float]:
        """Detect scene changes using FFmpeg scdet filter.

        Complements black frame detection by finding hard cuts.

        Args:
            file_path: Path to video file.
            threshold: Scene change threshold (0.0-1.0).

        Returns:
            List of scene change timestamps.
        """
        cmd = [
            self.ffmpeg_path,
            "-i", str(file_path),
            "-vf", f"select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f", "null",
            "-",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        # Parse timestamps from showinfo output
        timestamps = []
        pts_pattern = re.compile(r"pts_time:([\d.]+)")

        for match in pts_pattern.finditer(result.stderr):
            timestamps.append(float(match.group(1)))

        return timestamps

    def detect_for_ads(
        self,
        file_path: Path,
        min_duration: float = 0.5,
        prefer_longer: bool = True,
    ) -> List[BlackFrameSegment]:
        """Detect black segments suitable for ad insertion.

        Args:
            file_path: Path to video file.
            min_duration: Minimum black duration for ad break.
            prefer_longer: Sort by duration (longest first).

        Returns:
            List of black segments suitable for ads.
        """
        segments = self.detect(file_path, min_duration=min_duration)

        if prefer_longer:
            segments.sort(key=lambda s: s.duration, reverse=True)

        return segments
