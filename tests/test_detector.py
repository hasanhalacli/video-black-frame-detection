"""Tests for black frame detector."""

import pytest
from unittest.mock import patch

from blackframe_detection.core.ffmpeg import FFmpegBlackDetector, BlackFrameSegment
from blackframe_detection.core.detector import BlackFrameDetector, DetectionResult


class TestBlackFrameSegment:
    """Tests for BlackFrameSegment dataclass."""

    def test_midpoint_calculation(self):
        segment = BlackFrameSegment(start=10.0, end=20.0, duration=10.0)
        assert segment.midpoint == 15.0

    def test_to_dict(self):
        segment = BlackFrameSegment(start=5.0, end=8.5, duration=3.5)
        data = segment.to_dict()
        assert data["start"] == 5.0
        assert data["end"] == 8.5
        assert data["duration"] == 3.5


class TestDetectionResult:
    """Tests for DetectionResult."""

    def test_get_ad_break_points(self):
        segments = [
            BlackFrameSegment(start=10, end=12, duration=2),
            BlackFrameSegment(start=30, end=35, duration=5),
            BlackFrameSegment(start=60, end=63, duration=3),
        ]

        result = DetectionResult(
            file_path="test.mp4",
            duration=100,
            segments=segments,
            method="ffmpeg",
            settings={},
        )

        points = result.get_ad_break_points(2)
        assert len(points) == 2

    def test_get_scene_boundaries(self):
        segments = [
            BlackFrameSegment(start=10, end=11, duration=1),
            BlackFrameSegment(start=30, end=31, duration=1),
        ]

        result = DetectionResult(
            file_path="test.mp4",
            duration=100,
            segments=segments,
            method="ffmpeg",
            settings={},
        )

        boundaries = result.get_scene_boundaries()
        assert boundaries == [10, 30]


class TestFFmpegBlackDetector:
    """Tests for FFmpegBlackDetector."""

    def test_parse_blackdetect_output(self):
        detector = FFmpegBlackDetector.__new__(FFmpegBlackDetector)
        detector.ffmpeg_path = "ffmpeg"

        output = """
[blackdetect @ 0x123] black_start:5.0 black_end:8.0 black_duration:3.0
[blackdetect @ 0x123] black_start:15.0 black_end:17.5 black_duration:2.5
"""

        segments = detector._parse_blackdetect_output(output)

        assert len(segments) == 2
        assert segments[0].start == 5.0
        assert segments[0].end == 8.0
        assert segments[0].duration == 3.0
