"""OpenCV-based black frame detection with advanced analysis."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

from .ffmpeg import BlackFrameSegment


@dataclass
class FrameAnalysis:
    """Detailed frame analysis result."""

    timestamp: float
    mean_luminance: float
    black_pixel_ratio: float
    is_black: bool
    histogram: Optional[np.ndarray] = None


class OpenCVBlackDetector:
    """OpenCV-based black frame detection with detailed analysis.

    Provides frame-by-frame analysis capabilities not available
    in FFmpeg, useful for:
    - Custom black detection logic
    - Frame thumbnail extraction
    - Histogram analysis
    - Integration with ML/LLM pipelines
    """

    def __init__(
        self,
        luminance_threshold: float = 10.0,
        black_ratio_threshold: float = 0.98,
    ):
        """Initialize OpenCV detector.

        Args:
            luminance_threshold: Max luminance for "black" pixel (0-255).
            black_ratio_threshold: Ratio of black pixels for black frame.
        """
        self.luminance_threshold = luminance_threshold
        self.black_ratio_threshold = black_ratio_threshold

    def detect(
        self,
        file_path: Path,
        min_duration: float = 0.1,
        sample_rate: float = 1.0,
        max_duration: Optional[float] = None,
    ) -> List[BlackFrameSegment]:
        """Detect black frames using OpenCV.

        Args:
            file_path: Path to video file.
            min_duration: Minimum black segment duration.
            sample_rate: Frames to analyze per second (higher = slower but more accurate).
            max_duration: Maximum segment duration to consider.

        Returns:
            List of black frame segments.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Analyzing with OpenCV: {file_path}")

        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {file_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        # Calculate frame step based on sample rate
        frame_step = max(1, int(fps / sample_rate))

        logger.info(f"Video: {duration:.2f}s, {fps:.2f}fps, sampling every {frame_step} frames")

        # Analyze frames
        black_frames = []
        frame_idx = 0

        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                break

            timestamp = frame_idx / fps
            analysis = self._analyze_frame(frame, timestamp)

            if analysis.is_black:
                black_frames.append(analysis)

            frame_idx += frame_step

        cap.release()

        # Group consecutive black frames into segments
        segments = self._group_into_segments(black_frames, fps, min_duration)

        # Filter by max duration
        if max_duration is not None:
            segments = [s for s in segments if s.duration <= max_duration]

        logger.info(f"Found {len(segments)} black frame segments")
        return segments

    def _analyze_frame(self, frame: np.ndarray, timestamp: float) -> FrameAnalysis:
        """Analyze a single frame for blackness.

        Args:
            frame: BGR frame from OpenCV.
            timestamp: Frame timestamp in seconds.

        Returns:
            Frame analysis result.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate mean luminance
        mean_lum = np.mean(gray)

        # Calculate ratio of black pixels
        black_pixels = np.sum(gray < self.luminance_threshold)
        total_pixels = gray.size
        black_ratio = black_pixels / total_pixels

        # Determine if frame is black
        is_black = black_ratio >= self.black_ratio_threshold

        return FrameAnalysis(
            timestamp=timestamp,
            mean_luminance=mean_lum,
            black_pixel_ratio=black_ratio,
            is_black=is_black,
        )

    def _group_into_segments(
        self,
        black_frames: List[FrameAnalysis],
        fps: float,
        min_duration: float,
    ) -> List[BlackFrameSegment]:
        """Group consecutive black frames into segments.

        Args:
            black_frames: List of black frame analyses.
            fps: Video frame rate.
            min_duration: Minimum segment duration.

        Returns:
            List of black frame segments.
        """
        if not black_frames:
            return []

        segments = []
        segment_start = black_frames[0].timestamp
        prev_timestamp = black_frames[0].timestamp

        # Maximum gap between frames to consider them continuous
        max_gap = 2.0 / fps  # Allow small gaps

        for frame in black_frames[1:]:
            gap = frame.timestamp - prev_timestamp

            if gap > max_gap + 0.1:
                # End current segment
                duration = prev_timestamp - segment_start + (1.0 / fps)
                if duration >= min_duration:
                    segments.append(BlackFrameSegment(
                        start=segment_start,
                        end=prev_timestamp + (1.0 / fps),
                        duration=duration,
                    ))
                # Start new segment
                segment_start = frame.timestamp

            prev_timestamp = frame.timestamp

        # Handle last segment
        duration = prev_timestamp - segment_start + (1.0 / fps)
        if duration >= min_duration:
            segments.append(BlackFrameSegment(
                start=segment_start,
                end=prev_timestamp + (1.0 / fps),
                duration=duration,
            ))

        return segments

    def extract_thumbnails(
        self,
        file_path: Path,
        segments: List[BlackFrameSegment],
        output_dir: Path,
        before_offset: float = 1.0,
        after_offset: float = 1.0,
    ) -> List[Tuple[Path, Path]]:
        """Extract thumbnails before and after black segments.

        Useful for LLM-based scene analysis.

        Args:
            file_path: Path to video file.
            segments: Black frame segments.
            output_dir: Directory for thumbnails.
            before_offset: Seconds before black to capture.
            after_offset: Seconds after black to capture.

        Returns:
            List of (before_path, after_path) tuples.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {file_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        thumbnails = []

        for i, segment in enumerate(segments):
            # Capture before
            before_time = max(0, segment.start - before_offset)
            before_frame = int(before_time * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, before_frame)
            ret, frame = cap.read()

            before_path = output_dir / f"segment_{i:03d}_before.jpg"
            if ret:
                cv2.imwrite(str(before_path), frame)

            # Capture after
            after_time = segment.end + after_offset
            after_frame = int(after_time * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, after_frame)
            ret, frame = cap.read()

            after_path = output_dir / f"segment_{i:03d}_after.jpg"
            if ret:
                cv2.imwrite(str(after_path), frame)

            thumbnails.append((before_path, after_path))

        cap.release()
        return thumbnails

    def get_luminance_timeline(
        self,
        file_path: Path,
        sample_rate: float = 1.0,
    ) -> List[Tuple[float, float]]:
        """Get luminance values over time.

        Useful for visualizing dark/light patterns in video.

        Args:
            file_path: Path to video file.
            sample_rate: Samples per second.

        Returns:
            List of (timestamp, mean_luminance) tuples.
        """
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {file_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_step = max(1, int(fps / sample_rate))

        timeline = []
        frame_idx = 0

        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_lum = float(np.mean(gray))
            timestamp = frame_idx / fps

            timeline.append((timestamp, mean_lum))
            frame_idx += frame_step

        cap.release()
        return timeline
