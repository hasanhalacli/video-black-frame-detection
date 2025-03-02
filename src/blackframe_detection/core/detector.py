"""Main black frame detector combining multiple methods."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

from loguru import logger

from .ffmpeg import FFmpegBlackDetector, BlackFrameSegment
from .opencv_detector import OpenCVBlackDetector


@dataclass
class DetectionResult:
    """Complete black frame detection result."""

    file_path: str
    duration: float
    segments: List[BlackFrameSegment]
    method: str
    settings: dict

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "file_path": self.file_path,
            "duration": round(self.duration, 3),
            "total_segments": len(self.segments),
            "method": self.method,
            "settings": self.settings,
            "segments": [s.to_dict() for s in self.segments],
        }

    def get_ad_break_points(self, count: int = 5) -> List[float]:
        """Get recommended ad break insertion points.

        Args:
            count: Number of ad break points to return.

        Returns:
            List of timestamps (midpoints of longest black segments).
        """
        sorted_segments = sorted(
            self.segments,
            key=lambda s: s.duration,
            reverse=True,
        )

        points = [s.midpoint for s in sorted_segments[:count]]
        return sorted(points)

    def get_scene_boundaries(self) -> List[float]:
        """Get scene boundary timestamps.

        Returns start times of black segments as scene boundaries.

        Returns:
            List of scene boundary timestamps.
        """
        return sorted([s.start for s in self.segments])


class BlackFrameDetector:
    """Unified black frame detector with multiple methods.

    Methods:
    - ffmpeg: Fast, uses FFmpeg's blackdetect filter
    - opencv: Detailed analysis with OpenCV
    - combined: Both methods for maximum accuracy

    Usage:
        detector = BlackFrameDetector()

        # Fast detection
        result = detector.detect("video.mp4", method="ffmpeg")

        # Detailed analysis
        result = detector.detect("video.mp4", method="opencv")

        # Find ad break points
        breaks = result.get_ad_break_points(5)
    """

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
    ):
        """Initialize detector.

        Args:
            ffmpeg_path: Path to ffmpeg binary.
            ffprobe_path: Path to ffprobe binary.
        """
        self.ffmpeg = FFmpegBlackDetector(ffmpeg_path, ffprobe_path)
        self._opencv = None

    @property
    def opencv(self) -> OpenCVBlackDetector:
        """Lazy-load OpenCV detector."""
        if self._opencv is None:
            self._opencv = OpenCVBlackDetector()
        return self._opencv

    def detect(
        self,
        file_path: str | Path,
        method: Literal["ffmpeg", "opencv", "combined"] = "ffmpeg",
        min_duration: float = 0.1,
        max_duration: Optional[float] = None,
        picture_black_ratio: float = 0.98,
        pixel_threshold: float = 0.10,
    ) -> DetectionResult:
        """Detect black frame segments in video.

        Args:
            file_path: Path to video file.
            method: Detection method (ffmpeg, opencv, combined).
            min_duration: Minimum black segment duration.
            max_duration: Maximum segment duration to consider.
            picture_black_ratio: Ratio of frame that must be black.
            pixel_threshold: Luminance threshold for black pixels.

        Returns:
            Detection result with black frame segments.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Detecting black frames in {file_path} using {method}")

        settings = {
            "method": method,
            "min_duration": min_duration,
            "max_duration": max_duration,
            "picture_black_ratio": picture_black_ratio,
            "pixel_threshold": pixel_threshold,
        }

        if method == "ffmpeg":
            segments = self.ffmpeg.detect(
                file_path,
                min_duration=min_duration,
                picture_black_ratio=picture_black_ratio,
                pixel_black_threshold=pixel_threshold,
                max_duration=max_duration,
            )

        elif method == "opencv":
            segments = self.opencv.detect(
                file_path,
                min_duration=min_duration,
                max_duration=max_duration,
            )

        elif method == "combined":
            segments = self._combined_detect(
                file_path,
                min_duration=min_duration,
                max_duration=max_duration,
                picture_black_ratio=picture_black_ratio,
                pixel_threshold=pixel_threshold,
            )

        else:
            raise ValueError(f"Unknown method: {method}")

        # Get file duration
        info = self.ffmpeg.get_video_info(file_path)
        duration = float(info["format"]["duration"])

        return DetectionResult(
            file_path=str(file_path),
            duration=duration,
            segments=segments,
            method=method,
            settings=settings,
        )

    def _combined_detect(
        self,
        file_path: Path,
        min_duration: float,
        max_duration: Optional[float],
        picture_black_ratio: float,
        pixel_threshold: float,
    ) -> List[BlackFrameSegment]:
        """Combined detection using both FFmpeg and OpenCV.

        Uses FFmpeg for speed, OpenCV for verification.

        Args:
            file_path: Path to video file.
            min_duration: Minimum segment duration.
            max_duration: Maximum segment duration.
            picture_black_ratio: Black ratio threshold.
            pixel_threshold: Pixel threshold.

        Returns:
            Verified black frame segments.
        """
        logger.info("Running combined detection (FFmpeg + OpenCV)")

        # Step 1: Fast FFmpeg detection
        ffmpeg_segments = self.ffmpeg.detect(
            file_path,
            min_duration=min_duration,
            picture_black_ratio=picture_black_ratio,
            pixel_black_threshold=pixel_threshold,
            max_duration=max_duration,
        )

        if not ffmpeg_segments:
            return []

        # Step 2: Verify with OpenCV (sample middle of each segment)
        verified = []

        for segment in ffmpeg_segments:
            # Check middle of segment
            mid_time = segment.midpoint

            # Quick OpenCV check at midpoint
            if self._verify_black_at_time(file_path, mid_time):
                verified.append(segment)
            else:
                logger.debug(f"Filtered segment {segment.start:.2f}-{segment.end:.2f}")

        logger.info(f"Combined: {len(ffmpeg_segments)} -> {len(verified)} verified")
        return verified

    def _verify_black_at_time(self, file_path: Path, timestamp: float) -> bool:
        """Verify black frame at specific timestamp.

        Args:
            file_path: Path to video file.
            timestamp: Timestamp to check.

        Returns:
            True if frame is black.
        """
        import cv2

        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            return True  # Assume valid if can't verify

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_num = int(timestamp * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return True

        # Check if frame is black
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_lum = gray.mean()

        return mean_lum < 25  # Conservative threshold

    def detect_ad_breaks(
        self,
        file_path: str | Path,
        num_breaks: int = 4,
        min_black_duration: float = 0.5,
        method: Literal["ffmpeg", "opencv", "combined"] = "ffmpeg",
    ) -> List[float]:
        """Detect optimal ad break insertion points.

        Finds black segments distributed throughout content.

        Args:
            file_path: Path to video file.
            num_breaks: Desired number of ad breaks.
            min_black_duration: Minimum black duration for ad break.
            method: Detection method.

        Returns:
            List of recommended ad break timestamps.
        """
        result = self.detect(
            file_path,
            method=method,
            min_duration=min_black_duration,
        )

        if not result.segments:
            logger.warning("No suitable black segments found for ad breaks")
            return []

        # Distribute breaks throughout content
        return self._distribute_breaks(
            result.segments,
            result.duration,
            num_breaks,
        )

    def _distribute_breaks(
        self,
        segments: List[BlackFrameSegment],
        duration: float,
        num_breaks: int,
    ) -> List[float]:
        """Distribute ad breaks evenly throughout content.

        Args:
            segments: Available black segments.
            duration: Total content duration.
            num_breaks: Desired number of breaks.

        Returns:
            List of break point timestamps.
        """
        if not segments:
            return []

        # Target positions (evenly distributed)
        targets = [duration * (i + 1) / (num_breaks + 1) for i in range(num_breaks)]

        # Find best segment for each target
        break_points = []
        used_segments = set()

        for target in targets:
            best_segment = None
            best_distance = float("inf")

            for i, segment in enumerate(segments):
                if i in used_segments:
                    continue

                distance = abs(segment.midpoint - target)
                if distance < best_distance:
                    best_distance = distance
                    best_segment = (i, segment)

            if best_segment:
                used_segments.add(best_segment[0])
                break_points.append(best_segment[1].midpoint)

        return sorted(break_points)
