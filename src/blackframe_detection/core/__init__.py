"""Core detection modules."""

from .detector import BlackFrameDetector
from .ffmpeg import FFmpegBlackDetector
from .opencv_detector import OpenCVBlackDetector

__all__ = ["BlackFrameDetector", "FFmpegBlackDetector", "OpenCVBlackDetector"]
