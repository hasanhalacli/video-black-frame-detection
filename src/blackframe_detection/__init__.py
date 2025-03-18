"""Video black frame detection for scene transitions and ad breaks."""

from .core.detector import BlackFrameDetector
from .core.ffmpeg import FFmpegBlackDetector
from .core.opencv_detector import OpenCVBlackDetector
from .exporters.json_exporter import JSONExporter
from .exporters.srt_exporter import SRTExporter

__version__ = "0.1.0"
__all__ = [
    "BlackFrameDetector",
    "FFmpegBlackDetector",
    "OpenCVBlackDetector",
    "JSONExporter",
    "SRTExporter",
]
