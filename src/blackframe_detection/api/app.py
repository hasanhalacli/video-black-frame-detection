"""FastAPI application for black frame detection service."""

import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from ..core.detector import BlackFrameDetector
from ..exporters.json_exporter import JSONExporter
from ..exporters.srt_exporter import SRTExporter


def create_app(ffmpeg_path: str = "ffmpeg") -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="Black Frame Detection API",
        description="Detect black frames in video for scene transitions and ad breaks",
        version="0.1.0",
    )

    detector = BlackFrameDetector(ffmpeg_path=ffmpeg_path)
    json_exporter = JSONExporter()
    srt_exporter = SRTExporter()

    @app.get("/health")
    async def health_check():
        return {"status": "healthy", "service": "blackframe-detection"}

    @app.post("/detect")
    async def detect_black_frames(
        file: UploadFile = File(...),
        method: Literal["ffmpeg", "opencv", "combined"] = Query("ffmpeg"),
        min_duration: float = Query(0.1),
        max_duration: Optional[float] = Query(None),
        export_format: Literal["json", "srt"] = Query("json"),
    ):
        """Detect black frames in uploaded video."""
        suffix = Path(file.filename).suffix if file.filename else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            result = detector.detect(
                tmp_path,
                method=method,
                min_duration=min_duration,
                max_duration=max_duration,
            )

            if export_format == "json":
                return JSONResponse(content=result.to_dict())
            else:
                srt_content = srt_exporter.export(result)
                return PlainTextResponse(content=srt_content)

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/detect/ad-breaks")
    async def detect_ad_breaks(
        file: UploadFile = File(...),
        num_breaks: int = Query(4),
        min_duration: float = Query(0.5),
        method: Literal["ffmpeg", "opencv", "combined"] = Query("ffmpeg"),
    ):
        """Find optimal ad break points."""
        suffix = Path(file.filename).suffix if file.filename else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            break_points = detector.detect_ad_breaks(
                tmp_path,
                num_breaks=num_breaks,
                min_black_duration=min_duration,
                method=method,
            )

            return {
                "file": file.filename,
                "requested_breaks": num_breaks,
                "found_breaks": len(break_points),
                "break_points": [
                    {"index": i + 1, "position": round(pos, 3)}
                    for i, pos in enumerate(break_points)
                ],
            }

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        finally:
            tmp_path.unlink(missing_ok=True)

    return app


app = create_app()
