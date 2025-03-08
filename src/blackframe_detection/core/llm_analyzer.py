"""LLM-based scene analysis for intelligent ad break placement."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Literal
import base64

from loguru import logger

from .ffmpeg import BlackFrameSegment


@dataclass
class SceneAnalysis:
    """LLM scene analysis result."""

    segment_index: int
    timestamp: float
    before_description: str
    after_description: str
    is_scene_change: bool
    ad_suitability_score: float  # 0-1
    reasoning: str


class LLMSceneAnalyzer:
    """LLM-based scene analysis for intelligent ad placement.

    Uses vision-capable LLMs (GPT-4o, Claude) to analyze frames
    before and after black segments to determine:
    - Whether it's a true scene change
    - Content context (action, dialog, credits, etc.)
    - Suitability for ad insertion

    This enables smarter ad placement that considers content context,
    not just technical markers.
    """

    def __init__(
        self,
        provider: Literal["openai", "anthropic"] = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize LLM analyzer.

        Args:
            provider: LLM provider (openai, anthropic).
            model: Model name (defaults to best vision model).
            api_key: API key (or set via environment).
        """
        self.provider = provider
        self.model = model or self._default_model()
        self.api_key = api_key
        self._client = None

    def _default_model(self) -> str:
        """Get default model for provider."""
        return {
            "openai": "gpt-4o",
            "anthropic": "claude-3-5-sonnet-20241022",
        }.get(self.provider, "gpt-4o")

    def _get_client(self):
        """Get or create LLM client."""
        if self._client is not None:
            return self._client

        if self.provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        elif self.provider == "anthropic":
            from anthropic import Anthropic
            self._client = Anthropic(api_key=self.api_key)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

        return self._client

    def analyze_segments(
        self,
        segments: List[BlackFrameSegment],
        thumbnail_dir: Path,
        max_segments: int = 10,
    ) -> List[SceneAnalysis]:
        """Analyze black segments using LLM vision.

        Args:
            segments: Black frame segments to analyze.
            thumbnail_dir: Directory with before/after thumbnails.
            max_segments: Maximum segments to analyze (for cost control).

        Returns:
            List of scene analyses.
        """
        analyses = []

        # Sort by duration (prioritize longer black segments)
        sorted_segments = sorted(segments, key=lambda s: s.duration, reverse=True)

        for i, segment in enumerate(sorted_segments[:max_segments]):
            before_path = thumbnail_dir / f"segment_{i:03d}_before.jpg"
            after_path = thumbnail_dir / f"segment_{i:03d}_after.jpg"

            if not before_path.exists() or not after_path.exists():
                logger.warning(f"Thumbnails missing for segment {i}")
                continue

            analysis = self._analyze_single(
                segment_index=i,
                timestamp=segment.midpoint,
                before_path=before_path,
                after_path=after_path,
            )

            if analysis:
                analyses.append(analysis)

        return analyses

    def _analyze_single(
        self,
        segment_index: int,
        timestamp: float,
        before_path: Path,
        after_path: Path,
    ) -> Optional[SceneAnalysis]:
        """Analyze a single black segment.

        Args:
            segment_index: Segment index.
            timestamp: Segment timestamp.
            before_path: Path to before thumbnail.
            after_path: Path to after thumbnail.

        Returns:
            Scene analysis or None if failed.
        """
        prompt = """Analyze these two video frames. The first is BEFORE a black segment,
the second is AFTER.

Determine:
1. Brief description of the "before" scene
2. Brief description of the "after" scene
3. Is this a scene/content change? (true/false)
4. How suitable is this point for an ad break? (0.0-1.0)
5. Brief reasoning for your ad suitability score

Consider: Natural content breaks are better for ads. Avoid mid-action, mid-dialog,
or emotionally intense moments. Credits, establishing shots, or topic transitions
are ideal.

Respond in JSON format:
{
    "before_description": "...",
    "after_description": "...",
    "is_scene_change": true/false,
    "ad_suitability_score": 0.0-1.0,
    "reasoning": "..."
}"""

        try:
            if self.provider == "openai":
                return self._analyze_openai(
                    segment_index, timestamp, before_path, after_path, prompt
                )
            else:
                return self._analyze_anthropic(
                    segment_index, timestamp, before_path, after_path, prompt
                )
        except Exception as e:
            logger.error(f"LLM analysis failed for segment {segment_index}: {e}")
            return None

    def _analyze_openai(
        self,
        segment_index: int,
        timestamp: float,
        before_path: Path,
        after_path: Path,
        prompt: str,
    ) -> SceneAnalysis:
        """Analyze using OpenAI GPT-4o."""
        import json

        client = self._get_client()

        # Encode images
        before_b64 = base64.b64encode(before_path.read_bytes()).decode()
        after_b64 = base64.b64encode(after_path.read_bytes()).decode()

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{before_b64}"
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{after_b64}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=500,
        )

        result = json.loads(response.choices[0].message.content)

        return SceneAnalysis(
            segment_index=segment_index,
            timestamp=timestamp,
            before_description=result["before_description"],
            after_description=result["after_description"],
            is_scene_change=result["is_scene_change"],
            ad_suitability_score=result["ad_suitability_score"],
            reasoning=result["reasoning"],
        )

    def _analyze_anthropic(
        self,
        segment_index: int,
        timestamp: float,
        before_path: Path,
        after_path: Path,
        prompt: str,
    ) -> SceneAnalysis:
        """Analyze using Anthropic Claude."""
        import json

        client = self._get_client()

        before_b64 = base64.b64encode(before_path.read_bytes()).decode()
        after_b64 = base64.b64encode(after_path.read_bytes()).decode()

        response = client.messages.create(
            model=self.model,
            max_tokens=500,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": before_b64,
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": after_b64,
                            },
                        },
                    ],
                }
            ],
        )

        result = json.loads(response.content[0].text)

        return SceneAnalysis(
            segment_index=segment_index,
            timestamp=timestamp,
            before_description=result["before_description"],
            after_description=result["after_description"],
            is_scene_change=result["is_scene_change"],
            ad_suitability_score=result["ad_suitability_score"],
            reasoning=result["reasoning"],
        )

    def get_best_ad_breaks(
        self,
        analyses: List[SceneAnalysis],
        count: int = 4,
        min_score: float = 0.6,
    ) -> List[SceneAnalysis]:
        """Get best ad break points based on LLM analysis.

        Args:
            analyses: Scene analyses.
            count: Number of breaks to return.
            min_score: Minimum suitability score.

        Returns:
            Best ad break analyses sorted by position.
        """
        # Filter by minimum score and scene changes
        suitable = [
            a for a in analyses
            if a.ad_suitability_score >= min_score and a.is_scene_change
        ]

        # Sort by score
        suitable.sort(key=lambda a: a.ad_suitability_score, reverse=True)

        # Take top N and sort by timestamp
        top_breaks = suitable[:count]
        top_breaks.sort(key=lambda a: a.timestamp)

        return top_breaks
