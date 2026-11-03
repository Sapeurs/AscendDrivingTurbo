"""Core data models shared by every layer of token_balance.

These dataclasses are the stable contract between the data/media, estimate,
calibrate, balance and verify layers.  Plain python only: no pandas objects
leak across layer boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MediaItem:
    """One image or video reference attached to a sample.

    ``width`` / ``height`` are the *runtime* resolution (post metadata lookup,
    pre-resize).  ``frames`` is the number of frames for videos.  ``raw`` keeps
    the original record so custom loaders can use extra fields.
    """

    kind: str  # "image" | "video"
    path: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frames: Optional[int] = None
    raw: Any = None


@dataclass
class Sample:
    """A single training sample with media references (not decoded)."""

    sample_id: str
    index: int
    modality: str  # text | image | video | image_video
    text: str = ""
    token_count: Optional[int] = None
    images: List[MediaItem] = field(default_factory=list)
    videos: List[MediaItem] = field(default_factory=list)
    dataset: str = "default"
    is_bad: bool = False
    error: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_media(self) -> bool:
        return bool(self.images or self.videos)


@dataclass
class EstimateRecord:
    """Per-sample token cost estimate."""

    sample_id: str
    index: int
    modality: str
    stratum: str
    dataset: str = "default"
    tokens_proxy: int = 0
    tokens_real: Optional[float] = None
    tokens_calibrated: Optional[float] = None
    text_tokens: int = 0
    image_tokens: int = 0
    video_tokens: int = 0
    is_bad: bool = False
    error: str = ""

    @property
    def cost(self) -> float:
        """Cost used for balancing: calibrated value when available."""
        if self.tokens_calibrated is not None:
            return float(self.tokens_calibrated)
        return float(self.tokens_proxy)


@dataclass
class PlanRow:
    """Placement of one sample into a (dp_rank, accum_step) micro-batch slot."""

    sample_id: str
    dp_rank: int
    accum_step: int
    slot: int
    tokens: float = 0.0


@dataclass
class BalancePlan:
    """A complete, verifiable allocation plan."""

    world_size: int
    accum_steps: int
    mode: str = "offline"
    rows: List[PlanRow] = field(default_factory=list)

    @property
    def num_slots(self) -> int:
        return self.world_size * self.accum_steps


@dataclass
class DiagnoseItem:
    """One diagnosed issue attached to a sample (or the dataset)."""

    sample_id: Optional[str]
    category: str  # missing_field | missing_resolution | media_error | format_error | ...
    detail: str


__all__ = [
    "MediaItem",
    "Sample",
    "EstimateRecord",
    "PlanRow",
    "BalancePlan",
    "DiagnoseItem",
]