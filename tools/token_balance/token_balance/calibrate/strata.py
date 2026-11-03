"""Stratum assignment for samples based on media properties."""

from __future__ import annotations

from typing import List

from ..config import SamplingConfig, STRATA_KEYS
from ..errors import ConfigError
from ..models import Sample


def res_bucket(sample: Sample) -> str:
    """Resolution bucket from max long side across images+videos."""
    all_media = list(sample.images) + list(sample.videos)
    if not all_media:
        return "none"
    for m in all_media:
        if m.width is None or m.height is None:
            return "unknown"
    max_long = max(max(m.width, m.height) for m in all_media)
    if max_long <= 256:
        return "<=256"
    if max_long <= 512:
        return "<=512"
    if max_long <= 1024:
        return "<=1024"
    if max_long <= 2048:
        return "<=2048"
    return ">2048"


def frame_bucket(sample: Sample) -> str:
    """Frame bucket from max frames across videos."""
    if not sample.videos:
        return "none"
    for v in sample.videos:
        if v.frames is None:
            return "unknown"
    max_frames = max(v.frames for v in sample.videos)
    if max_frames <= 8:
        return "<=8"
    if max_frames <= 32:
        return "<=32"
    return ">32"


def assign_stratum(sample: Sample, sampling_cfg: SamplingConfig) -> str:
    """Join enabled stratum keys in configured order as 'key=value|...'."""
    parts: List[str] = []
    for key in sampling_cfg.strata:
        if key not in STRATA_KEYS:
            raise ConfigError(f"unknown stratum key: {key!r}")
        if key == "dataset":
            val = sample.dataset
        elif key == "modality":
            val = sample.modality
        elif key == "res_bucket":
            val = res_bucket(sample)
        elif key == "frame_bucket":
            val = frame_bucket(sample)
        else:
            raise ConfigError(f"unknown stratum key: {key!r}")
        parts.append(f"{key}={val}")
    return "|".join(parts)
