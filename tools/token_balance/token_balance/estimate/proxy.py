"""Qwen-VL visual token proxy estimator.

Offline token-cost estimation for Qwen-VL family models.
All math is CPU-only; the ``device`` config field is accepted and ignored.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from ..config import ProxyConfig
from ..models import EstimateRecord, MediaItem, Sample
from ..registry import Registry


def pre_resize(
    width: int, height: int, cap: Optional[int], min_side: int
) -> Tuple[int, int]:
    """Apply cap then min_side while preserving aspect ratio."""
    w, h = float(width), float(height)
    if cap is not None and max(w, h) > cap:
        scale = cap / max(w, h)
        w = max(1.0, round(w * scale))
        h = max(1.0, round(h * scale))
    if min(w, h) < min_side:
        scale = min_side / min(w, h)
        w = max(1.0, round(w * scale))
        h = max(1.0, round(h * scale))
    return (int(w), int(h))


def smart_resize(
    width: int,
    height: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> Tuple[int, int]:
    """Round to factor multiples and fit within pixel bounds (float64 math)."""
    w = float(width)
    h = float(height)
    f = float(factor)

    if w <= 0 or h <= 0:
        raise ValueError(f"non-positive dimensions: {width}x{height}")

    w = max(f, math.floor(w / f + 0.5) * f)
    h = max(f, math.floor(h / f + 0.5) * f)

    area = h * w
    if area > max_pixels:
        beta = math.sqrt(area / float(max_pixels))
        h = math.floor(h / beta / f) * f
        w = math.floor(w / beta / f) * f
    elif area < min_pixels:
        beta = math.sqrt(float(min_pixels) / area)
        h = math.ceil(h * beta / f) * f
        w = math.ceil(w * beta / f) * f

    h = max(f, h)
    w = max(f, w)

    lo = min(h, w)
    hi = max(h, w)
    if lo > 0 and hi / lo > 200:
        raise ValueError(
            f"aspect ratio {hi / lo:.2f} exceeds 200 ({int(hi)}x{int(lo)})"
        )

    return (int(h), int(w))


def count_cjk(text: str) -> int:
    """Count characters in Unicode CJK Unified Ideographs block U+4E00..U+9FFF."""
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def estimate_text_tokens(text: str, token_count: Optional[int] = None) -> int:
    """Estimate text tokens; use *token_count* when it is a positive int."""
    if isinstance(token_count, int) and token_count > 0:
        return token_count
    n = len(text)
    cjk = count_cjk(text)
    non_cjk = n - cjk
    return int(math.ceil(cjk + non_cjk / 4.0))


def _round_half_up_to_factor(val: float, factor: float) -> float:
    return max(factor, math.floor(val / factor + 0.5) * factor)


class QwenProxyEstimator:
    """Proxy estimator for the Qwen-VL model family."""

    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg

    def estimate(self, sample: Sample) -> Dict[str, Any]:
        cfg = self.cfg
        text_tok = estimate_text_tokens(sample.text, sample.token_count)

        img_tok = 0
        vid_tok = 0
        is_bad = False
        errors: List[str] = []

        for item in sample.images:
            try:
                t = self._image_tokens(item)
            except Exception as exc:
                t = cfg.default_image_tokens
                is_bad = True
                errors.append(f"image {item.path or '?'}: {exc}")
            img_tok += t

        for item in sample.videos:
            try:
                t = self._video_tokens(item)
            except Exception as exc:
                t = cfg.default_image_tokens
                is_bad = True
                errors.append(f"video {item.path or '?'}: {exc}")
            vid_tok += t

        total = text_tok + img_tok + vid_tok
        return {
            "text_tokens": text_tok,
            "image_tokens": img_tok,
            "video_tokens": vid_tok,
            "tokens_proxy": total,
            "is_bad": is_bad,
            "error": "; ".join(errors),
        }

    def _image_tokens(self, item: MediaItem) -> int:
        cfg = self.cfg
        if item.width is None or item.height is None:
            return max(cfg.default_image_tokens, cfg.min_media_tokens)
        w, h = pre_resize(item.width, item.height, cfg.image_resolution_cap, cfg.min_side)
        rh, rw = smart_resize(w, h, cfg.factor, cfg.min_pixels, cfg.max_pixels)
        tokens = (rw // cfg.factor) * (rh // cfg.factor)
        return max(tokens, cfg.min_media_tokens)

    def _video_tokens(self, item: MediaItem) -> int:
        cfg = self.cfg
        if item.width is None or item.height is None:
            frame_tok = cfg.default_image_tokens
        else:
            w, h = pre_resize(item.width, item.height, cfg.image_resolution_cap, cfg.min_side)
            rh, rw = smart_resize(w, h, cfg.factor, cfg.min_pixels, cfg.max_pixels)
            frame_tok = (rw // cfg.factor) * (rh // cfg.factor)
        frames = item.frames if (item.frames is not None and item.frames > 0) else cfg.default_video_frames
        tps = cfg.temporal_patch_size
        temporal = int(math.ceil(frames / tps))
        tokens = frame_tok * temporal
        return max(tokens, cfg.min_media_tokens)


PROXY_ESTIMATORS: Registry = Registry("proxy_estimator")
PROXY_ESTIMATORS.add("qwen", QwenProxyEstimator)


def get_estimator(cfg: ProxyConfig) -> Any:
    """Resolve *cfg.estimator* and return an object with ``.estimate(sample)``."""
    resolved = PROXY_ESTIMATORS.resolve(cfg.estimator)
    if isinstance(resolved, type):
        return resolved(cfg)
    if callable(resolved):
        return resolved(cfg)
    return resolved


def estimate_sample(sample: Sample, cfg: ProxyConfig, stratum: str = "") -> EstimateRecord:
    """Produce an :class:`EstimateRecord` for *sample*."""
    estimator = get_estimator(cfg)
    result = estimator.estimate(sample)
    is_bad = bool(result["is_bad"] or sample.is_bad)
    errors = [msg for msg in (result["error"], sample.error) if msg]
    return EstimateRecord(
        sample_id=sample.sample_id,
        index=sample.index,
        modality=sample.modality,
        stratum=stratum,
        dataset=sample.dataset,
        tokens_proxy=result["tokens_proxy"],
        text_tokens=result["text_tokens"],
        image_tokens=result["image_tokens"],
        video_tokens=result["video_tokens"],
        is_bad=is_bad,
        error="; ".join(errors),
    )


__all__ = [
    "pre_resize",
    "smart_resize",
    "count_cjk",
    "estimate_text_tokens",
    "QwenProxyEstimator",
    "PROXY_ESTIMATORS",
    "get_estimator",
    "estimate_sample",
]
