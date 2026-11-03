"""Dataset diagnostics: metadata-only summary without opening media files."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from ..config import Config
from ..models import Sample
from .reader import load_samples


def diagnose_dataset(cfg: Config, samples: Optional[List[Sample]] = None) -> Dict[str, Any]:
    if samples is None:
        samples = load_samples(cfg, strict=False)

    total = len(samples)
    ds_counts: Dict[str, int] = dict(Counter(s.dataset for s in samples))
    mod_counts: Dict[str, int] = dict(Counter(s.modality for s in samples))

    missing_fields: Dict[str, int] = Counter()
    missing_img_res = 0
    missing_vid_res = 0
    unknown_vid_frames = 0
    media_errors = 0
    format_errors = 0
    bad_count = 0
    id_counter: Counter = Counter()

    for s in samples:
        id_counter[s.sample_id] += 1
        if s.is_bad:
            bad_count += 1
            if s.error:
                format_errors += 1
        if not s.text and s.modality == "text":
            missing_fields["text"] += 1
        for img in s.images:
            if img.width is None or img.height is None:
                missing_img_res += 1
            if img.path is None:
                missing_fields["image_path"] += 1
        for vid in s.videos:
            if vid.width is None or vid.height is None:
                missing_vid_res += 1
            if vid.frames is None:
                unknown_vid_frames += 1
            if vid.path is None:
                missing_fields["video_path"] += 1

    dup_ids = {sid: cnt for sid, cnt in id_counter.items() if cnt > 1}

    return {
        "total_samples": total,
        "dataset_counts": ds_counts,
        "modality_counts": mod_counts,
        "missing_fields": dict(missing_fields),
        "missing_image_resolution": missing_img_res,
        "missing_video_resolution": missing_vid_res,
        "unknown_video_frames": unknown_vid_frames,
        "media_errors": media_errors,
        "format_errors": format_errors,
        "bad_samples": bad_count,
        "duplicate_sample_ids": dup_ids,
    }


def render_diagnose_text(diag: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"total_samples: {diag['total_samples']}")
    lines.append(f"bad_samples: {diag['bad_samples']}")
    lines.append(f"format_errors: {diag['format_errors']}")
    lines.append(f"media_errors: {diag['media_errors']}")

    ds = diag["dataset_counts"]
    if ds:
        lines.append(f"datasets: {ds}")

    mod = diag["modality_counts"]
    if mod:
        lines.append(f"modalities: {mod}")

    mf = diag["missing_fields"]
    if mf:
        lines.append(f"missing_fields: {mf}")

    lines.append(f"missing_image_resolution: {diag['missing_image_resolution']}")
    lines.append(f"missing_video_resolution: {diag['missing_video_resolution']}")
    lines.append(f"unknown_video_frames: {diag['unknown_video_frames']}")

    dups = diag["duplicate_sample_ids"]
    if dups:
        lines.append(f"duplicate_sample_ids: {dups}")

    return "\n".join(lines)
