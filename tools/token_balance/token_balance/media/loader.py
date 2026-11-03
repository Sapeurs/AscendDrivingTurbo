"""Media loader: probe metadata for MediaItems without loading pixel data."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ..config import MediaConfig
from ..errors import MediaFatalError
from ..models import MediaItem, Sample
from ..registry import is_custom, load_object
from .image_backend import image_size
from .video_backend import video_meta


def _resolve_path(item: MediaItem, media_cfg: MediaConfig) -> Optional[str]:
    if item.path is None:
        return None
    p = Path(item.path)
    if p.is_absolute():
        return str(p)
    root = media_cfg.root
    if root:
        return str(Path(root) / p)
    return str(p)


def probe_item(
    item: MediaItem,
    media_cfg: MediaConfig,
    strict: bool = False,
) -> Tuple[MediaItem, Optional[str]]:
    if is_custom(media_cfg.loader):
        fn = load_object(media_cfg.loader)
        try:
            result = fn(item, media_cfg)
        except Exception as exc:
            if strict:
                raise MediaFatalError(f"custom loader error: {exc}") from exc
            return item, str(exc)
        if isinstance(result, MediaItem):
            return result, None
        if isinstance(result, dict):
            if "width" in result and item.width is None:
                item.width = int(result["width"])
            if "height" in result and item.height is None:
                item.height = int(result["height"])
            if "frames" in result and item.frames is None:
                item.frames = int(result["frames"])
            if "path" in result and item.path is None:
                item.path = result["path"]
        return item, None

    needs_img = item.width is None or item.height is None
    needs_vid = item.kind == "video" and item.frames is None

    if not needs_img and not needs_vid:
        return item, None

    resolved = _resolve_path(item, media_cfg)
    if resolved is None:
        msg = "no path for media item"
        if strict:
            raise MediaFatalError(msg)
        return item, msg

    try:
        if item.kind == "image" and needs_img:
            w, h = image_size(resolved)
            item.width = w
            item.height = h
        elif item.kind == "video":
            meta = video_meta(resolved)
            if needs_img and item.width is None:
                item.width = meta.get("width")
            if needs_img and item.height is None:
                item.height = meta.get("height")
            if needs_vid and item.frames is None:
                item.frames = meta.get("frames")
    except MediaFatalError:
        if strict:
            raise
        return item, f"failed to probe {resolved}"
    except Exception as exc:
        msg = f"probe error {resolved}: {exc}"
        if strict:
            raise MediaFatalError(msg) from exc
        return item, msg

    return item, None


def probe_sample(
    sample: Sample,
    media_cfg: MediaConfig,
    strict: bool = False,
) -> List[str]:
    errors: List[str] = []
    for idx, item in enumerate(sample.images):
        updated, err = probe_item(item, media_cfg, strict=strict)
        sample.images[idx] = updated
        if err:
            errors.append(err)
    for idx, item in enumerate(sample.videos):
        updated, err = probe_item(item, media_cfg, strict=strict)
        sample.videos[idx] = updated
        if err:
            errors.append(err)
    if errors:
        sample.is_bad = True
        sample.error = "; ".join(errors)
    return errors


def probe_samples(
    samples: List[Sample],
    media_cfg: MediaConfig,
    strict: bool = False,
) -> int:
    failures = 0
    for s in samples:
        errs = probe_sample(s, media_cfg, strict=strict)
        if errs:
            failures += 1
    return failures
