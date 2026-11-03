"""Schema helpers: field access, resolution/frames parsing, raw->Sample conversion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..config import SchemaConfig
from ..errors import SchemaError
from ..models import MediaItem, Sample

_MEDIA_PATH_KEYS = ("path", "url", "file", "image", "video", "image_path", "video_path")


def get_field(raw: Dict[str, Any], name: str, default: Any = None) -> Any:
    if not isinstance(raw, dict):
        return default
    return raw.get(name, default)


def parse_resolution(value: Any) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            w, h = int(value[0]), int(value[1])
            if w > 0 and h > 0:
                return (w, h)
        except (TypeError, ValueError):
            return None
        return None
    if isinstance(value, dict):
        for wk, hk in (("width", "height"), ("w", "h")):
            if wk in value and hk in value:
                try:
                    w, h = int(value[wk]), int(value[hk])
                    if w > 0 and h > 0:
                        return (w, h)
                except (TypeError, ValueError):
                    return None
        return None
    if isinstance(value, str):
        value = value.strip()
        if "x" in value:
            parts = value.split("x")
            if len(parts) == 2:
                try:
                    w, h = int(parts[0].strip()), int(parts[1].strip())
                    if w > 0 and h > 0:
                        return (w, h)
                except (TypeError, ValueError):
                    return None
        return None
    return None


def parse_frames(media_raw: Dict[str, Any], schema: SchemaConfig) -> Optional[int]:
    if not isinstance(media_raw, dict):
        return None
    val = media_raw.get(schema.frames_key)
    if val is not None:
        try:
            f = int(val)
            if f > 0:
                return f
        except (TypeError, ValueError):
            pass
    val2 = media_raw.get("num_frames")
    if val2 is not None:
        try:
            f = int(val2)
            if f > 0:
                return f
        except (TypeError, ValueError):
            pass
    ts = media_raw.get(schema.timestamps_key)
    if isinstance(ts, (list, tuple)) and len(ts) > 0:
        return len(ts)
    return None


def _extract_media_path(raw: Dict[str, Any]) -> Optional[str]:
    for k in _MEDIA_PATH_KEYS:
        v = raw.get(k)
        if isinstance(v, str) and v:
            return v
    return None


def _build_media_item(raw: Any, kind: str, schema: SchemaConfig) -> MediaItem:
    if isinstance(raw, MediaItem):
        return raw
    if not isinstance(raw, dict):
        path = str(raw) if raw is not None else None
        return MediaItem(kind=kind, path=path, raw=raw)
    path = _extract_media_path(raw)
    res = parse_resolution(raw.get(schema.resolution_key))
    w, h = (res if res is not None else (None, None))
    frames = parse_frames(raw, schema) if kind == "video" else None
    return MediaItem(kind=kind, path=path, width=w, height=h, frames=frames, raw=raw)


def _derive_modality(images: List[MediaItem], videos: List[MediaItem]) -> str:
    has_img = bool(images)
    has_vid = bool(videos)
    if has_img and has_vid:
        return "image_video"
    if has_img:
        return "image"
    if has_vid:
        return "video"
    return "text"


def to_sample(
    raw: Any,
    index: int,
    schema: SchemaConfig,
    dataset_label: str = "default",
    strict: bool = False,
) -> Sample:
    if isinstance(raw, Sample):
        raw.index = index
        return raw
    if not isinstance(raw, dict):
        msg = f"row {index} is not a dict: {type(raw).__name__}"
        if strict:
            raise SchemaError(msg)
        return Sample(
            sample_id=str(index), index=index, modality="text",
            dataset=dataset_label, is_bad=True, error=msg,
        )

    try:
        sid_val = get_field(raw, schema.id_field)
        sample_id = str(sid_val) if sid_val is not None else str(index)

        text_raw = get_field(raw, schema.text_field, "")
        text = text_raw if isinstance(text_raw, str) else str(text_raw) if text_raw is not None else ""

        tc_raw = get_field(raw, schema.token_count_field)
        token_count: Optional[int] = None
        if isinstance(tc_raw, int) and tc_raw > 0:
            token_count = tc_raw

        images_raw = get_field(raw, schema.image_field)
        videos_raw = get_field(raw, schema.video_field)

        images: List[MediaItem] = []
        videos: List[MediaItem] = []

        if isinstance(images_raw, list):
            for item in images_raw:
                images.append(_build_media_item(item, "image", schema))
        elif isinstance(images_raw, dict):
            images.append(_build_media_item(images_raw, "image", schema))

        if isinstance(videos_raw, list):
            for item in videos_raw:
                videos.append(_build_media_item(item, "video", schema))
        elif isinstance(videos_raw, dict):
            videos.append(_build_media_item(videos_raw, "video", schema))

        modality = _derive_modality(images, videos)

        ds = get_field(raw, schema.dataset_field)
        dataset = str(ds) if ds is not None else dataset_label

        extra: Dict[str, Any] = {}
        rt_raw = get_field(raw, schema.real_tokens_field)
        if rt_raw is not None:
            if isinstance(rt_raw, (int, float)) and not isinstance(rt_raw, bool):
                extra["tokens_real"] = rt_raw

        return Sample(
            sample_id=sample_id,
            index=index,
            modality=modality,
            text=text,
            token_count=token_count,
            images=images,
            videos=videos,
            dataset=dataset,
            extra=extra,
        )
    except SchemaError:
        raise
    except Exception as exc:
        msg = f"row {index} malformed: {exc}"
        if strict:
            raise SchemaError(msg) from exc
        return Sample(
            sample_id=str(index), index=index, modality="text",
            dataset=dataset_label, is_bad=True, error=msg,
        )
