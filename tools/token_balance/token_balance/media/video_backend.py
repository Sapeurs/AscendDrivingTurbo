"""Video metadata backend using av or decord (lazy import)."""

from __future__ import annotations

from typing import Dict

from ..errors import MediaFatalError


def video_meta(path: str) -> Dict[str, int]:
    try:
        return _video_meta_av(path)
    except ImportError:
        pass
    except Exception:
        pass

    try:
        return _video_meta_decord(path)
    except ImportError:
        pass
    except Exception:
        pass

    raise MediaFatalError("no video backend available: install av or decord")


def _video_meta_av(path: str) -> Dict[str, int]:
    import av
    container = av.open(path)
    try:
        vs = container.streams.video[0]
        w = vs.codec_context.width
        h = vs.codec_context.height
        frames = vs.frames or 0
        if frames <= 0 and container.duration and vs.average_rate:
            frames = int(float(container.duration * vs.average_rate) / 1_000_000)
        return {"width": w, "height": h, "frames": max(frames, 0)}
    finally:
        container.close()


def _video_meta_decord(path: str) -> Dict[str, int]:
    import decord
    vr = decord.VideoReader(path)
    try:
        w = vr.width
        h = vr.height
        frames = len(vr)
        return {"width": w, "height": h, "frames": frames}
    finally:
        del vr
