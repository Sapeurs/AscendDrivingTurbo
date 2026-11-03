"""Image metadata backend using PIL."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from ..errors import MediaFatalError


def image_size(path: str) -> Tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise MediaFatalError(f"PIL not available: {exc}") from exc
    try:
        with Image.open(path) as img:
            return img.size
    except Exception as exc:
        raise MediaFatalError(f"cannot read image {path}: {exc}") from exc
