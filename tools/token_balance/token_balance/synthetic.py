"""Synthetic dataset generator for testing token_balance pipeline.

Ground-truth true-cost model (independent of production proxy):

    tokens_real = base_text_tokens + sum(image_tokens_per_item) + sum(video_tokens_per_item)

    base_text_tokens = max(1, len(text) * text_char_multiplier * (1 + noise))

    image_tokens = (w * h) / (patch_size^2) * image_multiplier * (1 + noise)
    video_tokens = image_tokens_per_frame * frames * video_multiplier * (1 + noise)

    Modality-dependent multipliers:
        text:  text_char_multiplier = 0.5
        image: image_multiplier = 1.2
        video: video_multiplier = 0.8

    Resolution-dependent correction:
        tiny (< 128x128): 0.5
        small (< 512x512): 0.8
        medium (< 1280x1280): 1.0
        large (< 2560x2560): 1.2
        extreme (>= 2560x2560): 1.5

    noise ~ Uniform(-0.05, 0.05), float64 arithmetic, round to int, min 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_RESOLUTIONS = [
    (224, 224), (512, 384), (1024, 768), (1920, 1080),
    (3840, 2160), (64, 64), (8000, 6000),
]
_FRAMES_OPTIONS = [1, 4, 8, 16, 32]

_TEXT_CHAR_MULTIPLIER = 0.5
_IMAGE_MULTIPLIER = 1.2
_VIDEO_MULTIPLIER = 0.8
_PATCH_SIZE = 16
_MAX_PIXELS = 12_845_056


def _res_correction(w: int, h: int) -> float:
    mx = max(w, h)
    if mx < 128:
        return 0.5
    if mx < 512:
        return 0.8
    if mx < 1280:
        return 1.0
    if mx < 2560:
        return 1.2
    return 1.5


def _true_tokens_text(text: str, rng: np.random.Generator) -> int:
    base = len(text) * _TEXT_CHAR_MULTIPLIER
    noise = 1.0 + rng.uniform(-0.05, 0.05)
    return max(1, int(np.float64(base * noise)))


def _cap_pixels(w: int, h: int) -> float:
    pixels = float(w) * float(h)
    if pixels > _MAX_PIXELS:
        return float(_MAX_PIXELS)
    return pixels


def _true_tokens_image(w: int, h: int, rng: np.random.Generator) -> int:
    base = (_cap_pixels(w, h) / (_PATCH_SIZE ** 2)) * _IMAGE_MULTIPLIER
    base *= _res_correction(w, h)
    noise = 1.0 + rng.uniform(-0.05, 0.05)
    return max(1, int(np.float64(base * noise)))


def _true_tokens_video(w: int, h: int, frames: int, rng: np.random.Generator) -> int:
    per_frame = _cap_pixels(w, h) / (_PATCH_SIZE ** 2) * _VIDEO_MULTIPLIER
    per_frame *= _res_correction(w, h)
    noise = 1.0 + rng.uniform(-0.05, 0.05)
    return max(1, int(np.float64(per_frame * frames * noise)))


def _gen_cjk_text(rng: np.random.Generator, min_len: int = 5, max_len: int = 200) -> str:
    length = rng.integers(min_len, max_len + 1)
    chars = []
    for _ in range(length):
        if rng.random() < 0.5:
            code = int(rng.integers(0x4E00, 0x9FFF + 1))
            chars.append(chr(code))
        else:
            code = int(rng.integers(ord("a"), ord("z") + 1))
            chars.append(chr(code))
            if rng.random() < 0.15:
                chars.append(" ")
    return "".join(chars)


def make_row(rng: np.random.Generator, index: int) -> Dict[str, Any]:
    modality_roll = rng.random()
    if modality_roll < 0.40:
        modality = "text"
    elif modality_roll < 0.70:
        modality = "image"
    elif modality_roll < 0.90:
        modality = "video"
    else:
        modality = "image_video"

    text = _gen_cjk_text(rng)
    row: Dict[str, Any] = {"id": f"sample_{index:06d}", "text": text, "index": index}

    text_tokens_true = _true_tokens_text(text, rng)
    tokens_real = text_tokens_true

    if modality in ("image", "image_video"):
        n_images = 1 if modality == "image" else rng.integers(1, 3)
        images = []
        for _ in range(n_images):
            omit_res = rng.random() < 0.05
            res = _RESOLUTIONS[int(rng.integers(0, len(_RESOLUTIONS)))]
            img: Dict[str, Any] = {"path": f"images/img_{index:06d}_{len(images)}.png"}
            if not omit_res:
                img["resolution"] = [res[0], res[1]]
            images.append(img)
            if not omit_res:
                tokens_real += _true_tokens_image(res[0], res[1], rng)
            else:
                tokens_real += _true_tokens_image(224, 224, rng)
        row["images"] = images

    if modality in ("video", "image_video"):
        n_videos = 1
        videos = []
        for _ in range(n_videos):
            omit_res = rng.random() < 0.05
            omit_frames = rng.random() < 0.05
            res = _RESOLUTIONS[int(rng.integers(0, len(_RESOLUTIONS)))]
            frames = int(_FRAMES_OPTIONS[int(rng.integers(0, len(_FRAMES_OPTIONS)))])
            vid: Dict[str, Any] = {"path": f"videos/vid_{index:06d}_{len(videos)}.mp4"}
            if not omit_res:
                vid["resolution"] = [res[0], res[1]]
            if not omit_frames:
                vid["frames"] = frames
            videos.append(vid)
            w = res[0] if not omit_res else 224
            h = res[1] if not omit_res else 224
            f = frames if not omit_frames else 8
            tokens_real += _true_tokens_video(w, h, f, rng)
        row["videos"] = videos

    tokens_real = max(1, int(tokens_real))
    row["_tokens_real"] = tokens_real

    if rng.random() < 0.30:
        row["token_count"] = max(1, int(text_tokens_true * rng.uniform(0.7, 1.3)))

    return row


def generate_dataset(
    out_dir: str,
    num_samples: int = 5000,
    seed: int = 0,
    with_truth: bool = True,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    samples_path = out / "samples.jsonl"
    truth_path = out / "truth.jsonl"
    meta_path = out / "meta.json"

    modality_counts: Dict[str, int] = {}
    total_tokens_real = 0

    with open(samples_path, "w", encoding="utf-8") as sf, \
         open(truth_path, "w", encoding="utf-8") as tf:
        for i in range(num_samples):
            row = make_row(rng, i)
            tokens_real = row.pop("_tokens_real")

            mod = "text"
            if row.get("images") and row.get("videos"):
                mod = "image_video"
            elif row.get("images"):
                mod = "image"
            elif row.get("videos"):
                mod = "video"
            modality_counts[mod] = modality_counts.get(mod, 0) + 1
            total_tokens_real += tokens_real

            if with_truth:
                row["tokens_real"] = tokens_real
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
            if with_truth:
                tf.write(json.dumps({"id": row["id"], "tokens_real": tokens_real}) + "\n")

    meta = {
        "num_samples": num_samples,
        "seed": seed,
        "with_truth": with_truth,
        "modality_counts": modality_counts,
        "total_tokens_real": total_tokens_real,
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    return meta


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic dataset")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-truth", action="store_true")
    args = parser.parse_args(argv)
    meta = generate_dataset(
        args.out,
        num_samples=args.num_samples,
        seed=args.seed,
        with_truth=not args.no_truth,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
