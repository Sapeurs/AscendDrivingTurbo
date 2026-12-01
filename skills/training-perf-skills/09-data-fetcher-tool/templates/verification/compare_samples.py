"""Compare local raw samples and edge-fetched samples for exact equality.

Run this file in the same directory as ``edge_dataset.py`` / ``index_store.py``
/ ``train_edge.py`` (i.e. copy the whole ``templates/adapters`` and
``templates/verification`` folders together, or run the scripts in place from
``templates/verification`` with ``PYTHONPATH``/cwd pointing at the project root
that also contains ``data_fetcher``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml
import torch

# Sibling files live in ../adapters in the shipped layout; when ported, copy
# them next to this script (or keep the relative layout).
_ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
if _ADAPTERS.is_dir() and str(_ADAPTERS) not in sys.path:
    sys.path.insert(0, str(_ADAPTERS))

from edge_dataset import EdgeDataset  # noqa: E402
from train_edge import RawDataset, ensure_ann  # noqa: E402

# --- inlined small tools (stdlib + PyYAML only) ------------------------------
REPO_ROOT = Path(os.environ.get("EDGE_REPO_ROOT") or Path.cwd())
SECTION_CONFIG = os.environ.get("EDGE_SECTION_CONFIG", "configs/train.yaml")


def repo_path(rel) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml(path) -> dict:
    p = repo_path(path)
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def section(name: str) -> dict:
    cfg = load_yaml(SECTION_CONFIG)
    if name not in cfg:
        known = ", ".join(sorted(k for k in cfg if k != "BASE")) or "<none>"
        raise KeyError(f"section {name!r} missing from {SECTION_CONFIG}; sections: {known}")
    return dict(cfg[name])


def edge_section() -> str:
    return os.environ.get("EDGE_SECTION", "EDGE")


def write_json(path, obj) -> None:
    p = repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--out", default="reports/compare.json")
    args = parser.parse_args()

    local_cfg = section("LOCAL")
    edge_cfg = section(edge_section())
    edge_cfg["data_fetcher_config"] = str(repo_path(edge_cfg["data_fetcher_config"]))

    ann = ensure_ann(edge_cfg)
    legacy = RawDataset(local_cfg, local_cfg["raw_root"], local_cfg["ann_path"])
    with tempfile.TemporaryDirectory() as tmp:
        edge = EdgeDataset(edge_cfg, str(ann), edge_cfg["cache_dir"], tmp, prefetch=False)
        checked = 0
        images_equal = True
        labels_equal = True
        speed_max_diff = 0.0
        max_abs_diff = 0.0
        for idx in range(min(args.samples, len(legacy), len(edge))):
            left = legacy[idx]
            right = edge[idx]
            diff = (left["images"] - right["images"]).abs().max().item()
            max_abs_diff = max(max_abs_diff, diff)
            images_equal = images_equal and torch.equal(left["images"], right["images"])
            labels_equal = labels_equal and torch.equal(left["label"], right["label"])
            speed_max_diff = max(speed_max_diff, (left["speed"] - right["speed"]).abs().max().item())
            checked += 1
        edge.close()

    report = {
        "samples": checked,
        "images_equal": bool(images_equal),
        "labels_equal": bool(labels_equal),
        "max_abs_diff": round(float(max_abs_diff), 9),
        "speed_max_diff": round(float(speed_max_diff), 9),
        "passed": bool(images_equal and labels_equal and max_abs_diff <= 1e-6),
    }
    write_json(repo_path(args.out), report)
    print(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
