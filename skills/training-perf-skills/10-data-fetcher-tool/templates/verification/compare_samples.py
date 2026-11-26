"""Compare local raw samples and edge-fetched samples for exact equality."""
from __future__ import annotations

import argparse
import tempfile

import torch

from drive_demo.config import edge_section, repo_path, section
from drive_demo.data.edge_dataset import EdgeDataset
from drive_demo.data.raw_dataset import RawDataset
from drive_demo.metrics import write_json
from drive_demo.train import ensure_ann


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
