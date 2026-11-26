"""Measure per-sample fetched bytes for label-only and training columns.

This is the direct evidence for column pruning: a fetch of three cameras is
cheaper than a full frame, and a label-only pass is an order of magnitude
cheaper still.
"""
from __future__ import annotations

import argparse
import json

from data_fetcher import data_fetcher_creator

from drive_demo.config import edge_section, repo_path, section
from drive_demo.metrics import write_json


def _records(limit: int):
    ann = json.loads(open(repo_path("data/packs/ann.json"), encoding="utf-8").read())
    out = []
    for dat in ann["dats"]:
        for frame in dat["frames"]:
            out.append((dat["dat_name"], str(frame["ts"]), dat["pack_key"]))
    return out[:limit]


def measure(columns, records, cfg):
    fetcher = data_fetcher_creator(cfg["data_fetcher_config"], cfg["cloud_identifier"], "pack")
    total = 0
    try:
        for dat_name, ts, pack_key in records:
            payload = fetcher.fetch_frame_data(dat_name, ts, [(pack_key, columns)])[0]
            total += sum(len(v) for v in payload.values())
        stats = fetcher.stats()
    finally:
        fetcher.close()
    return total, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--out", default="reports/columns.json")
    args = parser.parse_args()

    cfg = section(edge_section())
    cfg["data_fetcher_config"] = str(repo_path(cfg["data_fetcher_config"]))
    manifest = json.loads(repo_path("data/packs/manifest.json").read_text(encoding="utf-8"))
    records = _records(args.samples)

    label_total, label_stats = measure(["label"], records, cfg)
    train_columns = cfg["camera_columns"] + ["label"]
    train_total, train_stats = measure(train_columns, records, cfg)

    full = manifest["avg_frame_bytes"]["full"]
    report = {
        "backend": cfg["cloud_identifier"],
        "samples": len(records),
        "avg_full_frame_bytes": full,
        "label_only": {
            "bytes_per_sample": round(label_total / max(len(records), 1), 1),
            "ratio": round(label_total / max(len(records), 1) / max(full, 1), 4),
            "source_ratios": label_stats.get("source_ratios", {}),
        },
        "train_columns": {
            "columns": train_columns,
            "bytes_per_sample": round(train_total / max(len(records), 1), 1),
            "ratio": round(train_total / max(len(records), 1) / max(full, 1), 4),
            "source_ratios": train_stats.get("source_ratios", {}),
        },
        "passed": (label_total / max(len(records), 1) / max(full, 1)) <= 0.10
        and (train_total / max(len(records), 1) / max(full, 1)) <= 0.60,
    }
    write_json(repo_path(args.out), report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
