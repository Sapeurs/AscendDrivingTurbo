#!/usr/bin/env python3
"""Evaluate LPT balancing quality across a (world_size, accum_steps) grid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from token_balance.balance.baseline import random_plan
from token_balance.balance.lpt import allocate, allocate_streaming
from token_balance.balance.stats import plan_stats
from token_balance.calibrate.calibration import apply_calibration, load_calibration
from token_balance.cli import estimate_records
from token_balance.config import config_from_dict


WORLD_SIZES = (1, 2, 8, 64)
ACCUM_STEPS = (1, 2)


def build_config(dataset: Path, world_size: int, accum_steps: int, seed: int):
    payload = {
        "data": {
            "path": str(dataset),
            "format": "jsonl",
            "schema": {
                "real_tokens_field": "tokens_real",
            },
        },
        "balance": {
            "world_size": world_size,
            "accum_steps": accum_steps,
            "seed": seed,
            "mode": "offline",
            "baseline_random_plans": 3,
        },
    }
    return config_from_dict(payload)


def render(rows: List[dict]) -> str:
    lines = [
        "# LPT balance quality grid",
        "",
        "| world_size | accum_steps | mode | CoV | max/mean | random CoV | CoV reduction |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['world_size']} | {row['accum_steps']} | {row['mode']} | "
            f"{row['cov']:.4f} | {row['max_mean_ratio']:.4f} | "
            f"{row['random_cov']:.4f} | {row['cov_reduction']:.2%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration", default=None)
    args = parser.parse_args(argv)

    dataset = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    records = None
    for world_size in WORLD_SIZES:
        for accum_steps in ACCUM_STEPS:
            cfg = build_config(dataset, world_size, accum_steps, args.seed)
            if records is None:
                records = estimate_records(cfg)
                if args.calibration:
                    records = apply_calibration(
                        records, load_calibration(args.calibration)
                    )
            offline = allocate(records, world_size, accum_steps)
            streaming = allocate_streaming(records, world_size, accum_steps)
            baseline = random_plan(records, world_size, accum_steps, args.seed)
            random_cov = plan_stats(baseline)["cov"]
            for mode, plan in (("offline", offline), ("streaming", streaming)):
                stats = plan_stats(plan)
                reduction = (
                    0.0 if random_cov == 0 else 1.0 - stats["cov"] / random_cov
                )
                rows.append(
                    {
                        "world_size": world_size,
                        "accum_steps": accum_steps,
                        "mode": mode,
                        "cov": stats["cov"],
                        "max_mean_ratio": stats["max_mean_ratio"],
                        "random_cov": random_cov,
                        "cov_reduction": reduction,
                    }
                )

    report = render(rows)
    (out / "balance_grid.md").write_text(report, encoding="utf-8")
    (out / "balance_grid.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())