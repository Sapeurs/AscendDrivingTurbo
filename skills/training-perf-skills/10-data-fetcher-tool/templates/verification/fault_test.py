"""Fault-injection tests: resampling and the error-budget fuse."""
from __future__ import annotations

import argparse
import random
import tempfile

from data_fetcher import data_fetcher_creator
from data_fetcher.config import load_config

from drive_demo.config import edge_section, repo_path, section
from drive_demo.data.edge_dataset import EdgeDataset
from drive_demo.data.index_store import read_ann
from drive_demo.metrics import write_json
from drive_demo.train import ensure_ann


def run_resample(args) -> dict:
    cfg = section(edge_section())
    cfg["data_fetcher_config"] = str(repo_path(cfg["data_fetcher_config"]))
    ann = ensure_ann(cfg)
    fault = {"fail_rate": args.fail_rate, "delay_ms": args.delay_ms}
    with tempfile.TemporaryDirectory() as tmp:
        ds = EdgeDataset(
            cfg,
            str(ann),
            cfg["cache_dir"],
            tmp,
            prefetch=False,
            fault=fault,
            max_resample=6,
        )
        crashed = False
        exceptions = []
        rng = random.Random(args.seed)
        for _ in range(args.samples):
            try:
                ds[rng.randrange(len(ds))]
            except Exception as exc:  # should not happen with a small fail rate
                crashed = True
                exceptions.append(f"{type(exc).__name__}: {exc}")
                break
        report = {
            "mode": "resample",
            "fail_rate": args.fail_rate,
            "samples": ds._samples,
            "skips": ds._skips,
            "skip_ratio": round(ds._skips / max(ds._samples, 1), 4),
            "errors": ds._errors,
            "crashed": crashed,
            "exceptions": exceptions[:3],
            "passed": (not crashed) and 0.015 <= (ds._skips / max(ds._samples, 1)) <= 0.30,
        }
        ds.close()
    return report


def run_fuse(args) -> dict:
    cfg = load_config(str(repo_path("configs/data_fetcher.yaml")), "LOCAL")
    cfg["FUSE_MIN_SAMPLES"] = args.fuse_min_samples
    ann = read_ann(repo_path("data/packs/ann.json"))
    frames = []
    for dat in ann["dats"]:
        for frame in dat["frames"]:
            frames.append((dat["dat_name"], str(frame["ts"]), dat["pack_key"]))

    fetcher = data_fetcher_creator(
        str(repo_path("configs/data_fetcher.yaml")),
        "LOCAL",
        "pack",
        fault={"fail_rate": args.fail_rate},
    )
    # The factory re-reads the config, so force the test-only fuse floor here.
    fetcher.fuse_min_samples = args.fuse_min_samples

    fused = False
    message = ""
    attempts = 0
    raw_errors = 0
    try:
        for i in range(args.max_attempts):
            dat_name, ts, pack_key = frames[i % len(frames)]
            attempts += 1
            try:
                fetcher.fetch_frame_data(dat_name, ts, [(pack_key, ["label"])])
            except RuntimeError as exc:
                fused = True
                message = str(exc)
                break
            except OSError:
                raw_errors += 1
    finally:
        report = {
            "mode": "fuse",
            "fail_rate": args.fail_rate,
            "attempts": attempts,
            "raw_errors": raw_errors,
            "error_count": fetcher.error_count,
            "error_ratio": round(fetcher.error_ratio, 4),
            "fused": fused,
            "fuse_error_threshold": fetcher.error_threshold,
            "fuse_min_samples": fetcher.fuse_min_samples,
            "message": message,
            "passed": fused and "error rate" in message.lower(),
        }
        fetcher.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["resample", "fuse"], required=True)
    parser.add_argument("--fail-rate", type=float, default=None)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--max-attempts", type=int, default=1600)
    parser.add_argument("--fuse-min-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.fail_rate is None:
        args.fail_rate = 0.012 if args.mode == "resample" else 0.12
    report = run_resample(args) if args.mode == "resample" else run_fuse(args)
    out = args.out or f"reports/fault_{args.mode}.json"
    write_json(repo_path(out), report)
    print(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
