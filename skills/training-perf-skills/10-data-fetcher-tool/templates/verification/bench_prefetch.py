"""Measure prefetch benefit (with vs. without) on the configured backend."""
from __future__ import annotations

import argparse

from data_fetcher import data_fetcher_creator

from drive_demo.config import edge_section, repo_path, section
from drive_demo.metrics import summarize_latencies, write_json


def _frames(ann_path: str, limit: int):
    import json

    ann = json.loads(open(ann_path, encoding="utf-8").read())
    out = []
    for dat in ann["dats"]:
        for frame in dat["frames"]:
            out.append((dat["dat_name"], str(frame["ts"]), dat["pack_key"]))
    return out[:limit]


def run(prefetch: bool, frames, cfg, columns):
    fetcher = data_fetcher_creator(cfg["data_fetcher_config"], cfg["cloud_identifier"], "pack")
    times = []
    try:
        for i, (dat_name, ts, pack_key) in enumerate(frames):
            if prefetch and i + 1 < len(frames):
                nxt = frames[i + 1]
                fetcher.prefetch_frames(
                    [{"dat_name": nxt[0], "time_stamp": nxt[1], "lance_infos": [(nxt[2], columns)]}]
                )
            import time

            start = time.perf_counter()
            fetcher.fetch_frame_data(dat_name, ts, [(pack_key, columns)])
            times.append((time.perf_counter() - start) * 1000.0)
        fetcher.flush_prefetch()
        stats = fetcher.stats()
    finally:
        fetcher.close()
    return times, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--out", default="reports/prefetch.json")
    args = parser.parse_args()

    cfg = section(edge_section())
    cfg["data_fetcher_config"] = str(repo_path(cfg["data_fetcher_config"]))
    columns = cfg["camera_columns"] + [cfg["label_column"]]
    frames = _frames(str(repo_path("data/packs/ann.json")), args.frames)

    cold, cold_stats = run(False, frames, cfg, columns)
    warm, warm_stats = run(True, frames, cfg, columns)
    # Drop warm-up samples: the first fetch of a pack also loads its index and is
    # not representative of steady-state latency.
    cold, warm = cold[3:], warm[3:]
    cold_s, warm_s = summarize_latencies(cold), summarize_latencies(warm)
    improvement = (cold_s["p50"] - warm_s["p50"]) / max(cold_s["p50"], 1e-6)
    report = {
        "backend": cfg["cloud_identifier"],
        "frames": len(frames),
        "columns": columns,
        "without_prefetch": cold_s,
        "with_prefetch": warm_s,
        "p50_improvement": round(improvement, 4),
        "p95_improvement": round((cold_s["p95"] - warm_s["p95"]) / max(cold_s["p95"], 1e-6), 4),
        "cache_hits_with_prefetch": warm_stats.get("cache_hits", 0),
        "prefetch_issued": warm_stats.get("prefetch_issued", 0),
        "passed": improvement >= 0.05,
    }
    write_json(repo_path(args.out), report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
