"""Run the full acceptance experiment and emit one artifacts document.

The heavy lifting is delegated to the individual tools so every number in the
report can be reproduced by a single command.  Thresholds live in the skill's
``verify_edge_fetch.py``; this driver only collects evidence.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from drive_demo.config import REPO_ROOT, repo_path, section
from drive_demo.metrics import count_by_suffix, dir_size_bytes, read_json, write_json


def run_step(name: str, cmd, timeout: int = 1800) -> dict:
    log_dir = repo_path("reports/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{name}.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    started = time.time()
    with log_file.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    elapsed = time.time() - started
    print(f"[{name}] exit={proc.returncode} {elapsed:.1f}s -> {log_file.name}")
    return {
        "name": name,
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "seconds": round(elapsed, 3),
        "log": str(log_file),
    }


def py(module: str, *args: str) -> list:
    return [sys.executable, "-m", module, *args]


def _load(rel: str, default=None):
    path = repo_path(rel)
    if not path.exists():
        return default
    return read_json(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true", help="reuse data/local")
    parser.add_argument("--with-dist", action="store_true")
    parser.add_argument("--edge-section", default=os.environ.get("EDGE_SECTION", "EDGE"))
    parser.add_argument("--artifacts", default="reports/artifacts.json")
    parser.add_argument(
        "--verify-script",
        default="/mnt/sfs_turbo/edge_fetch/skill/edge-fetch/scripts/verify_edge_fetch.py",
    )
    args = parser.parse_args()
    os.environ["EDGE_SECTION"] = args.edge_section

    steps = []
    failures = []
    edge_cfg = section(args.edge_section)
    local_cfg = section("LOCAL")

    def step(name, cmd, timeout=1800):
        result = run_step(name, cmd, timeout)
        steps.append(result)
        if not result["ok"]:
            failures.append(name)
        return result["ok"]

    step("unittest", py("unittest", "discover", "-s", "tests", "-v"))
    step("check_env", py("drive_demo.tools.check_env", "--out", "reports/env.json"))
    if not args.skip_prepare:
        step(
            "prepare_data",
            py("drive_demo.tools.make_dataset", "--out", "data/local", "--clean"),
            timeout=600,
        )
    if "prepare_data" not in failures:
        step("train_legacy", py("drive_demo.train", "--dataset", "legacy", "--out", "reports/metrics_legacy.json"))
        step(
            "train_edge",
            py(
                "drive_demo.train",
                "--dataset",
                "edge",
                "--edge-section",
                args.edge_section,
                "--force-refresh-index",
                "--out",
                "reports/metrics_edge.json",
            ),
        )
        step(
            "warm_startup_1",
            py("drive_demo.train", "--dataset", "edge", "--edge-section", args.edge_section, "--epochs", "0", "--out", "reports/warm_startup_1.json"),
        )
        step(
            "warm_startup_2",
            py("drive_demo.train", "--dataset", "edge", "--edge-section", args.edge_section, "--epochs", "0", "--out", "reports/warm_startup_2.json"),
        )
        step("compare_samples", py("drive_demo.tools.compare_samples", "--out", "reports/compare.json"))
        step("deterministic", py("drive_demo.tools.convergence_check", "--out", "reports/deterministic.json"))
        step("columns", py("drive_demo.tools.bench_columns", "--out", "reports/columns.json"))
        step("fault_resample", py("drive_demo.tools.fault_test", "--mode", "resample", "--out", "reports/fault_resample.json"))
        step("fault_fuse", py("drive_demo.tools.fault_test", "--mode", "fuse", "--out", "reports/fault_fuse.json"))
        step("prefetch", py("drive_demo.tools.bench_prefetch", "--out", "reports/prefetch.json"))
        if args.with_dist:
            step(
                "distributed",
                [
                    "torchrun",
                    "--nproc_per_node=2",
                    "-m",
                    "drive_demo.train",
                    "--dataset",
                    "edge",
                    "--edge-section",
                    args.edge_section,
                    "--epochs",
                    "1",
                    "--limit-steps",
                    "5",
                    "--workers",
                    "0",
                    "--out",
                    "reports/metrics_dist.json",
                ],
            )

    raw_root = repo_path(local_cfg["raw_root"])
    edge_cache = Path(edge_cfg["cache_dir"])
    edge_log = repo_path("reports/logs/train_edge.log")
    index_builds = edge_log.read_text(encoding="utf-8").count("INDEX_BUILD") if edge_log.exists() else None
    artifacts = {
        "meta": {
            "repo": str(REPO_ROOT),
            "host": socket.gethostname(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source": "local",
            "python": sys.version.split()[0],
        },
        "steps": steps,
        "failures": failures,
        "prepare": {
            "seconds": next((s["seconds"] for s in steps if s["name"] == "prepare_data"), 0.0),
            "files": sum(1 for p in raw_root.rglob("*") if p.is_file()),
            "disk_bytes": dir_size_bytes(str(raw_root)),
        },
        "baseline": _load("reports/metrics_legacy.json"),
        "edge": _load("reports/metrics_edge.json"),
        "warm_startup": _load("reports/warm_startup_2.json"),
        "warm_startup_cold": _load("reports/warm_startup_1.json"),
        "compare": _load("reports/compare.json"),
        "deterministic": _load("reports/deterministic.json"),
        "columns": _load("reports/columns.json"),
        "fault_resample": _load("reports/fault_resample.json"),
        "fault_fuse": _load("reports/fault_fuse.json"),
        "prefetch": _load("reports/prefetch.json"),
        "distributed": _load("reports/metrics_dist.json", default=None),
        "index_build_count": index_builds,
        "disk": {
            "edge_cache_bytes": dir_size_bytes(str(edge_cache)),
            "edge_cache_suffixes": count_by_suffix(str(edge_cache), [".jpg", ".pkl", ".fpk", ".json", ".sqlite"]),
            "raw_cache_bytes": dir_size_bytes(str(raw_root)),
        },
    }
    write_json(repo_path(args.artifacts), artifacts)
    print(f"artifacts written: {repo_path(args.artifacts)}")

    if args.verify_script and Path(args.verify_script).exists():
        verify_cmd = [
            sys.executable,
            args.verify_script,
            "--artifacts",
            str(repo_path(args.artifacts)),
            "--out",
            "reports/acceptance.json",
            "--md",
            "reports/acceptance.md",
        ]
        rc = subprocess.run(verify_cmd, cwd=str(REPO_ROOT)).returncode
        print(f"verify exit={rc}")
        return 0 if (rc == 0 and not failures) else 1
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
