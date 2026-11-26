"""Deterministic CPU convergence check.

NPU kernels contain atomics, so a 3-epoch run can differ by a few percent even
with identical inputs.  This check removes the hardware noise: one epoch on CPU,
single-threaded, same seed and batch order, and requires the two data paths to
produce the same loss.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from drive_demo.config import REPO_ROOT, repo_path
from drive_demo.metrics import read_json, write_json


def run(mode: str, out: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.setdefault("EDGE_SECTION", "EDGE_LOCAL")
    cmd = [
        sys.executable,
        "-m",
        "drive_demo.train",
        "--dataset",
        mode,
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--workers",
        "0",
        "--out",
        out,
    ]
    if mode == "edge":
        cmd += ["--edge-section", env["EDGE_SECTION"]]
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    return read_json(repo_path(out))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/deterministic.json")
    args = parser.parse_args()

    legacy = run("legacy", "reports/det_legacy.json")
    edge = run("edge", "reports/det_edge.json")
    delta = abs(float(edge["final_loss"]) - float(legacy["final_loss"]))
    report = {
        "device": "cpu",
        "epochs": 1,
        "baseline_loss": legacy["final_loss"],
        "edge_loss": edge["final_loss"],
        "abs_delta": round(delta, 9),
        "baseline_acc": legacy["final_acc"],
        "edge_acc": edge["final_acc"],
        "passed": delta <= 1e-4,
    }
    write_json(repo_path(args.out), report)
    print(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
