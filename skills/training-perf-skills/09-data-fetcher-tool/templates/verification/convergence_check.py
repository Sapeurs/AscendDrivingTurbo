"""Deterministic CPU convergence check.

NPU kernels contain atomics, so a 3-epoch run can differ by a few percent even
with identical inputs.  This check removes the hardware noise: one epoch on CPU,
single-threaded, same seed and batch order, and requires the two data paths to
produce the same loss.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# --- inlined small tools (stdlib only) ---------------------------------------
REPO_ROOT = Path(os.environ.get("EDGE_REPO_ROOT") or Path.cwd())
# Train entry shipped next to this folder (../adapters); copy it with the
# script into your project if you keep the files together instead.
TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "adapters" / "train_edge.py"


def repo_path(rel) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def read_json(path):
    with repo_path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, obj) -> None:
    p = repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run(mode: str, out: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(TRAIN_SCRIPT.parent), env.get("PYTHONPATH", "")]
    )
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.setdefault("EDGE_SECTION", "EDGE_LOCAL")
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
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
