"""Run the full acceptance experiment and emit one artifacts document.

The heavy lifting is delegated to the individual tools so every number in the
report can be reproduced by a single command.  Thresholds live in the skill's
``verify_edge_fetch.py``; this driver only collects evidence.

Self-contained: every tool is invoked as a script file shipped next to this
folder (``../adapters`` for the train entry, ``../data_engineering`` for the
pack builder, ``../../scripts`` for the verifier), so no project package module
needs to exist.  Run from the target project root (outputs land in
``./reports`` relative to the current directory).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

# --- inlined small tools (stdlib + PyYAML only) ------------------------------
REPO_ROOT = Path(os.environ.get("EDGE_REPO_ROOT") or Path.cwd())
SECTION_CONFIG = os.environ.get("EDGE_SECTION_CONFIG", "configs/train.yaml")

SCRIPT_DIR = Path(__file__).resolve().parent          # templates/verification
ADAPTERS_DIR = SCRIPT_DIR.parents[0] / "adapters"     # templates/adapters
DATA_ENG_DIR = SCRIPT_DIR.parents[0] / "data_engineering"
SKILL_ROOT = SCRIPT_DIR.parents[1]                    # the 09-...-tool folder

TRAIN_SCRIPT = ADAPTERS_DIR / "train_edge.py"
BUILD_PACKS = DATA_ENG_DIR / "build_packs.py"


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


def read_json(path):
    p = repo_path(path)
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, obj) -> None:
    p = repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def dir_size_bytes(path) -> int:
    root = Path(path)
    if not root.exists():
        return 0
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def count_by_suffix(path, suffixes) -> dict:
    root = Path(path)
    out = {s: 0 for s in suffixes}
    if not root.exists():
        return out
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in out:
            out[f.suffix.lower()] += 1
    return out


def run_step(name: str, cmd, timeout: int = 1800) -> dict:
    log_dir = repo_path("reports/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{name}.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(ADAPTERS_DIR), str(SCRIPT_DIR),
                     str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")]
    )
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


def script(path: Path, *args: str) -> list:
    """Invoke a shipped tool by file path (no -m module imports needed)."""
    return [sys.executable, str(path), *args]


def _load(rel: str, default=None):
    path = repo_path(rel)
    if not path.exists():
        return default
    return read_json(path)


def write_env_report(edge_section_name: str) -> None:
    """Environment snapshot (replaces the old tool-module check_env step)."""
    info = {
        "python": sys.version.split()[0],
        "repo_root": str(REPO_ROOT),
        "host": socket.gethostname(),
        "edge_section": edge_section_name,
        "section_config": SECTION_CONFIG,
        "train_script": str(TRAIN_SCRIPT),
        "env_overrides": {
            k: v for k, v in sorted(os.environ.items()) if k.startswith("EDGE_")
        },
    }
    write_json(repo_path("reports/env.json"), info)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true", help="reuse data/local")
    parser.add_argument("--with-dist", action="store_true")
    parser.add_argument("--edge-section", default=os.environ.get("EDGE_SECTION", "EDGE"))
    parser.add_argument("--artifacts", default="reports/artifacts.json")
    parser.add_argument(
        "--verify-script",
        default=os.environ.get("EDGE_VERIFY")
        or str(SKILL_ROOT / "scripts" / "verify_edge_fetch.py"),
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

    def local_step(name, fn):
        started = time.time()
        ok = True
        try:
            fn()
        except Exception as exc:  # keep the failure visible in artifacts
            ok = False
            print(f"[{name}] failed: {type(exc).__name__}: {exc}")
        steps.append(
            {
                "name": name,
                "ok": ok,
                "exit_code": 0 if ok else 1,
                "seconds": round(time.time() - started, 3),
                "log": "",
            }
        )
        if not ok:
            failures.append(name)

    step("unittest", [sys.executable, "-m", "unittest", "discover", "-s", str(SCRIPT_DIR), "-p", "test_*.py", "-v"])
    local_step("check_env", lambda: write_env_report(args.edge_section))
    if not args.skip_prepare:
        # Columnar packs for the edge path, built from the project's local raw
        # frames (the old standalone raw generator is not part of the skill;
        # a retrofit project already has its raw data on disk).
        step(
            "prepare_data",
            script(BUILD_PACKS, "--raw", str(local_cfg["raw_root"]), "--out", "data/packs"),
            timeout=600,
        )
    if "prepare_data" not in failures:
        step("train_legacy", script(TRAIN_SCRIPT, "--dataset", "legacy", "--out", "reports/metrics_legacy.json"))
        step(
            "train_edge",
            script(
                TRAIN_SCRIPT,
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
            script(TRAIN_SCRIPT, "--dataset", "edge", "--edge-section", args.edge_section, "--epochs", "0", "--out", "reports/warm_startup_1.json"),
        )
        step(
            "warm_startup_2",
            script(TRAIN_SCRIPT, "--dataset", "edge", "--edge-section", args.edge_section, "--epochs", "0", "--out", "reports/warm_startup_2.json"),
        )
        step("compare_samples", script(SCRIPT_DIR / "compare_samples.py", "--out", "reports/compare.json"))
        step("deterministic", script(SCRIPT_DIR / "convergence_check.py", "--out", "reports/deterministic.json"))
        step("columns", script(SCRIPT_DIR / "bench_columns.py", "--out", "reports/columns.json"))
        step("fault_resample", script(SCRIPT_DIR / "fault_test.py", "--mode", "resample", "--out", "reports/fault_resample.json"))
        step("fault_fuse", script(SCRIPT_DIR / "fault_test.py", "--mode", "fuse", "--out", "reports/fault_fuse.json"))
        step("prefetch", script(SCRIPT_DIR / "bench_prefetch.py", "--out", "reports/prefetch.json"))
        if args.with_dist:
            step(
                "distributed",
                [
                    "torchrun",
                    "--nproc_per_node=2",
                    str(TRAIN_SCRIPT),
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
