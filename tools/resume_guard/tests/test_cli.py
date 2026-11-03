import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from resume_guard.cli import main

TOOLS_ROOT = Path(__file__).resolve().parent.parent.parent


def _write_config(tmp_path: Path, **run_overrides) -> Path:
    run = {
        "framework": "mini",
        "ckpt_dir": str(tmp_path / "ckpt"),
        "save_interval": 4,
        "ckpt_format": "torch_dist",
    }
    run.update(run_overrides)
    payload = {
        "run": run,
        "identity": {
            "num_workers": 2,
            "micro_batch_size": 2,
            "global_batch_size": 4,
            "accum_steps": 2,
        },
        "platform": {"profile": "cpu", "rng_backend": "cpu", "deterministic": True},
        "adapters": {"backend": "mini", "dataposition": "mini", "rng": "mini"},
        "policy": {"on_mismatch": "refuse", "target_level": "L0"},
        "verify": {"steps": 4, "report": "resume_report.md"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _make_checkpoint(config_path: Path, steps: int = 8) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TOOLS_ROOT) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(
        [sys.executable, "-m", "resume_guard.examples.make_checkpoint", str(config_path), str(steps)],
        cwd=TOOLS_ROOT / "resume_guard",
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "diagnose" in capsys.readouterr().out


def test_missing_config_returns_runtime_error(tmp_path):
    assert main(["--config", str(tmp_path / "absent.yaml"), "--mode", "diagnose"]) == 4


def test_unknown_mode_returns_runtime_error():
    assert main(["--mode", "explode"]) == 4


def test_verify_without_ckpt_dir_returns_runtime_error(tmp_path):
    config_path = _write_config(tmp_path, ckpt_dir="")
    assert main(["--config", str(config_path), "--mode", "verify", "--steps", "2"]) == 4


def test_manifest_diagnose_verify_end_to_end(tmp_path):
    config_path = _write_config(tmp_path)
    _make_checkpoint(config_path, steps=8)
    out_dir = tmp_path / "out"

    assert main(
        ["--config", str(config_path), "--mode", "manifest", "--out-dir", str(out_dir)]
    ) == 0
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "manifest.sha256").is_file()

    assert main(
        ["--config", str(config_path), "--mode", "diagnose", "--out-dir", str(out_dir)]
    ) in (0, 1)
    assert (out_dir / "diagnose_report.md").is_file()

    assert main(
        [
            "--config",
            str(config_path),
            "--mode",
            "verify",
            "--steps",
            "4",
            "--out-dir",
            str(out_dir),
        ]
    ) == 0
    report = (out_dir / "resume_report.md").read_text(encoding="utf-8")
    assert "L0" in report
    assert "CPU fallback" in report
    assert (out_dir / "baseline.json").is_file()
    assert (out_dir / "replay.json").is_file()
    assert (out_dir / "hash_table.json").is_file()


def test_patch_mode_writes_guard(tmp_path):
    config_path = _write_config(tmp_path)
    out_dir = tmp_path / "patched"
    assert main(
        ["--config", str(config_path), "--mode", "patch", "--out-dir", str(out_dir)]
    ) == 0
    guard = out_dir / "resume_guard_patch" / "guard.sh"
    assert guard.is_file()
    assert "pipefail" in guard.read_text(encoding="utf-8")
    assert not (
        out_dir / "resume_guard_patch" / "worker_rng_patch.py"
    ).exists()


def test_audit_mode_runs(tmp_path):
    config_path = _write_config(tmp_path)
    _make_checkpoint(config_path, steps=4)
    out_dir = tmp_path / "audit"
    assert main(
        ["--config", str(config_path), "--mode", "audit", "--out-dir", str(out_dir)]
    ) in (0, 1, 2, 3)
    assert (out_dir / "audit_report.md").is_file()