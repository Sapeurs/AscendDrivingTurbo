from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from resume_guard.config import ResumeGuardConfig, RunConfig, IdentityConfig, PolicyConfig, VerifyConfig
from resume_guard.patch import PatchResult, build_patch, write_patch


def _config(
    ckpt_dir: str = "/abs/ckpt",
    flags: list = None,
) -> ResumeGuardConfig:
    return ResumeGuardConfig(
        run=RunConfig(
            framework="mini",
            ckpt_dir=ckpt_dir,
            ckpt_format="torch_dist",
            flags=flags or [],
        ),
        identity=IdentityConfig(world_size=1, tp=1, pp=1, cp=1, dp=1),
        policy=PolicyConfig(on_mismatch="refuse", target_level="L0"),
        verify=VerifyConfig(steps=200),
    )


def test_guard_script_contains_pipefail_and_env_restore(tmp_path: Path):
    config = _config()
    result = build_patch(config)
    guard = result.files["guard.sh"]
    assert "set -o pipefail" in guard
    assert "source set_env.sh" in guard
    assert "set -e" in guard
    guard_path = tmp_path / "guard.sh"
    guard_path.write_text(guard, encoding="utf-8")
    proc = subprocess.run(
        ["bash", "-n", str(guard_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"


def test_launch_diff_removes_cold_start_flags():
    config = _config(
        ckpt_dir="/abs/ckpt",
        flags=["--no-load-optim", "--finetune", "--load", "A", "--save", "B"],
    )
    result = build_patch(config)
    diff = result.files["launch_args.diff"]
    assert "-  --no-load-optim" in diff
    assert "-  --finetune" in diff
    assert "+  --load" in diff
    action_text = " ".join(result.actions)
    assert "--no-load-optim" in action_text
    assert "--finetune" in action_text


def test_yaml_fixes_parse_and_policy():
    config = _config()
    result = build_patch(config)
    yaml_content = result.files["resume_guard.fixices.yaml"] if "resume_guard.fixices.yaml" in result.files else result.files["resume_guard.fixes.yaml"]
    data = yaml.safe_load(yaml_content)
    assert "policy" in data
    assert "target_level" in data["policy"]
    assert data["policy"]["target_level"] == "L0"


def test_code_patch_gate(tmp_path: Path):
    config = _config()
    result_default = build_patch(config)
    assert "worker_rng_patch.py" not in result_default.files
    assert any("--allow-code-patch" in n for n in result_default.notes)

    result_with = build_patch(config, allow_code_patch=True)
    assert "worker_rng_patch.py" in result_with.files
    content = result_with.files["worker_rng_patch.py"]
    assert "derive_worker_seed" in content
    assert "seed_worker" in content

    mapping = write_patch(result_with, tmp_path / "out")
    assert "worker_rng_patch.py" in mapping
    assert "patch.diff" in mapping
    assert (tmp_path / "out" / "patch.diff").is_file()


def test_write_patch_rejects_traversal(tmp_path: Path):
    bad = PatchResult(
        files={"../evil": "x"},
        diff="",
        notes=[],
        actions=[],
        code_patch_enabled=False,
    )
    with pytest.raises(ValueError, match="unsafe"):
        write_patch(bad, tmp_path / "out")
