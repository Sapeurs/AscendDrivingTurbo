from __future__ import annotations

from pathlib import Path

import pytest

from resume_guard.audit import STATUSES, audit, write_audit_report
from resume_guard.config import ResumeGuardConfig, RunConfig, IdentityConfig, PolicyConfig


def _config(
    ckpt_dir: str = "",
    flags: list = None,
    launch_script: str = "",
) -> ResumeGuardConfig:
    return ResumeGuardConfig(
        run=RunConfig(
            framework="mini",
            ckpt_dir=ckpt_dir,
            ckpt_format="torch_dist",
            launch_script=launch_script,
            flags=flags or [],
        ),
        identity=IdentityConfig(world_size=1, tp=1, pp=1, cp=1, dp=1),
        policy=PolicyConfig(on_mismatch="refuse", target_level="L0"),
    )


def _write_script(tmp_path: Path, content: str) -> str:
    script = tmp_path / "launch.sh"
    script.write_text(content, encoding="utf-8")
    return str(script)


def test_clean_launch_script_satisfies_autoload_and_fallback(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        (ckpt / name).write_bytes(b"\x00" * 10)
    script_content = "\n".join([
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "source set_env.sh",
        "set -eo pipefail",
        "python train.py --load /abs/ckpt --save /abs/ckpt",
    ])
    script_path = _write_script(tmp_path, script_content)
    config = _config(ckpt_dir=str(ckpt), launch_script=script_path)
    result = audit(config)
    status_map = {item.category: item.status for item in result.items}
    assert status_map["restart_autoload"] == "满足"
    assert status_map["fallback"] == "满足"


def test_cold_start_flags_not_satisfied(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt",):
        (ckpt / name).write_bytes(b"\x00" * 10)
    script_content = "\n".join([
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "python train.py --no-load-optim --finetune --load /abs/ckpt --save /abs/ckpt",
    ])
    script_path = _write_script(tmp_path, script_content)
    config = _config(ckpt_dir=str(ckpt), launch_script=script_path)
    result = audit(config)
    status_map = {item.category: item.status for item in result.items}
    assert status_map["restart_autoload"] == "不满足"
    autoload_item = next(i for i in result.items if i.category == "restart_autoload")
    assert "--no-load-optim" in autoload_item.evidence or "--finetune" in autoload_item.evidence
    assert result.decision.status == "refuse"


def test_load_save_mismatch(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    script_content = "\n".join([
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "python train.py --load /path/A --save /path/B",
    ])
    script_path = _write_script(tmp_path, script_content)
    config = _config(ckpt_dir=str(ckpt), launch_script=script_path)
    result = audit(config)
    status_map = {item.category: item.status for item in result.items}
    assert status_map["restart_autoload"] == "不满足"


def test_missing_pipefail(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    script_content = "\n".join([
        "#!/usr/bin/env bash",
        "source set_env.sh",
        "python train.py",
    ])
    script_path = _write_script(tmp_path, script_content)
    config = _config(ckpt_dir=str(ckpt), launch_script=script_path)
    result = audit(config)
    status_map = {item.category: item.status for item in result.items}
    assert status_map["fallback"] == "不满足"


def test_six_categories_and_statuses(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        (ckpt / name).write_bytes(b"\x00" * 10)
    script_content = "\n".join([
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "python train.py --load /abs/ckpt --save /abs/ckpt",
    ])
    script_path = _write_script(tmp_path, script_content)
    config = _config(ckpt_dir=str(ckpt), launch_script=script_path)
    result = audit(config)
    assert len(result.items) == 6
    categories = [item.category for item in result.items]
    assert categories == ["save_content", "save_path", "restart_autoload", "distributed_write", "data_resume", "fallback"]
    for item in result.items:
        assert item.status in STATUSES
    satisfied, applicable = result.score
    assert 0 <= satisfied <= applicable <= 6
    report_path = tmp_path / "audit_report.md"
    written = write_audit_report(result, report_path)
    assert written.is_file()
    text = written.read_text(encoding="utf-8")
    for label in ("保存内容", "保存路径", "重启自动加载", "分布式写入", "数据续接", "兜底"):
        assert label in text


def test_save_path_relative_and_missing(tmp_path: Path):
    config_rel = _config(ckpt_dir="relative/path")
    result_rel = audit(config_rel)
    save_path_item = next(i for i in result_rel.items if i.category == "save_path")
    assert save_path_item.status == "部分满足"

    config_missing = _config(ckpt_dir="/nonexistent/path/that/does/not/exist")
    result_missing = audit(config_missing)
    save_path_item2 = next(i for i in result_missing.items if i.category == "save_path")
    assert save_path_item2.status == "不满足"
