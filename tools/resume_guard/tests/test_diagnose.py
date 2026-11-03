from __future__ import annotations

import json
from pathlib import Path

import pytest

from resume_guard.config import ResumeGuardConfig, RunConfig, IdentityConfig, PolicyConfig
from resume_guard.diagnose import diagnose, write_diagnose_report
from resume_guard.manifest import ResumeManifest, FileEntry


def _mini_config(ckpt_dir: str) -> ResumeGuardConfig:
    return ResumeGuardConfig(
        run=RunConfig(framework="mini", ckpt_dir=ckpt_dir, ckpt_format="torch_dist"),
        identity=IdentityConfig(world_size=1, tp=1, pp=1, cp=1, dp=1),
        policy=PolicyConfig(on_mismatch="refuse", target_level="L0"),
    )


def _write_file(path: Path, size: int = 10) -> None:
    path.write_bytes(b"\x00" * size)


def test_missing_ckpt_refuses(tmp_path: Path):
    config = _mini_config("")
    result = diagnose(config)
    assert all(c.status == "FAIL" for c in result.checks)
    assert result.decision.status == "refuse"
    assert result.decision.exit_code == 3
    report_path = tmp_path / "report.md"
    written = write_diagnose_report(result, report_path)
    assert written.is_file()
    text = written.read_text(encoding="utf-8")
    assert "FAIL" in text


def test_mini_layout_all_ok(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        _write_file(ckpt / name)
    config = _mini_config(str(ckpt))
    result = diagnose(config)
    status_map = {c.name: c.status for c in result.checks}
    assert status_map["model"] == "OK"
    assert status_map["optimizer"] == "OK"
    assert status_map["rng"] == "OK"
    assert status_map["dataloader"] == "OK"
    report_path = tmp_path / "report.md"
    written = write_diagnose_report(result, report_path)
    assert written.is_file()


def test_missing_optimizer_detected(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        _write_file(ckpt / name)
    config = _mini_config(str(ckpt))
    result = diagnose(config)
    status_map = {c.name: c.status for c in result.checks}
    assert status_map["optimizer"] == "FAIL"
    assert result.decision.status == "refuse"
    opt_issues = [i for i in result.issues if "optimizer" in i.code]
    assert len(opt_issues) > 0
    assert any(i.evidence for i in opt_issues)


def test_manifest_missing_category_detected(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("model.pt", "optimizer.pt"):
        _write_file(ckpt / name)
    manifest = ResumeManifest(
        identity={},
        identity_fingerprint="",
        data_position={},
        files=[
            FileEntry("model", "model.pt", "a" * 64, 10),
            FileEntry("optimizer", "optimizer.pt", "b" * 64, 10),
        ],
        ckpt_format="mini",
    )
    manifest.finalize()
    manifest.write(ckpt)
    config = _mini_config(str(ckpt))
    result = diagnose(config)
    status_map = {c.name: c.status for c in result.checks}
    assert status_map["scheduler"] in ("FAIL", "UNKNOWN")
    assert status_map["rng"] in ("FAIL", "UNKNOWN")
    assert status_map["dataloader"] == "FAIL"
    manifest_evidence = [c.evidence for c in result.checks if "manifest" in c.evidence.lower()]
    assert len(manifest_evidence) > 0


def test_damaged_format_not_ok(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    metadata = {"content_metadata": {"world_size": 2, "sharding_type": "fully_sharded"}}
    (ckpt / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    rank_dir = ckpt / "mp_rank_00"
    rank_dir.mkdir()
    _write_file(rank_dir / "model_optim_rng.pt")
    config = ResumeGuardConfig(
        run=RunConfig(framework="megatron", ckpt_dir=str(ckpt), ckpt_format="torch_dist"),
        identity=IdentityConfig(world_size=2, tp=2, pp=1, cp=1, dp=1),
        policy=PolicyConfig(on_mismatch="refuse", target_level="L0"),
    )
    result = diagnose(config)
    assert result.decision.status == "refuse"
