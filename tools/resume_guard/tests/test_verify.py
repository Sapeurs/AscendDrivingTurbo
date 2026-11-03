from __future__ import annotations

import struct
from pathlib import Path

from resume_guard.adapters.base import StepRecord
from resume_guard.config import from_dict
from resume_guard.verify import compare_steps, verify

from fault_backends import (
    MockBackend,
    drop_dataloader_factory,
    drop_optimizer_factory,
    drop_rng_factory,
    healthy_factory,
    make_config,
)


def _record(step: int, batch_hash: str, loss: float, loss_bits: str = "") -> StepRecord:
    if not loss_bits:
        loss_bits = struct.pack("<d", loss).hex()
    return StepRecord(step=step, batch_hash=batch_hash, loss=loss, loss_bits=loss_bits)


def test_compare_steps_l0_l1_none():
    h = "abc123"
    identical_a = [_record(1, h, 1.0), _record(2, h, 1.1)]
    identical_b = [_record(1, h, 1.0), _record(2, h, 1.1)]
    level, rows, issues, attr = compare_steps(identical_a, identical_b, "L0")
    assert level == "L2"
    assert all(r.loss_bits_equal for r in rows)

    tiny_a = [_record(1, h, 1.0)]
    tiny_b = [_record(1, h, 1.00105)]
    level, rows, issues, attr = compare_steps(tiny_a, tiny_b, "L0")
    assert level == "L1"
    assert any("optimizer" in a.lower() or "scheduler" in a.lower() for a in attr)

    hash_diff_a = [_record(1, "aaa", 1.0)]
    hash_diff_b = [_record(1, "bbb", 1.0)]
    level, rows, issues, attr = compare_steps(hash_diff_a, hash_diff_b, "L0")
    assert level == "L1"
    assert any("data" in a.lower() or "batch" in a.lower() for a in attr)

    gross_a = [_record(1, h, 1.0)]
    gross_b = [_record(1, h, 2.0)]
    level, rows, issues, attr = compare_steps(gross_a, gross_b, "L0")
    assert level is None

    mismatch_a = [_record(1, h, 1.0), _record(2, h, 1.1)]
    mismatch_b = [_record(1, h, 1.0)]
    level, rows, issues, attr = compare_steps(mismatch_a, mismatch_b, "L0")
    assert level is None
    assert any(i.code == "step_count_mismatch" for i in issues)


def test_verify_healthy_mock_is_l2(tmp_path: Path):
    config = make_config(tmp_path)
    result = verify(config, steps=4, backend_factory=healthy_factory)
    assert result.achieved_level == "L2"
    assert result.decision.status == "ok"
    assert result.decision.exit_code == 0
    report = Path(result.report_path)
    assert report.is_file()
    assert (report.parent / "baseline.json").is_file()
    assert (report.parent / "replay.json").is_file()
    assert (report.parent / "hash_table.json").is_file()
    text = report.read_text()
    assert "CPU" in text
    assert "L0" in text


def test_verify_drop_optimizer_reports_gap(tmp_path: Path):
    config = make_config(tmp_path)
    result = verify(config, steps=4, backend_factory=drop_optimizer_factory)
    assert result.achieved_level is None or result.achieved_level != "L0"
    assert result.decision.exit_code != 0
    assert any("optimizer" in a.lower() or "scheduler" in a.lower() for a in result.attribution)
    codes = {i.code for i in result.issues}
    assert "optimizer_or_scheduler_mismatch" in codes or "optimizer_missing" in codes


def test_verify_drop_dataloader_reports_data_position(tmp_path: Path):
    config = make_config(tmp_path)
    result = verify(config, steps=4, backend_factory=drop_dataloader_factory)
    assert any("data" in a.lower() or "batch" in a.lower() or "position" in a.lower() for a in result.attribution)
    codes = {i.code for i in result.issues}
    assert "data_position_mismatch" in codes


def test_verify_drop_rng(tmp_path: Path):
    config = make_config(tmp_path)
    result = verify(config, steps=4, backend_factory=drop_rng_factory)
    assert result.achieved_level is None or result.achieved_level != "L2"
    assert len(result.attribution) > 0
    assert result.decision.status != "ok"


def test_verify_policy_refuse_vs_degrade(tmp_path: Path):
    config_refuse = make_config(tmp_path / "refuse")
    config_refuse.policy.on_mismatch = "refuse"
    result_refuse = verify(config_refuse, steps=4, backend_factory=drop_optimizer_factory)
    assert result_refuse.decision.status == "refuse"
    assert result_refuse.decision.exit_code == 3

    config_degrade = make_config(tmp_path / "degrade")
    config_degrade.policy.on_mismatch = "degrade"
    result_degrade = verify(config_degrade, steps=4, backend_factory=drop_optimizer_factory)
    assert result_degrade.decision.status == "degrade"
    assert result_degrade.decision.exit_code == 2
    assert result_degrade.decision.degraded is True


def test_verify_requires_ckpt_dir(tmp_path: Path):
    config = from_dict(
        {
            "run": {"framework": "mini", "ckpt_dir": "", "save_interval": 2},
            "identity": {"num_workers": 1, "micro_batch_size": 1},
            "policy": {"on_mismatch": "refuse", "target_level": "L0"},
            "verify": {"steps": 4, "report": str(tmp_path / "report.md")},
        }
    )
    try:
        verify(config, steps=4, backend_factory=healthy_factory)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "ckpt_dir" in str(exc)


def test_report_contains_artifacts(tmp_path: Path):
    config = make_config(tmp_path)
    result = verify(config, steps=4, backend_factory=healthy_factory)
    text = Path(result.report_path).read_text()
    assert "baseline.json" in text
    assert "replay.json" in text
    assert "hash_table.json" in text
    assert "CPU fallback" in text or "CPU" in text
