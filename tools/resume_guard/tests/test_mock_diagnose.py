from pathlib import Path

from resume_guard.config import from_dict
from resume_guard.diagnose import diagnose

from fault_backends import drop_optimizer_factory, healthy_factory


def _config(tmp_path: Path, backend: str):
    return from_dict(
        {
            "run": {
                "framework": "custom:fault_backends:healthy_factory",
                "ckpt_dir": str(tmp_path / "ckpt"),
                "save_interval": 2,
                "ckpt_format": "torch_dist",
            },
            "adapters": {
                "backend": backend,
                "dataposition": "mini",
                "rng": "mini",
            },
            "policy": {"on_mismatch": "refuse", "target_level": "L0"},
        }
    )


def _build_checkpoint(config, factory) -> None:
    backend = factory(config)
    backend.reset(seed=7)
    backend.train_steps(4, save_at_step=2)


def test_diagnose_reports_mock_backend_optimizer_gap(tmp_path):
    config = _config(tmp_path, "custom:fault_backends:drop_optimizer_factory")
    _build_checkpoint(config, drop_optimizer_factory)
    result = diagnose(config)
    checks = {check.name: check for check in result.checks}
    assert checks["optimizer"].status == "FAIL"
    assert "backend load did not restore optimizer" in checks["optimizer"].evidence
    assert result.decision.status == "refuse"
    assert result.decision.exit_code == 3
    assert any("optimizer" in issue.code for issue in result.issues)


def test_diagnose_mock_backend_with_full_state_is_ok(tmp_path):
    config = _config(tmp_path, "custom:fault_backends:healthy_factory")
    _build_checkpoint(config, healthy_factory)
    result = diagnose(config)
    statuses = {check.name: check.status for check in result.checks}
    assert statuses["model"] == "OK"
    assert statuses["optimizer"] == "OK"
    assert statuses["dataloader"] == "OK"
    assert result.decision.status == "ok"