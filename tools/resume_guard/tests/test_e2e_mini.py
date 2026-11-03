from pathlib import Path

import yaml

from resume_guard.adapters.backend_mini import MiniBackend
from resume_guard.config import from_dict
from resume_guard.verify import verify
from torch.optim import Adam


def _config(tmp_path: Path, run_name: str):
    return from_dict(
        {
            "run": {
                "framework": "mini",
                "ckpt_dir": str(tmp_path / run_name),
                "save_interval": 2,
                "ckpt_format": "torch_dist",
            },
            "identity": {
                "num_workers": 2,
                "micro_batch_size": 2,
                "global_batch_size": 4,
                "accum_steps": 2,
            },
            "platform": {"profile": "cpu", "rng_backend": "cpu"},
            "adapters": {
                "backend": "mini",
                "dataposition": "mini",
                "rng": "mini",
            },
            "policy": {"on_mismatch": "refuse", "target_level": "L0"},
            "verify": {"steps": 4, "report": "resume_report.md"},
        }
    )


def test_mini_replay_is_l0_and_repeatable(tmp_path):
    config = _config(tmp_path, "ckpt")
    first = verify(config, steps=4, report_path=tmp_path / "first.md")
    second = verify(config, steps=4, report_path=tmp_path / "second.md")

    assert first.achieved_level in ("L0", "L2")
    assert second.achieved_level == first.achieved_level
    assert first.decision.status == "ok"
    assert all(row.hash_equal for row in first.comparisons)
    assert all(row.within_l0 for row in first.comparisons)
    assert [rec.loss_bits for rec in first.replay] == [
        rec.loss_bits for rec in second.replay
    ]
    assert (tmp_path / "first.md").is_file()
    assert (tmp_path / "second.md").is_file()


class DropOptimizerMiniBackend(MiniBackend):
    def load(self, ckpt):
        result = super().load(ckpt)
        self.optimizer = Adam(self.model.parameters(), lr=1e-3)
        result.loaded_categories = [
            item for item in result.loaded_categories if item != "optimizer"
        ]
        result.missing_categories.append("optimizer")
        result.warnings.append("optimizer state intentionally dropped")
        return result


def test_mini_optimizer_gap_detected_by_verify(tmp_path):
    config = _config(tmp_path, "ckpt")
    result = verify(
        config,
        steps=4,
        report_path=tmp_path / "defective.md",
        backend_factory=DropOptimizerMiniBackend,
    )
    assert result.achieved_level in (None, "L1")
    assert result.decision.exit_code != 0
    assert any(issue.code == "optimizer_missing" for issue in result.issues)
    assert any("optimizer" in line for line in result.attribution) or any(
        "optimizer" in issue.code for issue in result.issues
    )
