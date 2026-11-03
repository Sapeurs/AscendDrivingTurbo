import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from token_balance import cli
from token_balance.synthetic import generate_dataset


def write_config(tmp_path: Path, **balance_overrides) -> Path:
    data_dir = tmp_path / "data"
    generate_dataset(str(data_dir), num_samples=600, seed=0)
    balance = {"world_size": 4, "accum_steps": 2, "seed": 0, "mode": "offline"}
    balance.update(balance_overrides)
    payload = {
        "data": {"path": "data/samples.jsonl", "format": "jsonl"},
        "proxy": {
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "min_pixels": 3136,
            "max_pixels": 12845056,
            "image_resolution_cap": None,
            "min_side": 32,
            "default_image_tokens": 256,
            "default_video_frames": 8,
            "min_media_tokens": 1,
            "estimator": "qwen",
        },
        "calibration": {"model": "multiplicative", "output": "calibration.json"},
        "balance": balance,
        "report": {"output": "report.md"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_end_to_end_all_modes(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    code = cli.main(["--config", str(config), "--mode", "all", "--out", str(out)])
    assert code == 0
    for name in (
        "diagnose_report.json",
        "per_sample.parquet",
        "calibration.json",
        "balance_plan.parquet",
        "balance_stats.json",
        "report.md",
    ):
        assert (out / name).is_file(), name
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "verification | PASS" in report
    assert "Cost ranking quality" in report
    plan = pq.read_table(out / "balance_plan.parquet").to_pylist()
    assert len(plan) == 600
    assert len({row["sample_id"] for row in plan}) == 600
    stats = json.loads((out / "balance_stats.json").read_text(encoding="utf-8"))
    assert stats["plan"]["cov"] <= stats["baselines"][0]["cov"] + 1e-12


def test_plan_is_deterministic(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "--mode", "plan", "--out", str(out)]) == 0
    first = pq.read_table(out / "balance_plan.parquet").to_pylist()
    assert cli.main(["--config", str(config), "--mode", "plan", "--out", str(out)]) == 0
    second = pq.read_table(out / "balance_plan.parquet").to_pylist()
    assert first == second


def test_streaming_mode_plan_and_verify(tmp_path):
    config = write_config(tmp_path, mode="streaming")
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "--mode", "plan", "--out", str(out)]) == 0
    code = cli.main(["--config", str(config), "--mode", "verify", "--out", str(out)])
    assert code == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "balance mode | streaming" in report


def test_config_error_exit_code_1(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("data:\n  path: missing.jsonl\nunknown_section: {}\n", encoding="utf-8")
    assert cli.main(["--config", str(bad), "--mode", "diagnose"]) == 1


def test_missing_dataset_exit_code_1(tmp_path):
    payload = {"data": {"path": str(tmp_path / "nope.jsonl")}}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert cli.main(["--config", str(config), "--mode", "diagnose"]) == 1


def test_verify_without_artifacts_exit_code_1(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "empty"
    out.mkdir()
    assert cli.main(["--config", str(config), "--mode", "verify", "--out", str(out)]) == 1


def test_estimate_without_truth_skips_calibration(tmp_path):
    data_dir = tmp_path / "data"
    generate_dataset(str(data_dir), num_samples=200, seed=1, with_truth=False)
    payload = {"data": {"path": "data/samples.jsonl"}, "balance": {"world_size": 2}}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "--mode", "all", "--out", str(out)]) == 0
    assert not (out / "calibration.json").exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "No ground-truth token counts" in report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

def test_strict_media_fatal_exit_code_2(tmp_path):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text(
        json.dumps(
            {"id": "s0", "text": "hello", "images": [{"path": "missing.png"}]}
        )
        + "\n",
        encoding="utf-8",
    )
    payload = {"data": {"path": str(dataset), "media": {"root": str(tmp_path)}}}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    code = cli.main(
        [
            "--config",
            str(config),
            "--mode",
            "estimate",
            "--out",
            str(tmp_path / "out"),
            "--strict-media",
        ]
    )
    assert code == 2


def test_verify_failure_exit_code_4(tmp_path):
    from token_balance.io_utils import read_estimates, write_plan
    from token_balance.models import BalancePlan, PlanRow

    config = write_config(tmp_path)
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "--mode", "all", "--out", str(out)]) == 0
    records = read_estimates(out / "per_sample.parquet")
    bad_plan = BalancePlan(
        world_size=4,
        accum_steps=2,
        mode="offline",
        rows=[
            PlanRow(
                sample_id=record.sample_id,
                dp_rank=0,
                accum_step=0,
                slot=0,
                tokens=record.cost,
            )
            for record in records
        ],
    )
    write_plan(bad_plan, out / "balance_plan.parquet")
    code = cli.main(["--config", str(config), "--mode", "verify", "--out", str(out)])
    assert code == 4
