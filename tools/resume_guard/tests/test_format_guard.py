from __future__ import annotations

import json
from pathlib import Path

import pytest

from resume_guard.config import IdentityConfig
from resume_guard.format_guard import (
    evaluate_format,
    inspect_checkpoint,
    shard_summary,
)


def test_torch_dist_healthy(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {
        "sharding_type": "fully_reshardable",
        "world_size": 2,
        "tp": 1,
        "pp": 1,
        "dp": 2,
    }
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    (iter_dir / "model.distcp").write_text(json.dumps({"shards": [0, 1]}))
    report = inspect_checkpoint(root)
    assert report.format == "torch_dist"
    assert report.sharding_type == "fully_reshardable"
    assert report.expected_ranks == 2
    assert report.found_ranks >= 2
    assert report.ok
    assert report.iteration == 20


def test_shard_incomplete(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {"sharding_type": "fully_reshardable", "world_size": 4, "tp": 2, "pp": 1, "dp": 2}
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    report = inspect_checkpoint(root)
    assert report.damaged
    assert any(issue.code == "shard_incomplete" for issue in report.issues)
    decision = evaluate_format(report)
    assert decision.status == "refuse"
    assert decision.exit_code == 3


def test_legacy_topology_incompatible(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    iter_dir = root / "iter_0000010"
    iter_dir.mkdir()
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    (iter_dir / "model_optim_rng.pt").write_bytes(b"fake")
    (iter_dir / "metadata.json").write_text(json.dumps({"tp": 2, "pp": 1, "dp": 1, "world_size": 2}))
    expected = IdentityConfig(tp=1, pp=1, dp=1, world_size=2)
    report = inspect_checkpoint(root, expected_topology=expected)
    assert report.format == "torch_dist"
    assert any(issue.code == "topology_incompatible" for issue in report.issues) or \
           any(issue.code == "reshard_required" for issue in report.issues)


def test_legacy_topology_match(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    iter_dir = root / "iter_0000010"
    iter_dir.mkdir()
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "model_optim_rng.pt").write_bytes(b"fake")
    expected = IdentityConfig(tp=2, pp=1, dp=1, world_size=2)
    report = inspect_checkpoint(root, expected_topology=expected)
    assert report.format == "legacy"


def test_dp_reshardable_optimizer_topology_change(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {
        "distrib_optim_sharding_type": "dp_reshardable",
        "world_size": 2,
        "tp": 2,
        "pp": 1,
        "dp": 1,
    }
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    expected = IdentityConfig(tp=1, dp=2, world_size=2)
    report = inspect_checkpoint(root, expected_topology=expected)
    assert any(issue.code == "optimizer_not_reshardable" for issue in report.issues)
    assert any(issue.severity == "error" for issue in report.issues)


def test_fully_reshardable_topology_change(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {
        "sharding_type": "fully_reshardable",
        "world_size": 2,
        "tp": 2,
        "pp": 1,
        "dp": 1,
    }
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    expected = IdentityConfig(tp=1, dp=2, world_size=2)
    report = inspect_checkpoint(root, expected_topology=expected)
    assert any(issue.code == "reshard_required" for issue in report.issues)
    assert not report.damaged


def test_async_save(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {"sharding_type": "fully_reshardable", "world_size": 2, "async_save": True}
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    report = inspect_checkpoint(root)
    assert any(issue.code == "async_save" for issue in report.issues)
    assert not report.damaged


def test_tracker_only(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("5\n")
    report = inspect_checkpoint(root)
    assert any(issue.code == "tracker_only" for issue in report.issues)
    assert report.damaged


def test_missing_path(tmp_path: Path):
    missing = tmp_path / "nonexistent"
    report = inspect_checkpoint(missing)
    assert any(issue.code == "ckpt_missing" for issue in report.issues)


def test_empty_dir(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    report = inspect_checkpoint(empty)
    assert any(issue.code == "unknown_format" for issue in report.issues)


def test_mini_layout(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        (root / name).write_bytes(b"fake")
    report = inspect_checkpoint(root)
    assert report.format == "mini"
    assert report.ok


def test_mini_model_missing(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    for name in ("optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        (root / name).write_bytes(b"fake")
    report = inspect_checkpoint(root)
    assert report.format == "mini"
    assert any(issue.code == "model_missing" for issue in report.issues)


def test_mini_zero_byte_shard(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "model.pt").write_bytes(b"fake")
    (root / "optimizer.pt").write_bytes(b"")
    report = inspect_checkpoint(root)
    assert report.format == "mini"
    assert any(issue.code == "zero_byte_shard" for issue in report.issues)


def test_shard_summary_contains_fields(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    metadata = {"sharding_type": "fully_reshardable", "world_size": 2}
    (iter_dir / "metadata.json").write_text(json.dumps(metadata))
    (iter_dir / "mp_rank_00").mkdir()
    (iter_dir / "mp_rank_01").mkdir()
    report = inspect_checkpoint(root)
    summary = shard_summary(report)
    assert "format=" in summary
    assert "ranks=" in summary
    assert "async_save=" in summary
