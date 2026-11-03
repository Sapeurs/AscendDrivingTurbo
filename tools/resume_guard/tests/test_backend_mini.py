from __future__ import annotations

import json
from pathlib import Path

from resume_guard.config import from_dict
from resume_guard.adapters.backend_mini import MiniBackend


def _make_config(tmp_path: Path):
    return from_dict({
        "run": {
            "framework": "mini",
            "ckpt_dir": str(tmp_path / "ckpt"),
            "save_interval": 4,
            "ckpt_format": "torch_dist",
        },
        "identity": {
            "num_workers": 2,
            "micro_batch_size": 2,
            "global_batch_size": 4,
            "accum_steps": 2,
        },
    })


def test_probe_and_layout(tmp_path: Path):
    config = _make_config(tmp_path)
    backend = MiniBackend(config)

    probe = backend.probe()
    assert probe.available
    assert probe.backend == "mini"

    backend.reset(seed=42)
    records = backend.train_steps(3, save_at_step=2)

    assert len(records) == 3
    assert records[0].step == 1
    assert records[1].step == 2
    assert records[2].step == 3

    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000002"
    assert step_dir.exists()

    state_files = backend.state_files(step_dir)
    assert "model" in state_files
    assert "optimizer" in state_files
    assert "scheduler" in state_files
    assert "rng" in state_files
    assert "dataloader" in state_files

    for paths in state_files.values():
        for p in paths:
            assert p.stat().st_size > 0

    meta_path = step_dir / "meta.json"
    assert meta_path.exists()
    with open(meta_path) as f:
        meta = json.load(f)
    assert meta["step"] == 2
    assert "identity" in meta
    assert "data_position" in meta
    assert meta["tool"] == "resume_guard-mini"


def test_full_state_replay_is_bit_identical(tmp_path: Path):
    config = _make_config(tmp_path)

    backend_a = MiniBackend(config)
    backend_a.reset(seed=42)
    records_a = backend_a.train_steps(6, save_at_step=3)

    backend_b = MiniBackend(config)
    backend_b.reset(seed=42)
    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000003"
    load_result = backend_b.load(step_dir)

    assert load_result.missing_categories == []

    records_b = backend_b.train_steps(3)

    assert len(records_b) == 3
    assert len(records_a) == 6

    for i in range(3):
        assert records_b[i].batch_hash == records_a[3 + i].batch_hash
        assert records_b[i].loss == records_a[3 + i].loss
        assert records_b[i].loss_bits == records_a[3 + i].loss_bits


def test_missing_optimizer_is_detected_and_diverges(tmp_path: Path):
    config = _make_config(tmp_path)

    backend_a = MiniBackend(config)
    backend_a.reset(seed=42)
    records_a = backend_a.train_steps(6, save_at_step=3)

    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000003"
    (step_dir / "optimizer.pt").unlink()

    backend_b = MiniBackend(config)
    backend_b.reset(seed=42)
    load_result = backend_b.load(step_dir)

    assert "optimizer" in load_result.missing_categories

    records_b = backend_b.train_steps(3)

    losses_differ = any(
        records_b[i].loss != records_a[3 + i].loss
        for i in range(3)
    )
    assert losses_differ


def test_missing_dataloader_changes_batches(tmp_path: Path):
    config = _make_config(tmp_path)

    backend_a = MiniBackend(config)
    backend_a.reset(seed=42)
    records_a = backend_a.train_steps(6, save_at_step=3)

    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000003"
    (step_dir / "dataloader.pt").unlink()

    backend_b = MiniBackend(config)
    backend_b.reset(seed=42)
    load_result = backend_b.load(step_dir)

    assert "dataloader" in load_result.missing_categories

    records_b = backend_b.train_steps(3)

    hashes_differ = any(
        records_b[i].batch_hash != records_a[3 + i].batch_hash
        for i in range(3)
    )
    assert hashes_differ


def test_missing_rng_changes_dropout_outcomes(tmp_path: Path):
    config = _make_config(tmp_path)

    backend_a = MiniBackend(config)
    backend_a.reset(seed=42)
    records_a = backend_a.train_steps(6, save_at_step=3)

    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000003"
    (step_dir / "rng.pt").unlink()

    backend_b = MiniBackend(config)
    backend_b.reset(seed=42)
    load_result = backend_b.load(step_dir)

    assert "rng" in load_result.missing_categories

    records_b = backend_b.train_steps(3)

    losses_differ = any(
        records_b[i].loss != records_a[3 + i].loss
        for i in range(3)
    )
    assert losses_differ


def test_find_latest_and_data_position(tmp_path: Path):
    config = _make_config(tmp_path)
    backend = MiniBackend(config)
    backend.reset(seed=42)

    backend.train_steps(2, save_at_step=2)
    backend.train_steps(3, save_at_step=5)

    ckpt_dir = Path(config.run.ckpt_dir)
    latest = backend.find_latest(ckpt_dir)

    assert latest is not None
    assert latest.name == "step_000005"

    pos = backend.data_position()
    assert "cycle" in pos
    assert "epoch" in pos
    assert "worker_positions" in pos
    assert "topology" in pos


def test_step_numbering_continues(tmp_path: Path):
    config = _make_config(tmp_path)

    backend_a = MiniBackend(config)
    backend_a.reset(seed=42)
    backend_a.train_steps(6, save_at_step=3)

    backend_b = MiniBackend(config)
    backend_b.reset(seed=42)
    ckpt_dir = Path(config.run.ckpt_dir)
    step_dir = ckpt_dir / "step_000003"
    backend_b.load(step_dir)

    records_b = backend_b.train_steps(3)

    assert records_b[0].step == 4
    assert records_b[1].step == 5
    assert records_b[2].step == 6
