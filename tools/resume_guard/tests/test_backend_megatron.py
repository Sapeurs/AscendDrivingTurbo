from __future__ import annotations

import json
from pathlib import Path

import pytest

from resume_guard.config import IdentityConfig, ResumeGuardConfig
from resume_guard.adapters.backend_megatron import (
    MegatronBackend,
    _megatron_available,
)


def test_module_imports_without_megatron():
    from resume_guard.adapters import backend_megatron
    assert hasattr(backend_megatron, "_megatron_available")
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    result = backend.probe()
    if _megatron_available():
        assert result.available
    else:
        assert not result.available
        assert any("contract-only" in note for note in result.notes)


def test_find_latest_contract(tmp_path: Path):
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20\n")
    iter_dir = root / "iter_0000020"
    iter_dir.mkdir()
    result = backend.find_latest(root)
    assert result == iter_dir
    root2 = tmp_path / "ckpt2"
    root2.mkdir()
    (root2 / "iter_0000010").mkdir()
    (root2 / "iter_0000030").mkdir()
    result2 = backend.find_latest(root2)
    assert result2 == root2 / "iter_0000030"
    root3 = tmp_path / "ckpt3"
    root3.mkdir()
    result3 = backend.find_latest(root3)
    assert result3 is None


def test_state_files_torch_dist(tmp_path: Path):
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    ckpt = tmp_path / "iter_0000020"
    ckpt.mkdir()
    model_dir = ckpt / "model"
    model_dir.mkdir()
    (model_dir / "shard_0.pt").write_bytes(b"fake")
    (model_dir / "shard_1.pt").write_bytes(b"fake")
    optimizer_dir = ckpt / "optimizer"
    optimizer_dir.mkdir()
    (optimizer_dir / "optim.pt").write_bytes(b"fake")
    (ckpt / "common.pt").write_bytes(b"fake")
    (ckpt / "rng_tracker.pt").write_bytes(b"fake")
    (ckpt / "dataloader_state.pt").write_bytes(b"fake")
    state = backend.state_files(ckpt)
    assert len(state.get("model", [])) == 2
    assert len(state.get("optimizer", [])) == 1
    assert len(state.get("scheduler", [])) >= 1
    assert len(state.get("rng", [])) >= 1
    assert len(state.get("dataloader", [])) >= 1


def test_state_files_legacy(tmp_path: Path):
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    ckpt = tmp_path / "iter_0000010"
    ckpt.mkdir()
    rank_dir = ckpt / "mp_rank_00"
    rank_dir.mkdir()
    legacy = rank_dir / "model_optim_rng.pt"
    legacy.write_bytes(b"fake")
    state = backend.state_files(rank_dir)
    assert legacy in state.get("model", [])
    assert legacy in state.get("optimizer", [])
    assert legacy in state.get("rng", [])


def test_save_load_train_raise_without_megatron(monkeypatch):
    from resume_guard.adapters import backend_megatron
    monkeypatch.setattr(backend_megatron, "_megatron_available", lambda: False)
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    with pytest.raises(RuntimeError, match="megatron runtime is not available"):
        backend.save(10)
    with pytest.raises(RuntimeError, match="megatron runtime is not available"):
        backend.load("/fake/path")
    with pytest.raises(RuntimeError, match="megatron runtime is not available"):
        backend.train_steps(10)


def test_data_position_topology():
    config = ResumeGuardConfig(
        identity=IdentityConfig(
            world_size=4,
            tp=2,
            pp=1,
            cp=1,
            dp=2,
            num_workers=4,
            seed_offset=42,
        )
    )
    backend = MegatronBackend(config)
    position = backend.data_position()
    topology = position["topology"]
    assert topology["world_size"] == 4
    assert topology["tp"] == 2
    assert topology["pp"] == 1
    assert topology["cp"] == 1
    assert topology["dp"] == 2
    assert topology["num_workers"] == 4
    assert position["seed_offset"] == 42


def test_json_serializable(tmp_path: Path):
    import json
    config = ResumeGuardConfig()
    backend = MegatronBackend(config)
    ckpt = tmp_path / "iter_0000020"
    ckpt.mkdir()
    (ckpt / "model.pt").write_bytes(b"fake")
    (ckpt / "optimizer.pt").write_bytes(b"fake")
    state = backend.state_files(ckpt)
    serializable = {k: [str(p) for p in v] for k, v in state.items()}
    json_str = json.dumps(serializable)
    assert isinstance(json_str, str)
