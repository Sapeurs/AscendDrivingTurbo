from pathlib import Path

import pytest
import yaml

from resume_guard.config import ConfigError, from_dict, load_config


def test_defaults_are_valid():
    cfg = from_dict({})
    assert cfg.run.framework == "megatron"
    assert cfg.run.save_interval == 20
    assert cfg.policy.target_level == "L0"
    assert cfg.verify.steps == 200
    assert cfg.platform.vram_estimate_mb == 0


def test_partial_override_keeps_other_defaults():
    cfg = from_dict({"run": {"framework": "mini"}, "identity": {"num_workers": 2}})
    assert cfg.run.framework == "mini"
    assert cfg.run.save_interval == 20
    assert cfg.identity.num_workers == 2
    assert cfg.identity.world_size == 1


def test_yaml_roundtrip(tmp_path: Path):
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "run": {"framework": "mini", "ckpt_dir": "out", "save_interval": 5},
                "policy": {"on_mismatch": "refuse"},
                "verify": {"steps": 4},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.run.ckpt_dir == "out"
    assert cfg.run.save_interval == 5
    assert cfg.policy.on_mismatch == "refuse"
    assert cfg.verify.steps == 4
    assert cfg.to_dict()["run"]["framework"] == "mini"


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown config key"):
        from_dict({"run": {"framework": "mini", "bogus": 1}})


def test_bad_enum_rejected():
    with pytest.raises(ConfigError):
        from_dict({"policy": {"on_mismatch": "explode"}})
    with pytest.raises(ConfigError):
        from_dict({"run": {"ckpt_format": "safetensors"}})
    with pytest.raises(ConfigError):
        from_dict({"platform": {"profile": "npu"}})


def test_type_coercion_is_strict():
    with pytest.raises(ConfigError, match="must be an integer"):
        from_dict({"identity": {"world_size": "2"}})
    with pytest.raises(ConfigError, match="must be a boolean"):
        from_dict({"platform": {"deterministic": 1}})


def test_custom_hooks_accepted():
    cfg = from_dict(
        {
            "run": {"framework": "custom:my.module:factory"},
            "adapters": {"backend": "custom:my.module:factory"},
        }
    )
    assert cfg.run.framework.startswith("custom:")


def test_topology_must_fit_world_size():
    with pytest.raises(ConfigError):
        from_dict({"identity": {"world_size": 1, "tp": 2}})


def test_missing_file(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")