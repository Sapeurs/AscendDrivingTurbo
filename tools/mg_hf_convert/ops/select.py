from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import ModelConfig, load_mapping_yaml
from ..registry import list_architectures, get_mapping


def select_mapping(
    family: str,
    mapping_yaml_path: str,
    model_name: Optional[str] = None,
) -> dict:
    yaml_data = load_mapping_yaml(mapping_yaml_path)
    families = yaml_data.get("families", {})

    if family not in families:
        for fam_name, fam_cfg in families.items():
            aliases = fam_cfg.get("aliases", [])
            if family in aliases:
                family = fam_name
                break
        else:
            raise KeyError(f"Family '{family}' not found in {mapping_yaml_path}")

    family_config = families[family]
    arch = family_config.get("arch", family)
    mapping_module = family_config.get("mapping_module", arch)
    spec = family_config.get("spec", {})
    strategy = family_config.get("strategy", {})

    result = {
        "family": family,
        "arch": arch,
        "mapping_module": mapping_module,
        "spec": spec,
        "strategy": strategy,
        "model_config": None,
    }

    if model_name is not None:
        models = family_config.get("models", [])
        for model_entry in models:
            if model_entry.get("name") == model_name:
                result["model_config"] = ModelConfig(
                    num_layers=model_entry.get("num_layers", 0),
                    hidden_size=model_entry.get("hidden_size", 0),
                    num_heads=model_entry.get("num_heads", 0),
                    kv_heads=model_entry.get("kv_heads", 0),
                    ffn_hidden_size=model_entry.get("ffn_hidden_size", 0),
                    vocab_size=model_entry.get("vocab_size", 0),
                    tie_word_embeddings=model_entry.get("tied_embeddings", False),
                    make_vocab_size_divisible_by=spec.get("make_vocab_size_divisible_by", 128),
                )
                break

    available = list_architectures()
    if arch and arch not in available:
        raise KeyError(f"Architecture '{arch}' not registered. Available: {available}")

    return result
