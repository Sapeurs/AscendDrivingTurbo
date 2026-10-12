from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    num_layers: int = 0
    hidden_size: int = 0
    num_heads: int = 0
    kv_heads: int = 0
    ffn_hidden_size: int = 0
    vocab_size: int = 0
    max_position_embeddings: int = 0
    head_dim: int = 0
    num_key_value_groups: int = 0
    make_vocab_size_divisible_by: int = 128
    tie_word_embeddings: bool = False
    has_bias: bool = False
    has_qkv_bias: bool = False
    has_qk_norm: bool = False

    def __post_init__(self):
        if self.num_heads > 0:
            self.head_dim = self.hidden_size // self.num_heads
        if self.num_heads > 0 and self.kv_heads > 0:
            self.num_key_value_groups = self.num_heads // self.kv_heads

    @property
    def padded_vocab_size(self) -> int:
        pad = self.make_vocab_size_divisible_by
        if pad <= 0:
            return self.vocab_size
        remainder = self.vocab_size % pad
        if remainder == 0:
            return self.vocab_size
        return self.vocab_size + (pad - remainder)


@dataclass
class ConvertConfig:
    direction: str = "hf2mg"
    format: str = "sharded"
    tp: int = 1
    pp: int = 1
    input_dir: str = ""
    output_dir: str = ""
    model_config: Optional[ModelConfig] = None


@dataclass
class MappingSpec:
    family: str = ""
    arch: str = ""
    format: str = "sharded"
    tp: int = 1
    pp: int = 1
    mapping_module: str = ""
    extra: dict = field(default_factory=dict)


def _get_text_config(hf_config):
    """Extract the text sub-config from composite model configs (e.g. VLMs).

    For models like Qwen3-VL, the text config lives under ``text_config``.
    For standard models the top-level config already carries the LLM attrs.
    Works with both HF PretrainedConfig objects and plain dicts.
    """
    if isinstance(hf_config, dict):
        return hf_config.get("text_config", hf_config)
    text_config = getattr(hf_config, "text_config", None)
    if text_config is not None:
        return text_config
    return hf_config


def _config_attr(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _build_model_config(hf_config) -> ModelConfig:
    tc = _get_text_config(hf_config)

    num_heads = _config_attr(tc, "num_attention_heads", 0)
    kv_heads = _config_attr(tc, "num_key_value_heads", num_heads)
    ffn_hidden = _config_attr(tc, "intermediate_size", 0)
    vocab = _config_attr(tc, "vocab_size", 0)
    if vocab == 0:
        vocab = _config_attr(hf_config, "vocab_size", 0)
    max_pos = _config_attr(tc, "max_position_embeddings", 0)
    if max_pos == 0:
        max_pos = _config_attr(tc, "max_sequence_length", 0)
    has_bias = _config_attr(tc, "attention_bias", False) or _config_attr(tc, "bias", False)
    has_qkv_bias = _config_attr(tc, "attention_bias", False) or _config_attr(tc, "qkv_bias", False)
    tie_word_emb = _config_attr(hf_config, "tie_word_embeddings", False)

    return ModelConfig(
        num_layers=_config_attr(tc, "num_hidden_layers", 0),
        hidden_size=_config_attr(tc, "hidden_size", 0),
        num_heads=num_heads,
        kv_heads=kv_heads,
        ffn_hidden_size=ffn_hidden,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        tie_word_embeddings=tie_word_emb,
        has_bias=has_bias,
        has_qkv_bias=has_qkv_bias,
    )


def load_model_config_from_hf(hf_path: str) -> ModelConfig:
    import json

    config_path = Path(hf_path) / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            return _build_model_config(json.load(f))

    from transformers import AutoConfig
    hf_config = AutoConfig.from_pretrained(hf_path)
    return _build_model_config(hf_config)


def load_model_config_from_dict(d: dict) -> ModelConfig:
    return ModelConfig(**{k: v for k, v in d.items() if k in ModelConfig.__dataclass_fields__})


def load_mapping_yaml(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        return yaml.safe_load(f) or {}


def save_config_yaml(config: ModelConfig, path: str):
    import dataclasses
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = dataclasses.asdict(config)
    with open(p, "w") as f:
        yaml.dump(d, f, default_flow_style=False)
