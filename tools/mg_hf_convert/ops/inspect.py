from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch


def _infer_model_params_from_keys(keys: List[str]) -> dict:
    params = {}

    layer_indices = set()
    for key in keys:
        match = re.match(r"decoder\.layers\.(\d+)\.", key)
        if match:
            layer_indices.add(int(match.group(1)))
        match2 = re.match(r"model\.layers\.(\d+)\.", key)
        if match2:
            layer_indices.add(int(match2.group(1)))

    if layer_indices:
        params["num_layers"] = max(layer_indices) + 1

    return params


def inspect_checkpoint(path: str) -> dict:
    p = Path(path)

    if not p.exists():
        print(f"Error: path does not exist: {path}", file=sys.stderr)
        sys.exit(3)

    if (p / "metadata.json").exists():
        return _inspect_sharded(path)

    if p.is_dir():
        for entry in p.iterdir():
            if entry.is_dir() and entry.name.startswith("mp_rank_"):
                return _inspect_legacy(path)

    if (p / "config.json").exists():
        return _inspect_hf(path)

    print(f"Error: cannot detect format at {path}", file=sys.stderr)
    sys.exit(3)


def _inspect_sharded(path: str) -> dict:
    p = Path(path)
    meta_path = p / "metadata.json"

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    tp = metadata.get("tp_size", 1)
    pp = metadata.get("pp_size", 1)
    tensor_names = list(set(e["tensor_name"] for e in metadata.get("tensors", [])))

    params = _infer_model_params_from_keys(tensor_names)

    for entry in metadata.get("tensors", []):
        name = entry["tensor_name"]
        shape = entry.get("global_shape", [])
        if "word_embeddings" in name and len(shape) >= 1:
            params["vocab_size"] = shape[0]
            if len(shape) >= 2:
                params["hidden_size"] = shape[1]
        if "linear_qkv" in name and len(shape) >= 2:
            params["qkv_shape"] = shape

    result = {"format": "sharded", "tp": tp, "pp": pp, "num_tensors": len(tensor_names)}
    result.update(params)
    result["sample_keys"] = sorted(tensor_names)[:20]
    return result


def _inspect_legacy(path: str) -> dict:
    p = Path(path)
    tp_ranks = set()
    pp_ranks = set()

    for entry in p.iterdir():
        if entry.is_dir() and entry.name.startswith("mp_rank_"):
            parts = entry.name.replace("mp_rank_", "").split("_")
            if len(parts) == 2:
                tp_ranks.add(int(parts[0]))
                pp_ranks.add(int(parts[1]))

    tp = max(tp_ranks) + 1 if tp_ranks else 1
    pp = max(pp_ranks) + 1 if pp_ranks else 1

    sample_file = None
    for entry in sorted(p.iterdir()):
        if entry.is_dir() and entry.name.startswith("mp_rank_"):
            candidate = entry / "model.pt"
            if candidate.exists():
                sample_file = candidate
                break

    keys = []
    if sample_file:
        sd = torch.load(sample_file, map_location="cpu", weights_only=True)
        keys = list(sd.keys())

    params = _infer_model_params_from_keys(keys)

    result = {"format": "legacy", "tp": tp, "pp": pp, "num_tensors": len(keys)}
    result.update(params)
    result["sample_keys"] = keys[:20]
    return result


def _inspect_hf(path: str) -> dict:
    from ..config import load_model_config_from_hf

    try:
        config = load_model_config_from_hf(path)
        return {
            "format": "hf",
            "num_layers": config.num_layers,
            "hidden_size": config.hidden_size,
            "num_heads": config.num_heads,
            "kv_heads": config.kv_heads,
            "ffn_hidden_size": config.ffn_hidden_size,
            "vocab_size": config.vocab_size,
        }
    except Exception as e:
        print(f"Error: failed to load config from {path}: {e}", file=sys.stderr)
        sys.exit(3)
