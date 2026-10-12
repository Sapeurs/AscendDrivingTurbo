from __future__ import annotations

from typing import Dict, List, Optional

import torch

from ..config import ModelConfig

COLUMN_PARALLEL_LAYERS = {"linear_qkv", "linear_fc1", "word_embeddings", "output_layer"}
ROW_PARALLEL_LAYERS = {"linear_proj", "linear_fc2"}


def _is_column_parallel_key(key: str) -> bool:
    patterns = {
        "self_attention.linear_qkv.weight",
        "self_attention.linear_qkv.bias",
        "mlp.linear_fc1.weight",
        "embedding.word_embeddings.weight",
        "output_layer.weight",
    }
    return any(key.endswith(p) for p in patterns)


def _is_row_parallel_key(key: str) -> bool:
    patterns = {
        "self_attention.linear_proj.weight",
        "mlp.linear_fc2.weight",
    }
    return any(key.endswith(p) for p in patterns)


def _split_qkv_by_group(tensor: torch.Tensor, tp_size: int, config: ModelConfig) -> List[torch.Tensor]:
    num_groups = config.kv_heads
    heads_per_group = config.num_heads // config.kv_heads
    head_dim = config.head_dim

    if tensor.dim() == 1:
        total_size = tensor.shape[0]
        chunk_size = total_size // tp_size
        return [tensor[r * chunk_size:(r + 1) * chunk_size].clone() for r in range(tp_size)]

    if num_groups % tp_size != 0:
        dim0 = tensor.shape[0]
        chunk = dim0 // tp_size
        return [tensor[r * chunk:(r + 1) * chunk].clone() for r in range(tp_size)]

    hidden = tensor.shape[1]
    expected_rows = num_groups * (heads_per_group + 2) * head_dim
    if tensor.shape[0] != expected_rows:
        dim0 = tensor.shape[0]
        chunk = dim0 // tp_size
        return [tensor[r * chunk:(r + 1) * chunk].clone() for r in range(tp_size)]

    view = tensor.view(num_groups, heads_per_group + 2, head_dim, hidden)
    groups_per_tp = num_groups // tp_size
    shards = []
    for r in range(tp_size):
        start = r * groups_per_tp
        end = start + groups_per_tp
        shard = view[start:end].reshape(-1, hidden)
        shards.append(shard.clone())
    return shards


def split_tensor_parallel(
    tensor: torch.Tensor,
    tp_size: int,
    dim: int = 0,
    layer_type: str = "",
    config: Optional[ModelConfig] = None,
) -> List[torch.Tensor]:
    if tp_size == 1:
        return [tensor.clone()]

    if layer_type == "linear_qkv" and config is not None:
        return _split_qkv_by_group(tensor, tp_size, config)

    if layer_type in COLUMN_PARALLEL_LAYERS:
        dim0 = tensor.shape[0]
        chunk = dim0 // tp_size
        return [tensor[r * chunk:(r + 1) * chunk].clone() for r in range(tp_size)]

    if layer_type in ROW_PARALLEL_LAYERS:
        dim1 = tensor.shape[1]
        chunk = dim1 // tp_size
        return [tensor[:, r * chunk:(r + 1) * chunk].clone() for r in range(tp_size)]

    return [tensor.clone() for _ in range(tp_size)]


def gather_tensor_parallel(
    shards: List[torch.Tensor],
    dim: int = 0,
    layer_type: str = "",
    config: Optional[ModelConfig] = None,
) -> torch.Tensor:
    if len(shards) == 1:
        return shards[0].clone()

    if layer_type == "linear_qkv" and config is not None:
        tp_size = len(shards)
        num_groups = config.kv_heads
        if num_groups % tp_size != 0:
            return torch.cat(shards, dim=0).clone()
        heads_per_group = config.num_heads // config.kv_heads
        head_dim = config.head_dim
        hidden = shards[0].shape[1]
        groups_per_tp = num_groups // tp_size
        reshaped = [s.view(groups_per_tp, heads_per_group + 2, head_dim, hidden) for s in shards]
        full = torch.cat(reshaped, dim=0)
        return full.reshape(-1, hidden).clone()

    if layer_type in COLUMN_PARALLEL_LAYERS:
        return torch.cat(shards, dim=0).clone()

    if layer_type in ROW_PARALLEL_LAYERS:
        return torch.cat(shards, dim=1).clone()

    return shards[0].clone()


def split_tensor_parallel_by_key(
    key: str,
    tensor: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    config: Optional[ModelConfig] = None,
) -> torch.Tensor:
    if tp_size == 1:
        return tensor.clone()

    full_copy_suffixes = {
        ".input_layernorm.weight",
        ".pre_mlp_layernorm.weight",
        "decoder.final_layernorm.weight",
        "self_attention.q_layernorm.weight",
        "self_attention.k_layernorm.weight",
    }
    if any(key.endswith(s) for s in full_copy_suffixes):
        return tensor.clone()

    if "linear_qkv" in key and config is not None:
        shards = _split_qkv_by_group(tensor, tp_size, config)
        return shards[tp_rank]

    if _is_column_parallel_key(key):
        dim0 = tensor.shape[0]
        chunk = dim0 // tp_size
        return tensor[tp_rank * chunk:(tp_rank + 1) * chunk].clone()

    if _is_row_parallel_key(key):
        dim1 = tensor.shape[1]
        chunk = dim1 // tp_size
        return tensor[:, tp_rank * chunk:(tp_rank + 1) * chunk].clone()

    return tensor.clone()


def gather_tensor_parallel_by_key(
    key: str,
    shards: List[torch.Tensor],
    config: Optional[ModelConfig] = None,
) -> torch.Tensor:
    if len(shards) == 1:
        return shards[0].clone()

    full_copy_suffixes = {
        ".input_layernorm.weight",
        ".pre_mlp_layernorm.weight",
        "decoder.final_layernorm.weight",
        "self_attention.q_layernorm.weight",
        "self_attention.k_layernorm.weight",
    }
    if any(key.endswith(s) for s in full_copy_suffixes):
        return shards[0].clone()

    if "linear_qkv" in key and config is not None:
        tp_size = len(shards)
        kv_heads = config.kv_heads
        head_dim = config.head_dim
        hidden = shards[0].shape[1]
        
        # Infer actual Q heads from tensor shape (shape-driven, not config-driven)
        # Qwen3.5's config declares num_heads=8 but actual Q projection uses 16 heads
        shard_size = shards[0].shape[0]
        kv_size_per_tp = (kv_heads // tp_size) * head_dim
        q_size_per_tp = shard_size - 2 * kv_size_per_tp
        actual_q_heads_per_tp = q_size_per_tp // head_dim
        actual_q_heads = actual_q_heads_per_tp * tp_size
        
        # Use actual Q heads for gather logic
        num_groups = kv_heads
        heads_per_group = actual_q_heads // kv_heads
        groups_per_tp = num_groups // tp_size
        reshaped = [s.view(groups_per_tp, heads_per_group + 2, head_dim, hidden) for s in shards]
        full = torch.cat(reshaped, dim=0)
        return full.reshape(-1, hidden).clone()

    if _is_column_parallel_key(key):
        return torch.cat(shards, dim=0).clone()

    if _is_row_parallel_key(key):
        return torch.cat(shards, dim=1).clone()

    return shards[0].clone()
