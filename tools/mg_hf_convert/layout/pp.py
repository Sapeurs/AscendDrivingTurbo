from __future__ import annotations

from typing import Dict, List, Tuple

from ..config import ModelConfig


def _compute_layer_distribution(num_layers: int, pp_size: int) -> List[int]:
    if pp_size == 1:
        return [num_layers]
    base = num_layers // pp_size
    remainder = num_layers % pp_size
    distribution = []
    for i in range(pp_size):
        if i < remainder:
            distribution.append(base + 1)
        else:
            distribution.append(base)
    return distribution


def _get_layer_range(pp_rank: int, pp_size: int, num_layers: int) -> Tuple[int, int]:
    distribution = _compute_layer_distribution(num_layers, pp_size)
    start = sum(distribution[:pp_rank])
    end = start + distribution[pp_rank]
    return start, end


def split_pipeline(
    layers: Dict[str, "torch.Tensor"],
    pp_size: int,
    num_layers: int,
) -> List[Dict[str, "torch.Tensor"]]:
    if pp_size == 1:
        return [dict(layers)]

    distribution = _compute_layer_distribution(num_layers, pp_size)
    stages: List[Dict[str, "torch.Tensor"]] = []

    layer_keys = sorted(
        [k for k in layers if k.startswith("layer_")],
        key=lambda k: int(k.split("_")[1])
    )

    idx = 0
    for stage_idx in range(pp_size):
        stage: Dict[str, "torch.Tensor"] = {}
        n = distribution[stage_idx]
        for i in range(n):
            if idx < len(layer_keys):
                key = layer_keys[idx]
                stage[key] = layers[key]
                idx += 1
        for k, v in layers.items():
            if k not in stage and not k.startswith("layer_"):
                stage[k] = v
        stages.append(stage)

    return stages


def split_pipeline_state_dict(
    state_dict: Dict[str, "torch.Tensor"],
    pp_rank: int,
    pp_size: int,
    config: "ModelConfig",
) -> Dict[str, "torch.Tensor"]:
    if pp_size == 1:
        return dict(state_dict)

    layer_start, layer_end = _get_layer_range(pp_rank, pp_size, config.num_layers)
    result: Dict[str, "torch.Tensor"] = {}

    is_first_stage = pp_rank == 0
    is_last_stage = pp_rank == pp_size - 1

    for key, tensor in state_dict.items():
        if key.startswith("embedding."):
            if is_first_stage:
                result[key] = tensor
            continue

        if key.startswith("decoder.final_layernorm.") or key.startswith("output_layer."):
            if is_last_stage:
                result[key] = tensor
            continue

        if key.startswith("decoder.layers."):
            parts = key.split(".")
            layer_idx = int(parts[2])
            if layer_start <= layer_idx < layer_end:
                result[key] = tensor
            continue

        result[key] = tensor

    return result


def gather_pipeline(
    stages: List[Dict[str, "torch.Tensor"]],
) -> Dict[str, "torch.Tensor"]:
    result: Dict[str, "torch.Tensor"] = {}
    for stage in stages:
        result.update(stage)
    return result


def gather_pipeline_stages(
    stages: List[Dict[str, "torch.Tensor"]],
    config: "ModelConfig",
) -> Dict[str, "torch.Tensor"]:
    result: Dict[str, "torch.Tensor"] = {}
    for stage in stages:
        result.update(stage)
    return result


def validate_pp_config(pp_size: int, num_layers: int) -> bool:
    if pp_size < 1:
        return False
    if pp_size > num_layers:
        return False
    return True
