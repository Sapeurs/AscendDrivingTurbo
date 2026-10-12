from __future__ import annotations

from typing import Dict

import torch


def remap_hf_to_standard(hf_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remap HF keys from VLM prefix (model.language_model.*) to standard prefix (model.*).

    Used by Qwen3-VL and Qwen3.5 mappings to normalize key prefixes before
    delegating to LlamaLikeMapping.
    """
    standard: Dict[str, torch.Tensor] = {}
    for key, tensor in hf_state.items():
        if key.startswith("model.language_model."):
            standard_key = "model." + key[len("model.language_model."):]
            standard[standard_key] = tensor
        else:
            standard[key] = tensor
    return standard


def remap_standard_to_hf(standard_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remap HF keys from standard prefix (model.*) back to VLM prefix (model.language_model.*).

    Used by Qwen3-VL and Qwen3.5 mappings to restore original key prefixes after
    LlamaLikeMapping produces standard-format keys.
    """
    hf: Dict[str, torch.Tensor] = {}
    for key, tensor in standard_state.items():
        if key.startswith("model."):
            hf_key = "model.language_model." + key[len("model."):]
            hf[hf_key] = tensor
        else:
            hf[key] = tensor
    return hf
