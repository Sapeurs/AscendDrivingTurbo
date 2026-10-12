from __future__ import annotations

from typing import Dict

import torch

from ..config import ModelConfig
from ..registry import register_mapping
from .base import BaseMapping
from .llama_like import LlamaLikeMapping
from .utils import remap_hf_to_standard, remap_standard_to_hf


@register_mapping("qwen3_vl")
class Qwen3VLMapping(BaseMapping):
    def __init__(self):
        self._llama = LlamaLikeMapping()

    def hf_to_mg(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        visual = {k: v.clone() for k, v in state_dict.items() if k.startswith("model.visual.")}
        standard = remap_hf_to_standard(state_dict)
        mg_state = self._llama.hf_to_mg(standard, config)
        mg_state.update(visual)
        return mg_state

    def mg_to_hf(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        visual = {k: v.clone() for k, v in state_dict.items() if k.startswith("model.visual.")}
        llama_state = {k: v for k, v in state_dict.items() if not k.startswith("model.visual.")}
        standard_hf = self._llama.mg_to_hf(llama_state, config)
        hf_state = remap_standard_to_hf(standard_hf)
        hf_state.update(visual)
        return hf_state
