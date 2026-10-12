from __future__ import annotations

import re
from typing import Dict

import torch

from ..config import ModelConfig
from ..registry import register_mapping
from .base import BaseMapping
from .llama_like import LlamaLikeMapping
from .utils import remap_hf_to_standard, remap_standard_to_hf


def _unfuse_qkv_shape_driven(qkv: torch.Tensor, kv_heads: int, head_dim: int):
    """Unfuse QKV by inferring Q size from tensor shape, not config.num_heads.

    Qwen3.5's config declares num_heads=8 but actual Q projection uses 16 heads.
    This function infers the correct Q size from the fused tensor's total dimension.
    """
    kv_size = kv_heads * head_dim
    q_size = qkv.shape[0] - 2 * kv_size
    q = qkv[:q_size].clone()
    k = qkv[q_size:q_size + kv_size].clone()
    v = qkv[q_size + kv_size:].clone()
    return q, k, v


@register_mapping("qwen3_5")
class Qwen3_5Mapping(BaseMapping):
    """Qwen3.5 mapping with hybrid attention (linear_attn + self_attn) and MTP.

    Inherits from LlamaLikeMapping for standard attention layers, but overrides:
    - Key prefix: model.language_model.* instead of model.*
    - QKV unfusing: shape-driven instead of config-driven
    - Extra passthrough: linear_attn, mtp, visual keys
    """

    def __init__(self):
        self._llama = LlamaLikeMapping()

    def hf_to_mg(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        mg_state: Dict[str, torch.Tensor] = {}

        embed_weight = state_dict.get("model.language_model.embed_tokens.weight")
        if embed_weight is not None:
            mg_state["embedding.word_embeddings.weight"] = embed_weight.clone()
            if config.tie_word_embeddings:
                mg_state["output_layer.weight"] = embed_weight.clone()

        norm_weight = state_dict.get("model.language_model.norm.weight")
        if norm_weight is not None:
            mg_state["decoder.final_layernorm.weight"] = norm_weight.clone()

        for key, tensor in state_dict.items():
            m = re.match(r"model\.language_model\.layers\.(\d+)\.linear_attn\.(.*)", key)
            if m:
                mg_key = f"decoder.layers.{m.group(1)}.linear_attn.{m.group(2)}"
                mg_state[mg_key] = tensor.clone()
                continue

            if key.startswith("model.visual."):
                mg_state[key] = tensor.clone()
                continue

            if key.startswith("mtp."):
                mg_state[key] = tensor.clone()
                continue

        for i in range(config.num_layers):
            hf_prefix = f"model.language_model.layers.{i}"
            mg_prefix = f"decoder.layers.{i}"

            input_ln = state_dict.get(f"{hf_prefix}.input_layernorm.weight")
            if input_ln is not None:
                mg_state[f"{mg_prefix}.input_layernorm.weight"] = input_ln.clone()

            q_w = state_dict.get(f"{hf_prefix}.self_attn.q_proj.weight")
            k_w = state_dict.get(f"{hf_prefix}.self_attn.k_proj.weight")
            v_w = state_dict.get(f"{hf_prefix}.self_attn.v_proj.weight")
            if q_w is not None and k_w is not None and v_w is not None:
                mg_state[f"{mg_prefix}.self_attention.linear_qkv.weight"] = torch.cat([q_w, k_w, v_w], dim=0)

            q_b = state_dict.get(f"{hf_prefix}.self_attn.q_proj.bias")
            k_b = state_dict.get(f"{hf_prefix}.self_attn.k_proj.bias")
            v_b = state_dict.get(f"{hf_prefix}.self_attn.v_proj.bias")
            if q_b is not None and k_b is not None and v_b is not None:
                mg_state[f"{mg_prefix}.self_attention.linear_qkv.bias"] = torch.cat([q_b, k_b, v_b], dim=0)

            o_w = state_dict.get(f"{hf_prefix}.self_attn.o_proj.weight")
            if o_w is not None:
                mg_state[f"{mg_prefix}.self_attention.linear_proj.weight"] = o_w.clone()

            o_b = state_dict.get(f"{hf_prefix}.self_attn.o_proj.bias")
            if o_b is not None:
                mg_state[f"{mg_prefix}.self_attention.linear_proj.bias"] = o_b.clone()

            q_norm = state_dict.get(f"{hf_prefix}.self_attn.q_norm.weight")
            if q_norm is not None:
                mg_state[f"{mg_prefix}.self_attention.q_layernorm.weight"] = q_norm.clone()

            k_norm = state_dict.get(f"{hf_prefix}.self_attn.k_norm.weight")
            if k_norm is not None:
                mg_state[f"{mg_prefix}.self_attention.k_layernorm.weight"] = k_norm.clone()

            post_ln = state_dict.get(f"{hf_prefix}.post_attention_layernorm.weight")
            if post_ln is not None:
                mg_state[f"{mg_prefix}.pre_mlp_layernorm.weight"] = post_ln.clone()

            gate_w = state_dict.get(f"{hf_prefix}.mlp.gate_proj.weight")
            up_w = state_dict.get(f"{hf_prefix}.mlp.up_proj.weight")
            if gate_w is not None and up_w is not None:
                mg_state[f"{mg_prefix}.mlp.linear_fc1.weight"] = torch.cat([gate_w, up_w], dim=0)

            down_w = state_dict.get(f"{hf_prefix}.mlp.down_proj.weight")
            if down_w is not None:
                mg_state[f"{mg_prefix}.mlp.linear_fc2.weight"] = down_w.clone()

        return mg_state

    def mg_to_hf(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        hf_state: Dict[str, torch.Tensor] = {}

        embed_weight = state_dict.get("embedding.word_embeddings.weight")
        if embed_weight is not None:
            hf_state["model.language_model.embed_tokens.weight"] = embed_weight.clone()

        norm_weight = state_dict.get("decoder.final_layernorm.weight")
        if norm_weight is not None:
            hf_state["model.language_model.norm.weight"] = norm_weight.clone()

        for key, tensor in state_dict.items():
            m = re.match(r"decoder\.layers\.(\d+)\.linear_attn\.(.*)", key)
            if m:
                hf_key = f"model.language_model.layers.{m.group(1)}.linear_attn.{m.group(2)}"
                hf_state[hf_key] = tensor.clone()
                continue

            if key.startswith("model.visual."):
                hf_state[key] = tensor.clone()
                continue

            if key.startswith("mtp."):
                hf_state[key] = tensor.clone()
                continue

        for i in range(config.num_layers):
            mg_prefix = f"decoder.layers.{i}"
            hf_prefix = f"model.language_model.layers.{i}"

            input_ln = state_dict.get(f"{mg_prefix}.input_layernorm.weight")
            if input_ln is not None:
                hf_state[f"{hf_prefix}.input_layernorm.weight"] = input_ln.clone()

            qkv_w = state_dict.get(f"{mg_prefix}.self_attention.linear_qkv.weight")
            if qkv_w is not None:
                q, k, v = _unfuse_qkv_shape_driven(qkv_w, config.kv_heads, config.head_dim)
                hf_state[f"{hf_prefix}.self_attn.q_proj.weight"] = q
                hf_state[f"{hf_prefix}.self_attn.k_proj.weight"] = k
                hf_state[f"{hf_prefix}.self_attn.v_proj.weight"] = v

            qkv_b = state_dict.get(f"{mg_prefix}.self_attention.linear_qkv.bias")
            if qkv_b is not None:
                q_b, k_b, v_b = _unfuse_qkv_shape_driven(qkv_b, config.kv_heads, config.head_dim)
                hf_state[f"{hf_prefix}.self_attn.q_proj.bias"] = q_b
                hf_state[f"{hf_prefix}.self_attn.k_proj.bias"] = k_b
                hf_state[f"{hf_prefix}.self_attn.v_proj.bias"] = v_b

            o_w = state_dict.get(f"{mg_prefix}.self_attention.linear_proj.weight")
            if o_w is not None:
                hf_state[f"{hf_prefix}.self_attn.o_proj.weight"] = o_w.clone()

            o_b = state_dict.get(f"{mg_prefix}.self_attention.linear_proj.bias")
            if o_b is not None:
                hf_state[f"{hf_prefix}.self_attn.o_proj.bias"] = o_b.clone()

            q_norm = state_dict.get(f"{mg_prefix}.self_attention.q_layernorm.weight")
            if q_norm is not None:
                hf_state[f"{hf_prefix}.self_attn.q_norm.weight"] = q_norm.clone()

            k_norm = state_dict.get(f"{mg_prefix}.self_attention.k_layernorm.weight")
            if k_norm is not None:
                hf_state[f"{hf_prefix}.self_attn.k_norm.weight"] = k_norm.clone()

            pre_mlp_ln = state_dict.get(f"{mg_prefix}.pre_mlp_layernorm.weight")
            if pre_mlp_ln is not None:
                hf_state[f"{hf_prefix}.post_attention_layernorm.weight"] = pre_mlp_ln.clone()

            fc1 = state_dict.get(f"{mg_prefix}.mlp.linear_fc1.weight")
            if fc1 is not None:
                ffn_hidden = config.ffn_hidden_size
                gate_w = fc1[:ffn_hidden, :].clone()
                up_w = fc1[ffn_hidden:, :].clone()
                hf_state[f"{hf_prefix}.mlp.gate_proj.weight"] = gate_w
                hf_state[f"{hf_prefix}.mlp.up_proj.weight"] = up_w

            fc2 = state_dict.get(f"{mg_prefix}.mlp.linear_fc2.weight")
            if fc2 is not None:
                hf_state[f"{hf_prefix}.mlp.down_proj.weight"] = fc2.clone()

        return hf_state
