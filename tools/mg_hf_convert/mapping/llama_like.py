from __future__ import annotations

from typing import Dict

import torch

from ..config import ModelConfig
from ..registry import register_mapping
from .base import BaseMapping


def _fuse_qkv_hf_to_mg(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    config: ModelConfig,
) -> torch.Tensor:
    return torch.cat([q_weight, k_weight, v_weight], dim=0)


def _unfuse_qkv_mg_to_hf(
    qkv_weight: torch.Tensor,
    config: ModelConfig,
):
    num_heads = config.num_heads
    kv_heads = config.kv_heads
    head_dim = config.head_dim
    hidden_size = config.hidden_size

    q_size = num_heads * head_dim
    kv_size = kv_heads * head_dim

    q = qkv_weight[:q_size].clone()
    k = qkv_weight[q_size:q_size + kv_size].clone()
    v = qkv_weight[q_size + kv_size:].clone()
    return q, k, v


@register_mapping("llama_like")
class LlamaLikeMapping(BaseMapping):
    def fuse_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, config: ModelConfig) -> torch.Tensor:
        return _fuse_qkv_hf_to_mg(q, k, v, config)

    def defuse_qkv(self, qkv: torch.Tensor, config: ModelConfig):
        return _unfuse_qkv_mg_to_hf(qkv, config)

    def fuse_qkv_bias(self, q_bias: torch.Tensor, k_bias: torch.Tensor, v_bias: torch.Tensor, config: ModelConfig) -> torch.Tensor:
        return _fuse_qkv_hf_to_mg(q_bias, k_bias, v_bias, config)

    def fuse_mlp(self, gate_proj: torch.Tensor, up_proj: torch.Tensor) -> torch.Tensor:
        return torch.cat([gate_proj, up_proj], dim=0)

    def defuse_mlp(self, fc1: torch.Tensor):
        half = fc1.shape[0] // 2
        return fc1[:half].clone(), fc1[half:].clone()

    def fuse_mlp_down(self, down_proj: torch.Tensor) -> torch.Tensor:
        return down_proj.clone()

    def hf_to_mg_name(self, hf_key: str, config: ModelConfig) -> str:
        """Map a single HF key to its MG equivalent.
        For q/k/v proj keys, returns the fused qkv key (only on first encounter).
        For tied embeddings, both embed_tokens and lm_head map to word_embeddings.
        """
        import re
        if hf_key == "model.embed_tokens.weight":
            return "embedding.word_embeddings.weight"
        if hf_key == "lm_head.weight":
            if config.tie_word_embeddings:
                return "embedding.word_embeddings.weight"
            return "output_layer.weight"
        if hf_key == "model.norm.weight":
            return "decoder.final_layernorm.weight"
        m = re.match(r"model\.layers\.(\d+)\.(.*)", hf_key)
        if not m:
            return hf_key
        layer_idx = m.group(1)
        rest = m.group(2)
        mg_prefix = f"decoder.layers.{layer_idx}"
        if rest == "self_attn.q_proj.weight":
            return f"{mg_prefix}.self_attention.linear_qkv.weight"
        if rest == "self_attn.k_proj.weight":
            return f"{mg_prefix}.self_attention.linear_qkv.weight"
        if rest == "self_attn.v_proj.weight":
            return f"{mg_prefix}.self_attention.linear_qkv.weight"
        if rest == "self_attn.o_proj.weight":
            return f"{mg_prefix}.self_attention.linear_proj.weight"
        if rest == "self_attn.q_proj.bias":
            return f"{mg_prefix}.self_attention.linear_qkv.bias"
        if rest == "self_attn.k_proj.bias":
            return f"{mg_prefix}.self_attention.linear_qkv.bias"
        if rest == "self_attn.v_proj.bias":
            return f"{mg_prefix}.self_attention.linear_qkv.bias"
        if rest == "self_attn.o_proj.bias":
            return f"{mg_prefix}.self_attention.linear_proj.bias"
        if rest == "self_attn.q_norm.weight":
            return f"{mg_prefix}.self_attention.q_layernorm.weight"
        if rest == "self_attn.k_norm.weight":
            return f"{mg_prefix}.self_attention.k_layernorm.weight"
        if rest == "mlp.gate_proj.weight":
            return f"{mg_prefix}.mlp.linear_fc1.weight"
        if rest == "mlp.up_proj.weight":
            return f"{mg_prefix}.mlp.linear_fc1.weight"
        if rest == "mlp.down_proj.weight":
            return f"{mg_prefix}.mlp.linear_fc2.weight"
        if rest == "input_layernorm.weight":
            return f"{mg_prefix}.input_layernorm.weight"
        if rest == "post_attention_layernorm.weight":
            return f"{mg_prefix}.pre_mlp_layernorm.weight"
        return hf_key

    def mg_to_hf_name(self, mg_key: str, config: ModelConfig):
        import re
        if mg_key == "embedding.word_embeddings.weight":
            return ["model.embed_tokens.weight"]
        if mg_key == "output_layer.weight":
            return ["lm_head.weight"]
        if mg_key == "decoder.final_layernorm.weight":
            return ["model.norm.weight"]
        m = re.match(r"decoder\.layers\.(\d+)\.(.*)", mg_key)
        if not m:
            return [mg_key]
        layer_idx = m.group(1)
        rest = m.group(2)
        hf_prefix = f"model.layers.{layer_idx}"
        if rest == "self_attention.linear_qkv.weight":
            return [f"{hf_prefix}.self_attn.q_proj.weight",
                    f"{hf_prefix}.self_attn.k_proj.weight",
                    f"{hf_prefix}.self_attn.v_proj.weight"]
        if rest == "self_attention.linear_qkv.bias":
            return [f"{hf_prefix}.self_attn.q_proj.bias",
                    f"{hf_prefix}.self_attn.k_proj.bias",
                    f"{hf_prefix}.self_attn.v_proj.bias"]
        if rest == "self_attention.linear_proj.weight":
            return [f"{hf_prefix}.self_attn.o_proj.weight"]
        if rest == "self_attention.linear_proj.bias":
            return [f"{hf_prefix}.self_attn.o_proj.bias"]
        if rest == "self_attention.q_layernorm.weight":
            return [f"{hf_prefix}.self_attn.q_norm.weight"]
        if rest == "self_attention.k_layernorm.weight":
            return [f"{hf_prefix}.self_attn.k_norm.weight"]
        if rest == "mlp.linear_fc1.weight":
            return [f"{hf_prefix}.mlp.gate_proj.weight",
                    f"{hf_prefix}.mlp.up_proj.weight"]
        if rest == "mlp.linear_fc2.weight":
            return [f"{hf_prefix}.mlp.down_proj.weight"]
        if rest == "input_layernorm.weight":
            return [f"{hf_prefix}.input_layernorm.weight"]
        if rest == "pre_mlp_layernorm.weight":
            return [f"{hf_prefix}.post_attention_layernorm.weight"]
        return [mg_key]

    def hf_to_mg(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        mg_state: Dict[str, torch.Tensor] = {}

        embed_weight = state_dict.get("model.embed_tokens.weight")
        lm_head_weight = state_dict.get("lm_head.weight")

        if config.tie_word_embeddings:
            if embed_weight is not None:
                mg_state["embedding.word_embeddings.weight"] = embed_weight.clone()
            elif lm_head_weight is not None:
                mg_state["embedding.word_embeddings.weight"] = lm_head_weight.clone()
        else:
            if embed_weight is not None:
                mg_state["embedding.word_embeddings.weight"] = embed_weight.clone()
            if lm_head_weight is not None:
                mg_state["output_layer.weight"] = lm_head_weight.clone()

        for i in range(config.num_layers):
            prefix = f"model.layers.{i}"
            mg_prefix = f"decoder.layers.{i}"

            input_ln = state_dict.get(f"{prefix}.input_layernorm.weight")
            if input_ln is not None:
                mg_state[f"{mg_prefix}.input_layernorm.weight"] = input_ln.clone()

            q_proj_w = state_dict.get(f"{prefix}.self_attn.q_proj.weight")
            k_proj_w = state_dict.get(f"{prefix}.self_attn.k_proj.weight")
            v_proj_w = state_dict.get(f"{prefix}.self_attn.v_proj.weight")
            if q_proj_w is not None and k_proj_w is not None and v_proj_w is not None:
                fused_qkv = _fuse_qkv_hf_to_mg(q_proj_w, k_proj_w, v_proj_w, config)
                mg_state[f"{mg_prefix}.self_attention.linear_qkv.weight"] = fused_qkv

            q_proj_b = state_dict.get(f"{prefix}.self_attn.q_proj.bias")
            k_proj_b = state_dict.get(f"{prefix}.self_attn.k_proj.bias")
            v_proj_b = state_dict.get(f"{prefix}.self_attn.v_proj.bias")
            if q_proj_b is not None and k_proj_b is not None and v_proj_b is not None:
                fused_qkv_b = _fuse_qkv_hf_to_mg(q_proj_b, k_proj_b, v_proj_b, config)
                mg_state[f"{mg_prefix}.self_attention.linear_qkv.bias"] = fused_qkv_b

            o_proj_w = state_dict.get(f"{prefix}.self_attn.o_proj.weight")
            if o_proj_w is not None:
                mg_state[f"{mg_prefix}.self_attention.linear_proj.weight"] = o_proj_w.clone()

            if config.has_bias:
                o_proj_b = state_dict.get(f"{prefix}.self_attn.o_proj.bias")
                if o_proj_b is not None:
                    mg_state[f"{mg_prefix}.self_attention.linear_proj.bias"] = o_proj_b.clone()

            q_norm_w = state_dict.get(f"{prefix}.self_attn.q_norm.weight")
            if q_norm_w is not None:
                mg_state[f"{mg_prefix}.self_attention.q_layernorm.weight"] = q_norm_w.clone()

            k_norm_w = state_dict.get(f"{prefix}.self_attn.k_norm.weight")
            if k_norm_w is not None:
                mg_state[f"{mg_prefix}.self_attention.k_layernorm.weight"] = k_norm_w.clone()

            post_attn_ln = state_dict.get(f"{prefix}.post_attention_layernorm.weight")
            if post_attn_ln is not None:
                mg_state[f"{mg_prefix}.pre_mlp_layernorm.weight"] = post_attn_ln.clone()

            gate_w = state_dict.get(f"{prefix}.mlp.gate_proj.weight")
            up_w = state_dict.get(f"{prefix}.mlp.up_proj.weight")
            if gate_w is not None and up_w is not None:
                fc1 = torch.cat([gate_w, up_w], dim=0)
                mg_state[f"{mg_prefix}.mlp.linear_fc1.weight"] = fc1

            down_w = state_dict.get(f"{prefix}.mlp.down_proj.weight")
            if down_w is not None:
                mg_state[f"{mg_prefix}.mlp.linear_fc2.weight"] = down_w.clone()

        final_ln = state_dict.get("model.norm.weight")
        if final_ln is not None:
            mg_state["decoder.final_layernorm.weight"] = final_ln.clone()

        if config.tie_word_embeddings:
            if embed_weight is not None:
                mg_state["output_layer.weight"] = embed_weight.clone()
            elif lm_head_weight is not None:
                mg_state["output_layer.weight"] = lm_head_weight.clone()

        return mg_state

    def mg_to_hf(self, state_dict: Dict[str, torch.Tensor], config: ModelConfig) -> Dict[str, torch.Tensor]:
        hf_state: Dict[str, torch.Tensor] = {}

        embed_weight = state_dict.get("embedding.word_embeddings.weight")
        output_weight = state_dict.get("output_layer.weight")

        if embed_weight is not None:
            hf_state["model.embed_tokens.weight"] = embed_weight.clone()

        if config.tie_word_embeddings:
            pass
        else:
            if output_weight is not None:
                hf_state["lm_head.weight"] = output_weight.clone()

        for i in range(config.num_layers):
            mg_prefix = f"decoder.layers.{i}"
            prefix = f"model.layers.{i}"

            input_ln = state_dict.get(f"{mg_prefix}.input_layernorm.weight")
            if input_ln is not None:
                hf_state[f"{prefix}.input_layernorm.weight"] = input_ln.clone()

            qkv_w = state_dict.get(f"{mg_prefix}.self_attention.linear_qkv.weight")
            if qkv_w is not None:
                q, k, v = _unfuse_qkv_mg_to_hf(qkv_w, config)
                hf_state[f"{prefix}.self_attn.q_proj.weight"] = q
                hf_state[f"{prefix}.self_attn.k_proj.weight"] = k
                hf_state[f"{prefix}.self_attn.v_proj.weight"] = v

            qkv_b = state_dict.get(f"{mg_prefix}.self_attention.linear_qkv.bias")
            if qkv_b is not None:
                q_b, k_b, v_b = _unfuse_qkv_mg_to_hf(qkv_b, config)
                hf_state[f"{prefix}.self_attn.q_proj.bias"] = q_b
                hf_state[f"{prefix}.self_attn.k_proj.bias"] = k_b
                hf_state[f"{prefix}.self_attn.v_proj.bias"] = v_b

            o_proj_w = state_dict.get(f"{mg_prefix}.self_attention.linear_proj.weight")
            if o_proj_w is not None:
                hf_state[f"{prefix}.self_attn.o_proj.weight"] = o_proj_w.clone()

            if config.has_bias:
                o_proj_b = state_dict.get(f"{mg_prefix}.self_attention.linear_proj.bias")
                if o_proj_b is not None:
                    hf_state[f"{prefix}.self_attn.o_proj.bias"] = o_proj_b.clone()

            q_norm_w = state_dict.get(f"{mg_prefix}.self_attention.q_layernorm.weight")
            if q_norm_w is not None:
                hf_state[f"{prefix}.self_attn.q_norm.weight"] = q_norm_w.clone()

            k_norm_w = state_dict.get(f"{mg_prefix}.self_attention.k_layernorm.weight")
            if k_norm_w is not None:
                hf_state[f"{prefix}.self_attn.k_norm.weight"] = k_norm_w.clone()

            pre_mlp_ln = state_dict.get(f"{mg_prefix}.pre_mlp_layernorm.weight")
            if pre_mlp_ln is not None:
                hf_state[f"{prefix}.post_attention_layernorm.weight"] = pre_mlp_ln.clone()

            fc1 = state_dict.get(f"{mg_prefix}.mlp.linear_fc1.weight")
            if fc1 is not None:
                ffn_hidden = config.ffn_hidden_size
                gate_w = fc1[:ffn_hidden, :].clone()
                up_w = fc1[ffn_hidden:, :].clone()
                hf_state[f"{prefix}.mlp.gate_proj.weight"] = gate_w
                hf_state[f"{prefix}.mlp.up_proj.weight"] = up_w

            fc2 = state_dict.get(f"{mg_prefix}.mlp.linear_fc2.weight")
            if fc2 is not None:
                hf_state[f"{prefix}.mlp.down_proj.weight"] = fc2.clone()

        final_ln = state_dict.get("decoder.final_layernorm.weight")
        if final_ln is not None:
            hf_state["model.norm.weight"] = final_ln.clone()

        return hf_state
