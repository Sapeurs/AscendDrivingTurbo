import torch
import pytest
import numpy as np

from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
from mg_hf_convert.config import ModelConfig


class TestQKVFusion:
    def test_qkv_fusion_gqa(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        q = torch.randn(num_heads * head_dim, hidden_size)
        k = torch.randn(kv_heads * head_dim, hidden_size)
        v = torch.randn(kv_heads * head_dim, hidden_size)
        
        qkv = mapping.fuse_qkv(q, k, v, tiny_gqa_untied_config)
        
        expected_shape = ((num_heads + 2 * kv_heads) * head_dim, hidden_size)
        assert qkv.shape == expected_shape
        
        q_out = qkv[:num_heads * head_dim]
        k_out = qkv[num_heads * head_dim:(num_heads + kv_heads) * head_dim]
        v_out = qkv[(num_heads + kv_heads) * head_dim:]
        
        assert torch.allclose(q_out, q, atol=1e-6)
        assert torch.allclose(k_out, k, atol=1e-6)
        assert torch.allclose(v_out, v, atol=1e-6)

    def test_qkv_fusion_mha(self, tiny_mha_tied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_mha_tied_config.hidden_size
        num_heads = tiny_mha_tied_config.num_heads
        kv_heads = tiny_mha_tied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        q = torch.randn(num_heads * head_dim, hidden_size)
        k = torch.randn(kv_heads * head_dim, hidden_size)
        v = torch.randn(kv_heads * head_dim, hidden_size)
        
        qkv = mapping.fuse_qkv(q, k, v, tiny_mha_tied_config)
        
        expected_shape = ((num_heads + 2 * kv_heads) * head_dim, hidden_size)
        assert qkv.shape == expected_shape

    def test_qkv_fusion_with_bias(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        q_bias = torch.randn(num_heads * head_dim)
        k_bias = torch.randn(kv_heads * head_dim)
        v_bias = torch.randn(kv_heads * head_dim)
        
        qkv_bias = mapping.fuse_qkv_bias(q_bias, k_bias, v_bias, tiny_gqa_untied_config)
        
        expected_shape = ((num_heads + 2 * kv_heads) * head_dim,)
        assert qkv_bias.shape == expected_shape
        
        q_out = qkv_bias[:num_heads * head_dim]
        k_out = qkv_bias[num_heads * head_dim:(num_heads + kv_heads) * head_dim]
        v_out = qkv_bias[(num_heads + kv_heads) * head_dim:]
        
        assert torch.allclose(q_out, q_bias, atol=1e-6)
        assert torch.allclose(k_out, k_bias, atol=1e-6)
        assert torch.allclose(v_out, v_bias, atol=1e-6)

    def test_qkv_defusion_gqa(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        q = torch.randn(num_heads * head_dim, hidden_size)
        k = torch.randn(kv_heads * head_dim, hidden_size)
        v = torch.randn(kv_heads * head_dim, hidden_size)
        
        qkv = mapping.fuse_qkv(q, k, v, tiny_gqa_untied_config)
        q2, k2, v2 = mapping.defuse_qkv(qkv, tiny_gqa_untied_config)
        
        assert torch.allclose(q, q2, atol=1e-6)
        assert torch.allclose(k, k2, atol=1e-6)
        assert torch.allclose(v, v2, atol=1e-6)

    def test_qkv_defusion_mha(self, tiny_mha_tied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_mha_tied_config.hidden_size
        num_heads = tiny_mha_tied_config.num_heads
        kv_heads = tiny_mha_tied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        q = torch.randn(num_heads * head_dim, hidden_size)
        k = torch.randn(kv_heads * head_dim, hidden_size)
        v = torch.randn(kv_heads * head_dim, hidden_size)
        
        qkv = mapping.fuse_qkv(q, k, v, tiny_mha_tied_config)
        q2, k2, v2 = mapping.defuse_qkv(qkv, tiny_mha_tied_config)
        
        assert torch.allclose(q, q2, atol=1e-6)
        assert torch.allclose(k, k2, atol=1e-6)
        assert torch.allclose(v, v2, atol=1e-6)

    def test_qkv_roundtrip_bit_exact(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        torch.manual_seed(42)
        q = torch.randn(num_heads * head_dim, hidden_size)
        k = torch.randn(kv_heads * head_dim, hidden_size)
        v = torch.randn(kv_heads * head_dim, hidden_size)
        
        qkv = mapping.fuse_qkv(q, k, v, tiny_gqa_untied_config)
        q2, k2, v2 = mapping.defuse_qkv(qkv, tiny_gqa_untied_config)
        
        assert torch.equal(q, q2)
        assert torch.equal(k, k2)
        assert torch.equal(v, v2)


class TestMLPFusion:
    def test_mlp_fusion(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        ffn_hidden_size = tiny_gqa_untied_config.ffn_hidden_size
        
        gate_proj = torch.randn(ffn_hidden_size, hidden_size)
        up_proj = torch.randn(ffn_hidden_size, hidden_size)
        
        fc1 = mapping.fuse_mlp(gate_proj, up_proj)
        
        expected_shape = (2 * ffn_hidden_size, hidden_size)
        assert fc1.shape == expected_shape
        
        gate_out = fc1[:ffn_hidden_size]
        up_out = fc1[ffn_hidden_size:]
        
        assert torch.allclose(gate_out, gate_proj, atol=1e-6)
        assert torch.allclose(up_out, up_proj, atol=1e-6)

    def test_mlp_defusion(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        ffn_hidden_size = tiny_gqa_untied_config.ffn_hidden_size
        
        gate_proj = torch.randn(ffn_hidden_size, hidden_size)
        up_proj = torch.randn(ffn_hidden_size, hidden_size)
        
        fc1 = mapping.fuse_mlp(gate_proj, up_proj)
        gate2, up2 = mapping.defuse_mlp(fc1)
        
        assert torch.allclose(gate_proj, gate2, atol=1e-6)
        assert torch.allclose(up_proj, up2, atol=1e-6)

    def test_mlp_down_proj(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        hidden_size = tiny_gqa_untied_config.hidden_size
        ffn_hidden_size = tiny_gqa_untied_config.ffn_hidden_size
        
        down_proj = torch.randn(hidden_size, ffn_hidden_size)
        fc2 = mapping.fuse_mlp_down(down_proj)
        
        assert fc2.shape == down_proj.shape
        assert torch.allclose(fc2, down_proj, atol=1e-6)


class TestNameRemapping:
    def test_hf_to_mg_name_mapping(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        
        hf_keys = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        
        mg_keys = [mapping.hf_to_mg_name(k, tiny_gqa_untied_config) for k in hf_keys]
        
        assert "decoder.layers.0.self_attention.linear_qkv.weight" in mg_keys
        assert "decoder.layers.0.self_attention.linear_proj.weight" in mg_keys
        assert "decoder.layers.0.mlp.linear_fc1.weight" in mg_keys
        assert "decoder.layers.0.mlp.linear_fc2.weight" in mg_keys
        assert "embedding.word_embeddings.weight" in mg_keys
        assert "output_layer.weight" in mg_keys

    def test_mg_to_hf_name_mapping(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        
        mg_keys = [
            "embedding.word_embeddings.weight",
            "decoder.layers.0.self_attention.linear_qkv.weight",
            "decoder.layers.0.self_attention.linear_proj.weight",
            "decoder.layers.0.mlp.linear_fc1.weight",
            "decoder.layers.0.mlp.linear_fc2.weight",
            "decoder.layers.0.input_layernorm.weight",
            "decoder.layers.0.post_attention_layernorm.weight",
            "decoder.final_layernorm.weight",
            "output_layer.weight",
        ]
        
        hf_keys = []
        for k in mg_keys:
            result = mapping.mg_to_hf_name(k, tiny_gqa_untied_config)
            if isinstance(result, list):
                hf_keys.extend(result)
            else:
                hf_keys.append(result)
        
        assert "model.embed_tokens.weight" in hf_keys
        assert "model.layers.0.self_attn.q_proj.weight" in hf_keys
        assert "model.layers.0.self_attn.k_proj.weight" in hf_keys
        assert "model.layers.0.self_attn.v_proj.weight" in hf_keys
        assert "model.layers.0.self_attn.o_proj.weight" in hf_keys
        assert "model.layers.0.mlp.gate_proj.weight" in hf_keys
        assert "model.layers.0.mlp.up_proj.weight" in hf_keys
        assert "model.layers.0.mlp.down_proj.weight" in hf_keys
        assert "lm_head.weight" in hf_keys

    def test_full_roundtrip_name_mapping(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        
        original_hf_keys = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        
        mg_keys = [mapping.hf_to_mg_name(k, tiny_gqa_untied_config) for k in original_hf_keys]
        reconstructed_hf_keys = []
        for k in mg_keys:
            result = mapping.mg_to_hf_name(k, tiny_gqa_untied_config)
            if isinstance(result, list):
                reconstructed_hf_keys.extend(result)
            else:
                reconstructed_hf_keys.append(result)
        
        assert set(original_hf_keys) == set(reconstructed_hf_keys)


class TestWeightTying:
    def test_tied_embeddings_handling(self, tiny_mha_tied_config):
        mapping = LlamaLikeMapping()
        
        assert tiny_mha_tied_config.tie_word_embeddings is True
        
        hf_key_embed = "model.embed_tokens.weight"
        hf_key_lm_head = "lm_head.weight"
        
        mg_key_embed = mapping.hf_to_mg_name(hf_key_embed, tiny_mha_tied_config)
        mg_key_lm_head = mapping.hf_to_mg_name(hf_key_lm_head, tiny_mha_tied_config)
        
        assert mg_key_embed == mg_key_lm_head

    def test_untied_embeddings_handling(self, tiny_gqa_untied_config):
        mapping = LlamaLikeMapping()
        
        assert tiny_gqa_untied_config.tie_word_embeddings is False
        
        hf_key_embed = "model.embed_tokens.weight"
        hf_key_lm_head = "lm_head.weight"
        
        mg_key_embed = mapping.hf_to_mg_name(hf_key_embed, tiny_gqa_untied_config)
        mg_key_lm_head = mapping.hf_to_mg_name(hf_key_lm_head, tiny_gqa_untied_config)
        
        assert mg_key_embed != mg_key_lm_head
