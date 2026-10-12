import torch
import pytest
import numpy as np

from mg_hf_convert.layout.tp import split_tensor_parallel, gather_tensor_parallel
from mg_hf_convert.layout.pp import split_pipeline, gather_pipeline
from mg_hf_convert.layout.vocab import pad_vocab, crop_vocab
from mg_hf_convert.config import ModelConfig


class TestTensorParallelSplit:
    def test_tp_column_split_linear_qkv(self, tiny_gqa_untied_config):
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        qkv = torch.randn((num_heads + 2 * kv_heads) * head_dim, hidden_size)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(qkv, tp_size, dim=0, layer_type="linear_qkv", config=tiny_gqa_untied_config)
            assert len(shards) == tp_size
            
            total_rows = sum(s.shape[0] for s in shards)
            assert total_rows == qkv.shape[0]

    def test_tp_column_split_linear_fc1(self, tiny_gqa_untied_config):
        hidden_size = tiny_gqa_untied_config.hidden_size
        ffn_hidden_size = tiny_gqa_untied_config.ffn_hidden_size
        
        fc1 = torch.randn(2 * ffn_hidden_size, hidden_size)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(fc1, tp_size, dim=0, layer_type="linear_fc1", config=tiny_gqa_untied_config)
            assert len(shards) == tp_size
            
            total_rows = sum(s.shape[0] for s in shards)
            assert total_rows == fc1.shape[0]

    def test_tp_column_split_word_embeddings(self, tiny_gqa_untied_config):
        vocab_size = tiny_gqa_untied_config.padded_vocab_size
        hidden_size = tiny_gqa_untied_config.hidden_size
        
        embed = torch.randn(vocab_size, hidden_size)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(embed, tp_size, dim=0, layer_type="word_embeddings", config=tiny_gqa_untied_config)
            assert len(shards) == tp_size
            
            total_rows = sum(s.shape[0] for s in shards)
            assert total_rows == embed.shape[0]

    def test_tp_row_split_linear_proj(self, tiny_gqa_untied_config):
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        head_dim = hidden_size // num_heads
        
        proj = torch.randn(hidden_size, num_heads * head_dim)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(proj, tp_size, dim=1, layer_type="linear_proj", config=tiny_gqa_untied_config)
            assert len(shards) == tp_size
            
            for shard in shards:
                assert shard.shape[0] == hidden_size

    def test_tp_row_split_linear_fc2(self, tiny_gqa_untied_config):
        hidden_size = tiny_gqa_untied_config.hidden_size
        ffn_hidden_size = tiny_gqa_untied_config.ffn_hidden_size
        
        fc2 = torch.randn(hidden_size, ffn_hidden_size)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(fc2, tp_size, dim=1, layer_type="linear_fc2", config=tiny_gqa_untied_config)
            assert len(shards) == tp_size
            
            for shard in shards:
                assert shard.shape[0] == hidden_size

    def test_tp_gather_roundtrip(self, tiny_gqa_untied_config):
        hidden_size = tiny_gqa_untied_config.hidden_size
        num_heads = tiny_gqa_untied_config.num_heads
        kv_heads = tiny_gqa_untied_config.kv_heads
        head_dim = hidden_size // num_heads
        
        torch.manual_seed(42)
        qkv = torch.randn((num_heads + 2 * kv_heads) * head_dim, hidden_size)
        
        for tp_size in [1, 2, 4]:
            shards = split_tensor_parallel(qkv, tp_size, dim=0, layer_type="linear_qkv", config=tiny_gqa_untied_config)
            gathered = gather_tensor_parallel(shards, dim=0, layer_type="linear_qkv", config=tiny_gqa_untied_config)
            
            assert torch.allclose(qkv, gathered, atol=1e-6)


class TestPipelineParallelSplit:
    def test_pp_split_even_distribution(self, tiny_gqa_untied_config):
        num_layers = tiny_gqa_untied_config.num_layers
        
        layers = {f"layer_{i}": torch.randn(10, 10) for i in range(num_layers)}
        
        for pp_size in [1, 2]:
            stages = split_pipeline(layers, pp_size, num_layers)
            assert len(stages) == pp_size
            
            total_layers = sum(len(stage) for stage in stages)
            assert total_layers == num_layers

    def test_pp_split_remainder_distribution(self):
        config = ModelConfig(num_layers=5)
        
        layers = {f"layer_{i}": torch.randn(10, 10) for i in range(5)}
        
        stages = split_pipeline(layers, 2, 5)
        assert len(stages) == 2
        
        assert len(stages[0]) == 3
        assert len(stages[1]) == 2

    def test_pp_gather_roundtrip(self, tiny_gqa_untied_config):
        num_layers = tiny_gqa_untied_config.num_layers
        
        torch.manual_seed(42)
        layers = {f"layer_{i}": torch.randn(10, 10) for i in range(num_layers)}
        
        for pp_size in [1, 2]:
            stages = split_pipeline(layers, pp_size, num_layers)
            gathered = gather_pipeline(stages)
            
            assert set(layers.keys()) == set(gathered.keys())
            
            for key in layers:
                assert torch.allclose(layers[key], gathered[key], atol=1e-6)


class TestVocabPadCrop:
    def test_vocab_pad_to_multiple(self, tiny_gqa_untied_config):
        vocab_size = tiny_gqa_untied_config.vocab_size
        hidden_size = tiny_gqa_untied_config.hidden_size
        pad_multiple = tiny_gqa_untied_config.make_vocab_size_divisible_by
        
        embed = torch.randn(vocab_size, hidden_size)
        
        padded = pad_vocab(embed, pad_multiple, tp_size=1)
        
        assert padded.shape[0] % pad_multiple == 0
        assert padded.shape[0] >= vocab_size
        assert padded.shape[1] == hidden_size
        
        original_part = padded[:vocab_size]
        assert torch.allclose(original_part, embed, atol=1e-6)
        
        if padded.shape[0] > vocab_size:
            padding_part = padded[vocab_size:]
            assert torch.all(padding_part == 0)

    def test_vocab_pad_with_tp(self, tiny_gqa_untied_config):
        vocab_size = tiny_gqa_untied_config.vocab_size
        hidden_size = tiny_gqa_untied_config.hidden_size
        pad_multiple = tiny_gqa_untied_config.make_vocab_size_divisible_by
        
        embed = torch.randn(vocab_size, hidden_size)
        
        for tp_size in [1, 2, 4]:
            padded = pad_vocab(embed, pad_multiple, tp_size=tp_size)
            
            assert padded.shape[0] % (pad_multiple * tp_size) == 0

    def test_vocab_crop(self, tiny_gqa_untied_config):
        vocab_size = tiny_gqa_untied_config.vocab_size
        hidden_size = tiny_gqa_untied_config.hidden_size
        pad_multiple = tiny_gqa_untied_config.make_vocab_size_divisible_by
        
        embed = torch.randn(vocab_size, hidden_size)
        padded = pad_vocab(embed, pad_multiple, tp_size=1)
        
        cropped = crop_vocab(padded, vocab_size)
        
        assert cropped.shape[0] == vocab_size
        assert cropped.shape[1] == hidden_size
        assert torch.allclose(cropped, embed, atol=1e-6)

    def test_vocab_pad_crop_roundtrip(self, tiny_gqa_untied_config):
        vocab_size = tiny_gqa_untied_config.vocab_size
        hidden_size = tiny_gqa_untied_config.hidden_size
        pad_multiple = tiny_gqa_untied_config.make_vocab_size_divisible_by
        
        torch.manual_seed(42)
        embed = torch.randn(vocab_size, hidden_size)
        
        padded = pad_vocab(embed, pad_multiple, tp_size=1)
        cropped = crop_vocab(padded, vocab_size)
        
        assert torch.allclose(embed, cropped, atol=1e-6)
