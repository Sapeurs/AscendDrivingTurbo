import torch
import pytest
import json
from pathlib import Path

from mg_hf_convert.format.io import get_format, FormatBackend
from mg_hf_convert.config import ModelConfig


class TestLegacyFormat:
    def test_legacy_save_load(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("legacy")
        
        torch.manual_seed(42)
        tensors = {
            "embedding.word_embeddings.weight": torch.randn(1024, 128),
            "decoder.layers.0.self_attention.linear_qkv.weight": torch.randn(384, 128),
            "decoder.layers.0.mlp.linear_fc1.weight": torch.randn(512, 128),
        }
        
        backend.save(tensors, tmp_output_dir, tp_size=1, pp_size=1, config=tiny_gqa_untied_config)
        
        loaded = backend.load(tmp_output_dir, tp_size=1, pp_size=1)
        
        assert set(tensors.keys()) == set(loaded.keys())
        for key in tensors:
            assert torch.allclose(tensors[key], loaded[key], atol=1e-6)

    def test_legacy_directory_structure(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("legacy")
        
        tensors = {"test.weight": torch.randn(10, 10)}
        backend.save(tensors, tmp_output_dir, tp_size=2, pp_size=2, config=tiny_gqa_untied_config)
        
        for tp_rank in range(2):
            for pp_rank in range(2):
                shard_dir = tmp_output_dir / f"mp_rank_{tp_rank:02d}_{pp_rank:03d}"
                assert shard_dir.exists()
                assert (shard_dir / "model.pt").exists()

    def test_legacy_save_load_with_tp_pp(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("legacy")
        
        torch.manual_seed(42)
        tensors = {
            "embedding.word_embeddings.weight": torch.randn(1024, 128),
            "decoder.layers.0.self_attention.linear_qkv.weight": torch.randn(384, 128),
        }
        
        backend.save(tensors, tmp_output_dir, tp_size=2, pp_size=1, config=tiny_gqa_untied_config)
        loaded = backend.load(tmp_output_dir, tp_size=2, pp_size=1)
        
        assert set(tensors.keys()) == set(loaded.keys())


class TestShardedFormat:
    def test_sharded_save_load(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("sharded")
        
        torch.manual_seed(42)
        tensors = {
            "embedding.word_embeddings.weight": torch.randn(1024, 128),
            "decoder.layers.0.self_attention.linear_qkv.weight": torch.randn(384, 128),
        }
        
        backend.save(tensors, tmp_output_dir, tp_size=1, pp_size=1, config=tiny_gqa_untied_config)
        loaded = backend.load(tmp_output_dir, tp_size=1, pp_size=1)
        
        assert set(tensors.keys()) == set(loaded.keys())
        for key in tensors:
            assert torch.allclose(tensors[key], loaded[key], atol=1e-6)

    def test_sharded_metadata_schema(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("sharded")
        
        tensors = {"test.weight": torch.randn(10, 10)}
        backend.save(tensors, tmp_output_dir, tp_size=1, pp_size=1, config=tiny_gqa_untied_config)
        
        metadata_path = tmp_output_dir / "metadata.json"
        assert metadata_path.exists()
        
        with open(metadata_path) as f:
            metadata = json.load(f)
        
        assert "format" in metadata
        assert "tp_size" in metadata
        assert "pp_size" in metadata
        assert "tensors" in metadata
        assert metadata["format"] == "sharded"

    def test_sharded_reshard_tp2_to_tp1(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("sharded")
        
        torch.manual_seed(42)
        tensors = {
            "embedding.word_embeddings.weight": torch.randn(1024, 128),
            "decoder.layers.0.self_attention.linear_qkv.weight": torch.randn(384, 128),
        }
        
        backend.save(tensors, tmp_output_dir, tp_size=2, pp_size=1, config=tiny_gqa_untied_config)
        
        loaded_tp1 = backend.load(tmp_output_dir, tp_size=1, pp_size=1)
        
        assert set(tensors.keys()) == set(loaded_tp1.keys())
        for key in tensors:
            assert torch.allclose(tensors[key], loaded_tp1[key], atol=1e-6)


class TestFormatAutoDetection:
    def test_detect_legacy_format(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("legacy")
        tensors = {"test.weight": torch.randn(10, 10)}
        backend.save(tensors, tmp_output_dir, tp_size=1, pp_size=1, config=tiny_gqa_untied_config)
        
        detected = get_format(str(tmp_output_dir))
        assert isinstance(detected, FormatBackend)
        assert detected.format_name == "legacy"

    def test_detect_sharded_format(self, tiny_gqa_untied_config, tmp_output_dir):
        backend = get_format("sharded")
        tensors = {"test.weight": torch.randn(10, 10)}
        backend.save(tensors, tmp_output_dir, tp_size=1, pp_size=1, config=tiny_gqa_untied_config)
        
        detected = get_format(str(tmp_output_dir))
        assert isinstance(detected, FormatBackend)
        assert detected.format_name == "sharded"
