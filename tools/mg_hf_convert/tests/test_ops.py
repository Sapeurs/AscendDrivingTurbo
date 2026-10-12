import pytest
import sys
from pathlib import Path

from mg_hf_convert.ops.inspect import inspect_checkpoint
from mg_hf_convert.ops.gate import gate_resources
from mg_hf_convert.ops.select import select_mapping
from mg_hf_convert.config import ModelConfig


class TestInspect:
    def test_inspect_hf_model(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = inspect_checkpoint(str(model_path))
        
        assert result["format"] == "hf"
        assert "num_layers" in result
        assert "hidden_size" in result
        assert "num_heads" in result
        assert "kv_heads" in result

    def test_inspect_invalid_config(self, tmp_output_dir):
        invalid_path = tmp_output_dir / "nonexistent"
        
        with pytest.raises(SystemExit) as exc_info:
            inspect_checkpoint(str(invalid_path))
        
        assert exc_info.value.code == 3

    def test_inspect_extracts_correct_params(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = inspect_checkpoint(str(model_path))
        
        assert result["num_layers"] == 2
        assert result["hidden_size"] == 128
        assert result["num_heads"] == 8
        assert result["kv_heads"] == 2
        assert result["vocab_size"] == 1024


class TestGate:
    def test_gate_resources_passes_tiny(self, tiny_gqa_untied_config):
        result = gate_resources(tiny_gqa_untied_config, tp_size=2, pp_size=2)
        
        assert result["passed"]
        assert result["sufficient_memory"]
        assert result["sufficient_cpus"]

    def test_gate_resources_fails_insufficient(self, tiny_gqa_untied_config):
        result = gate_resources(
            tiny_gqa_untied_config,
            tp_size=2,
            pp_size=2,
            simulated_memory_gb=0.001,
            simulated_cpus=1
        )
        
        assert not result["passed"]

    def test_gate_resources_exit_code_on_failure(self, tiny_gqa_untied_config):
        with pytest.raises(SystemExit) as exc_info:
            gate_resources(
                tiny_gqa_untied_config,
                tp_size=2,
                pp_size=2,
                simulated_memory_gb=0.001,
                simulated_cpus=1,
                exit_on_failure=True
            )
        
        assert exc_info.value.code == 2


class TestSelect:
    def test_select_mapping_llama_like(self, mapping_yaml_path):
        result = select_mapping("llama_like", str(mapping_yaml_path))
        
        assert result["arch"] == "llama_like"
        assert result["mapping_module"] == "llama_like"

    def test_select_mapping_with_model_name(self, mapping_yaml_path):
        result = select_mapping("llama_like", str(mapping_yaml_path), model_name="tiny-gqa-untied")
        
        assert result["arch"] == "llama_like"
        assert result["model_config"] is not None
        assert result["model_config"].num_layers == 2
        assert result["model_config"].hidden_size == 128

    def test_select_mapping_invalid_arch(self, mapping_yaml_path):
        with pytest.raises(KeyError):
            select_mapping("nonexistent_arch", str(mapping_yaml_path))

    def test_select_mapping_returns_correct_spec(self, mapping_yaml_path):
        result = select_mapping("llama_like", str(mapping_yaml_path))
        
        assert "spec" in result
        assert result["spec"]["make_vocab_size_divisible_by"] == 128
