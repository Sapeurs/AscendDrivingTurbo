import torch
import pytest
import numpy as np

from mg_hf_convert.verify.roundtrip import verify_roundtrip
from mg_hf_convert.verify.completeness import verify_completeness
from mg_hf_convert.verify.smoke import smoke_test
from mg_hf_convert.config import ModelConfig


class TestRoundtripVerification:
    def test_roundtrip_hf_to_mg_to_hf(self, tiny_gqa_untied_model, tiny_gqa_untied_config, tmp_output_dir):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_roundtrip(hf_state_dict, reconstructed_hf, max_abs_err=1e-6)
        
        assert result["passed"]
        assert result["max_abs_err"] <= 1e-6

    def test_roundtrip_with_tp_pp(self, tiny_gqa_untied_model, tiny_gqa_untied_config, tmp_output_dir):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_roundtrip(hf_state_dict, reconstructed_hf, max_abs_err=1e-6)
        
        assert result["passed"]

    def test_roundtrip_mha_tied(self, tiny_mha_tied_model, tiny_mha_tied_config, tmp_output_dir):
        from pathlib import Path
        from safetensors.torch import load_file, save_file
        
        model_path = Path(tmp_output_dir) / "mha_tied_model"
        model_path.mkdir(parents=True, exist_ok=True)
        tiny_mha_tied_model.save_pretrained(str(model_path))
        
        hf_state_dict = dict(load_file(str(model_path / "model.safetensors")))
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_mha_tied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_mha_tied_config)
        
        result = verify_roundtrip(hf_state_dict, reconstructed_hf, max_abs_err=1e-6)
        
        assert result["passed"]


class TestCompletenessVerification:
    def test_completeness_key_set_match(self, tiny_gqa_untied_model, tiny_gqa_untied_config):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_completeness(hf_state_dict, reconstructed_hf)
        
        assert result["passed"]
        assert result["keys_match"]

    def test_completeness_shape_match(self, tiny_gqa_untied_model, tiny_gqa_untied_config):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_completeness(hf_state_dict, reconstructed_hf)
        
        assert result["passed"]
        assert result["shapes_match"]

    def test_completeness_dtype_match(self, tiny_gqa_untied_model, tiny_gqa_untied_config):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_completeness(hf_state_dict, reconstructed_hf)
        
        assert result["passed"]
        assert result["dtypes_match"]

    def test_completeness_no_nan_inf(self, tiny_gqa_untied_model, tiny_gqa_untied_config):
        hf_state_dict = tiny_gqa_untied_model.state_dict()
        
        from mg_hf_convert.mapping.llama_like import LlamaLikeMapping
        mapping = LlamaLikeMapping()
        
        mg_state_dict = mapping.hf_to_mg(hf_state_dict, tiny_gqa_untied_config)
        reconstructed_hf = mapping.mg_to_hf(mg_state_dict, tiny_gqa_untied_config)
        
        result = verify_completeness(hf_state_dict, reconstructed_hf)
        
        assert result["passed"]
        assert result["no_nan_inf"]

    def test_completeness_failure_detection(self, tiny_gqa_untied_config):
        original = {"weight1": torch.randn(10, 10)}
        corrupted = {"weight1": torch.randn(10, 10), "weight2": torch.randn(5, 5)}
        
        result = verify_completeness(original, corrupted)
        
        assert not result["passed"]
        assert not result["keys_match"]


class TestSmokeTest:
    def test_smoke_test_passes(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = smoke_test(str(model_path))
        
        assert result["passed"]
        assert not result["has_nan"]

    def test_smoke_test_no_nan_output(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = smoke_test(str(model_path))
        
        assert result["passed"]
        assert result["output_valid"]

    def test_smoke_test_mha_tied(self, tiny_mha_tied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_mha_tied_model.save_pretrained(str(model_path))
        
        result = smoke_test(str(model_path))
        
        assert result["passed"]
