import pytest
import torch
import numpy as np
from pathlib import Path
from transformers import LlamaConfig, LlamaForCausalLM

from mg_hf_convert.config import ModelConfig


@pytest.fixture
def tiny_gqa_untied_config():
    return ModelConfig(
        num_layers=2,
        hidden_size=128,
        num_heads=8,
        kv_heads=2,
        ffn_hidden_size=256,
        vocab_size=1024,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        make_vocab_size_divisible_by=128,
    )


@pytest.fixture
def tiny_mha_tied_config():
    return ModelConfig(
        num_layers=2,
        hidden_size=128,
        num_heads=8,
        kv_heads=8,
        ffn_hidden_size=256,
        vocab_size=1024,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        make_vocab_size_divisible_by=128,
    )


@pytest.fixture
def tiny_gqa_untied_model():
    torch.manual_seed(1234)
    np.random.seed(5678)
    torch.use_deterministic_algorithms(True)
    
    config = LlamaConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        torch_dtype=torch.float32,
    )
    
    model = LlamaForCausalLM(config)
    model = model.to(torch.float32)
    return model


@pytest.fixture
def tiny_mha_tied_model():
    torch.manual_seed(1234)
    np.random.seed(5678)
    torch.use_deterministic_algorithms(True)
    
    config = LlamaConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        torch_dtype=torch.float32,
    )
    
    model = LlamaForCausalLM(config)
    model = model.to(torch.float32)
    model.tie_weights()
    return model


@pytest.fixture
def mapping_yaml_path():
    return Path(__file__).parent.parent / "examples" / "mapping.yaml"


@pytest.fixture
def tmp_output_dir(tmp_path):
    return tmp_path / "output"
