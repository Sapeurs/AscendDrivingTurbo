#!/usr/bin/env python3
"""
Synthesize tiny test models for mg_hf_convert testing.

Creates 2 tiny models offline (no network):
1. tiny-gqa-untied: GQA with untied embeddings
2. tiny-mha-tied: MHA with tied embeddings

Usage:
    python -m mg_hf_convert.examples.make_tiny_model [output_dir]
    python examples/make_tiny_model.py [output_dir]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM


def make_tiny_gqa_untied(output_dir: Path):
    """Create tiny-gqa-untied model: layers=2, hidden=128, heads=8, kv_heads=2, ffn=256, vocab=1024, untied."""
    print("Creating tiny-gqa-untied model...")
    
    # Fixed random seeds for reproducibility
    torch.manual_seed(1234)
    np.random.seed(5678)
    
    # Disable non-deterministic algorithms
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
    
    model_dir = output_dir / "tiny-gqa-untied"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model.save_pretrained(str(model_dir))
    print(f"  Saved to {model_dir}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def make_tiny_mha_tied(output_dir: Path):
    """Create tiny-mha-tied model: layers=2, hidden=128, heads=8, kv_heads=8 (MHA), ffn=256, vocab=1024, tied."""
    print("Creating tiny-mha-tied model...")
    
    # Fixed random seeds for reproducibility
    torch.manual_seed(1234)
    np.random.seed(5678)
    
    # Disable non-deterministic algorithms
    torch.use_deterministic_algorithms(True)
    
    config = LlamaConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,  # MHA: kv_heads == heads
        max_position_embeddings=512,
        tie_word_embeddings=True,
        torch_dtype=torch.float32,
    )
    
    model = LlamaForCausalLM(config)
    model = model.to(torch.float32)
    
    # For tied embeddings, ensure lm_head.weight is the same as embed_tokens.weight
    model.tie_weights()
    
    model_dir = output_dir / "tiny-mha-tied"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model.save_pretrained(str(model_dir))
    print(f"  Saved to {model_dir}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Synthesize tiny test models for mg_hf_convert")
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="tiny_models",
        help="Output directory for tiny models (default: tiny_models)"
    )
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Synthesizing tiny models to {output_dir}")
    print("=" * 60)
    
    make_tiny_gqa_untied(output_dir)
    make_tiny_mha_tied(output_dir)
    
    print("=" * 60)
    print("Done! Created:")
    print(f"  - {output_dir / 'tiny-gqa-untied'}")
    print(f"  - {output_dir / 'tiny-mha-tied'}")


if __name__ == "__main__":
    main()
