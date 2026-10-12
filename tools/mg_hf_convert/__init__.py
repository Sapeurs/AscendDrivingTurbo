"""
mg_hf_convert: HuggingFace <-> Megatron weight conversion toolkit.

Provides bidirectional conversion between HuggingFace transformers checkpoints
and a self-consistent Megatron-style sharded/legacy format, with TP/PP
partitioning, round-trip verification, and resource gating.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]

from . import mapping as _mapping  # trigger @register_mapping decorators
