"""
resume_guard: lossless checkpoint-resume audit and verification toolkit.

Provides a framework-agnostic core (manifest / identity / policy / verify) with
pluggable adapters (Megatron, self-contained mini backend, custom hooks) for
detecting non-lossless resume in large-model training pipelines.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]