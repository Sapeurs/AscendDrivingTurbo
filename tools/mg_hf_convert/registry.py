from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

REGISTRY: Dict[str, Tuple[Callable, Callable]] = {}


def register_mapping(arch_name: str):
    """Decorator to register a mapping module.

    Usage:
        @register_mapping("llama_like")
        class LlamaLikeMapping(BaseMapping):
            ...

    The class must implement hf_to_mg and mg_to_hf methods.
    """
    def decorator(cls):
        if not hasattr(cls, "hf_to_mg") or not hasattr(cls, "mg_to_hf"):
            raise ValueError(
                f"Mapping class {cls.__name__} must implement hf_to_mg and mg_to_hf"
            )
        instance = cls()
        REGISTRY[arch_name] = (instance.hf_to_mg, instance.mg_to_hf)
        return cls
    return decorator


def get_mapping(arch_name: str) -> Tuple[Callable, Callable]:
    if arch_name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY.keys()))
        raise KeyError(
            f"Unknown architecture '{arch_name}'. Available: {available}"
        )
    return REGISTRY[arch_name]


def list_architectures() -> list:
    return sorted(REGISTRY.keys())
