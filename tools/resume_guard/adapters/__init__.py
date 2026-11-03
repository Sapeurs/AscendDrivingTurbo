from __future__ import annotations

from typing import Any, Optional

from ..platform_profile import resolve_hook


def _resolve_backend_name(config: Any) -> str:
    spec = config.adapters.backend
    if spec != "auto":
        return spec
    framework = config.run.framework
    if framework == "mini":
        return "mini"
    if framework == "megatron":
        return "megatron"
    return framework


def make_backend(config: Any) -> Any:
    spec = _resolve_backend_name(config)
    if spec == "mini":
        from .backend_mini import MiniBackend

        return MiniBackend(config)
    if spec == "megatron":
        from .backend_megatron import MegatronBackend

        return MegatronBackend(config)
    hook = resolve_hook(spec)
    if hook is None:
        raise ValueError(f"unsupported backend adapter: {spec}")
    return hook(config)


def make_dataposition(config: Any) -> Any:
    from .dataposition import SavableDataPosition

    spec = config.adapters.dataposition
    if spec in ("auto", "savable", "mini"):
        return SavableDataPosition()
    if spec == "megatron":
        return SavableDataPosition()
    hook = resolve_hook(spec)
    if hook is None:
        raise ValueError(f"unsupported dataposition adapter: {spec}")
    return hook(config)


def make_rng_provider(config: Any) -> Any:
    from .rng_backend import make_rng_provider as build

    spec = config.adapters.rng
    if spec.startswith("custom:"):
        hook = resolve_hook(spec)
        if hook is None:
            raise ValueError(f"unsupported rng adapter: {spec}")
        return hook(config)
    return build(spec, config.platform.rng_backend)