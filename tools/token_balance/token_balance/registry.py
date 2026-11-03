"""Tiny generic registry plus ``custom:<module>:<func>`` plugin loading.

All pluggable extension points (readers, media loaders, estimators,
calibrators, balancers, strata builders, truth extractors) share this
mechanism so that swapping an implementation only requires configuration.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Generic, Iterable, TypeVar

from .errors import ConfigError

T = TypeVar("T")


def load_object(spec: str) -> Any:
    """Load ``custom:module:attr`` (attr may be dotted) or raise ConfigError."""

    if not isinstance(spec, str) or not spec.startswith("custom:"):
        raise ConfigError(
            f"custom plugin spec must look like 'custom:module:func', got {spec!r}"
        )
    parts = spec.split(":")
    if len(parts) != 3 or not parts[1] or not parts[2]:
        raise ConfigError(
            f"custom plugin spec must look like 'custom:module:func', got {spec!r}"
        )
    module_name, attr_path = parts[1], parts[2]
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - surface a config error
        raise ConfigError(f"cannot import plugin module {module_name!r}: {exc}") from exc
    obj: Any = module
    for attr in attr_path.split("."):
        try:
            obj = getattr(obj, attr)
        except AttributeError as exc:
            raise ConfigError(
                f"module {module_name!r} has no attribute {attr_path!r}"
            ) from exc
    if not callable(obj):
        raise ConfigError(f"plugin target {spec!r} is not callable")
    return obj


def is_custom(spec: Any) -> bool:
    return isinstance(spec, str) and spec.startswith("custom:")


class Registry(Generic[T]):
    """Name -> factory/object registry with decorator support."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(obj: T) -> T:
            key = name.lower()
            if key in self._items and self._items[key] is not obj:
                raise ConfigError(f"{self.kind} {name!r} is already registered")
            self._items[key] = obj
            return obj

        return decorator

    def add(self, name: str, obj: T) -> None:
        self._items[name.lower()] = obj

    def get(self, name: str) -> T:
        key = str(name).lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items)) or "<empty>"
            raise ConfigError(
                f"unknown {self.kind} {name!r}; available: {available}"
            )
        return self._items[key]

    def resolve(self, spec: Any) -> Any:
        """Resolve a name or ``custom:module:func`` spec.

        Custom targets are returned as loaded; callers decide whether to call
        them as a factory or use them directly.
        """

        if is_custom(spec):
            return load_object(spec)
        return self.get(spec)

    def names(self) -> Iterable[str]:
        return tuple(sorted(self._items))

    def __contains__(self, name: object) -> bool:
        return str(name).lower() in self._items


__all__ = ["Registry", "load_object", "is_custom"]