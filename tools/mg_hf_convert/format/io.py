from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Union

import torch

from ..config import ModelConfig


class FormatBackend(ABC):
    name: str = ""

    @property
    def format_name(self) -> str:
        return self.name

    @abstractmethod
    def save(
        self,
        state_dict: Dict[str, torch.Tensor],
        output_dir: str,
        tp_size: int = 1,
        pp_size: int = 1,
        config: Optional[ModelConfig] = None,
    ) -> None:
        pass

    @abstractmethod
    def load(
        self,
        input_dir: str,
        tp_size: int = 1,
        pp_size: int = 1,
        config: Optional[ModelConfig] = None,
    ) -> Dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def reshard(
        self,
        input_dir: str,
        output_dir: str,
        src_tp: int,
        src_pp: int,
        dst_tp: int,
        dst_pp: int,
        config: Optional[ModelConfig] = None,
    ) -> None:
        pass

    @abstractmethod
    def detect(self, path: str) -> bool:
        pass

    @abstractmethod
    def inspect(self, path: str) -> dict:
        pass


_FORMATS: Dict[str, FormatBackend] = {}


def _register_formats():
    if _FORMATS:
        return
    from .legacy import LegacyFormat
    from .sharded import ShardedFormat
    _FORMATS["legacy"] = LegacyFormat()
    _FORMATS["sharded"] = ShardedFormat()


def get_format(name_or_path: str) -> FormatBackend:
    _register_formats()

    p = Path(name_or_path)
    if p.exists() and p.is_dir():
        for fmt_name, backend in _FORMATS.items():
            if backend.detect(name_or_path):
                return backend
        raise KeyError(f"Cannot detect format at '{name_or_path}'")

    if name_or_path not in _FORMATS:
        raise KeyError(f"Unknown format '{name_or_path}'. Available: {list(_FORMATS.keys())}")
    return _FORMATS[name_or_path]


def detect_format(path: str) -> Optional[str]:
    _register_formats()
    for name, backend in _FORMATS.items():
        if backend.detect(path):
            return name
    return None


def list_formats() -> list:
    _register_formats()
    return sorted(_FORMATS.keys())
