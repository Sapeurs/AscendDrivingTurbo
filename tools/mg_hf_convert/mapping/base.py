from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from ..config import ModelConfig


class BaseMapping(ABC):
    @abstractmethod
    def hf_to_mg(self, state_dict: Dict[str, "torch.Tensor"], config: ModelConfig) -> Dict[str, "torch.Tensor"]:
        pass

    @abstractmethod
    def mg_to_hf(self, state_dict: Dict[str, "torch.Tensor"], config: ModelConfig) -> Dict[str, "torch.Tensor"]:
        pass
