from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class StepRecord:
    step: int
    batch_hash: str
    loss: float
    loss_bits: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "batch_hash": self.batch_hash,
            "loss": self.loss,
            "loss_bits": self.loss_bits,
            "extra": dict(self.extra),
        }


@dataclass
class LoadResult:
    path: str
    step: int = 0
    loaded_categories: List[str] = field(default_factory=list)
    missing_categories: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def lossless_capable(self) -> bool:
        return not self.missing_categories


@dataclass
class ProbeResult:
    backend: str
    available: bool
    framework: str = ""
    version: str = ""
    capabilities: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


@runtime_checkable
class Backend(Protocol):
    name: str

    def probe(self) -> ProbeResult:
        ...

    def reset(self, seed: int) -> None:
        ...

    def train_steps(
        self, steps: int, save_at_step: Optional[int] = None
    ) -> List[StepRecord]:
        ...

    def save(self, step: int) -> Path:
        ...

    def load(self, ckpt: str | Path) -> LoadResult:
        ...

    def find_latest(self, ckpt_dir: str | Path) -> Optional[Path]:
        ...

    def state_files(self, ckpt: str | Path) -> Dict[str, List[Path]]:
        ...

    def data_position(self) -> Dict[str, Any]:
        ...


@runtime_checkable
class DataPositionProvider(Protocol):
    def save(self) -> Dict[str, Any]:
        ...

    def load(self, payload: Dict[str, Any]) -> None:
        ...

    def rebuild(self, seed: int, world_size: int, num_workers: int) -> Dict[str, Any]:
        ...


def summarize_categories(
    files_by_category: Dict[str, Sequence[Path]],
) -> Dict[str, int]:
    return {category: len(paths) for category, paths in files_by_category.items() if paths}