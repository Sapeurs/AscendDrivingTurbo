from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from ..rng import derive_worker_seed


@dataclass
class DataPosition:
    cycle: int = 0
    epoch: int = 0
    worker_positions: Dict[int, int] = field(default_factory=dict)
    seed_offset: int = 0
    topology: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["worker_positions"] = {
            str(key): int(value) for key, value in self.worker_positions.items()
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DataPosition":
        positions = {
            int(key): int(value)
            for key, value in (payload.get("worker_positions") or {}).items()
        }
        return cls(
            cycle=int(payload.get("cycle", 0)),
            epoch=int(payload.get("epoch", 0)),
            worker_positions=positions,
            seed_offset=int(payload.get("seed_offset", 0)),
            topology=dict(payload.get("topology") or {}),
        )

    def rebuild(
        self,
        seed: int,
        world_size: int,
        num_workers: int,
    ) -> Dict[str, Any]:
        base = seed + self.seed_offset
        worker_seeds = {
            worker_id: derive_worker_seed(base, worker_id, self.cycle, self.epoch)
            for worker_id in range(max(num_workers, 1))
        }
        offsets = {
            worker_id: int(self.worker_positions.get(worker_id, 0))
            for worker_id in range(max(num_workers, 1))
        }
        return {
            "cycle": self.cycle,
            "epoch": self.epoch,
            "world_size": world_size,
            "num_workers": num_workers,
            "worker_positions": offsets,
            "worker_seeds": worker_seeds,
            "topology": dict(self.topology),
        }


class SavableDataPosition:
    def __init__(self, position: Optional[DataPosition] = None) -> None:
        self.position = position or DataPosition()

    def save(self) -> Dict[str, Any]:
        return self.position.to_dict()

    def load(self, payload: Mapping[str, Any]) -> None:
        self.position = DataPosition.from_dict(payload)

    def set_position(self, position: DataPosition) -> None:
        self.position = position

    def rebuild(self, seed: int, world_size: int, num_workers: int) -> Dict[str, Any]:
        return self.position.rebuild(seed, world_size, num_workers)


class DeterministicSampler:
    def __init__(
        self,
        dataset_size: int,
        position: DataPosition,
        seed: int,
        num_workers: int,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be > 0")
        self.dataset_size = dataset_size
        self.position = position
        self.seed = seed
        self.num_workers = max(num_workers, 1)

    def _worker_index(self, step: int) -> int:
        return step % self.num_workers

    def indices_for_step(self, step: int) -> List[int]:
        worker_id = self._worker_index(step)
        start = self.position.worker_positions.get(worker_id, 0) + step
        return [start % self.dataset_size]

    def advance(self, step: int = 1) -> None:
        for worker_id in range(self.num_workers):
            current = self.position.worker_positions.get(worker_id, 0)
            self.position.worker_positions[worker_id] = current + step
        self.position.epoch += step // self.dataset_size
        self.position.cycle += 1


def validate_position(payload: Mapping[str, Any]) -> List[str]:
    problems: List[str] = []
    for key in ("cycle", "epoch", "worker_positions", "topology"):
        if key not in payload:
            problems.append(f"missing key: {key}")
    if not isinstance(payload.get("worker_positions"), Mapping):
        problems.append("worker_positions must be a mapping")
    return problems