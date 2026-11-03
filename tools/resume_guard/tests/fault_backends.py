from __future__ import annotations

import hashlib
import json
import struct
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

from resume_guard.adapters.base import LoadResult, ProbeResult, StepRecord
from resume_guard.config import ResumeGuardConfig, from_dict


class MockBackend:
    name = "mock"

    def __init__(
        self,
        config: ResumeGuardConfig,
        drop_optimizer: bool = False,
        drop_dataloader: bool = False,
        drop_rng: bool = False,
        loss_scale: float = 1.0,
    ) -> None:
        self.config = config
        self.drop_optimizer = drop_optimizer
        self.drop_dataloader = drop_dataloader
        self.drop_rng = drop_rng
        self.loss_scale = loss_scale
        self._step: int = 0
        self._model: float = 1.0
        self._position_offset: int = 0
        self._optimizer: float = 0.1
        self._rng_offset: float = 0.0
        self._seed: int = 0

    def probe(self) -> ProbeResult:
        return ProbeResult(backend="mock", available=True, framework="custom")

    def reset(self, seed: int) -> None:
        self._seed = seed
        self._step = 0
        self._model = 1.0
        self._position_offset = 0
        self._optimizer = 0.1
        self._rng_offset = 0.0

    def train_steps(
        self, steps: int, save_at_step: Optional[int] = None
    ) -> List[StepRecord]:
        records: List[StepRecord] = []
        for _ in range(steps):
            self._step += 1
            batch_hash = hashlib.sha256(
                f"{self._position_offset}:{self._step}".encode()
            ).hexdigest()
            loss = self._compute_loss()
            loss_bits = struct.pack("<d", loss).hex()
            records.append(
                StepRecord(
                    step=self._step,
                    batch_hash=batch_hash,
                    loss=loss,
                    loss_bits=loss_bits,
                )
            )
            self._update_state()
            if save_at_step is not None and self._step == save_at_step:
                self.save(self._step)
        return records

    def _compute_loss(self) -> float:
        val = (
            self._model
            + self._optimizer * 0.5
            + self._rng_offset * 1.0
            + self._step * 0.01
        )
        return val * self.loss_scale

    def _update_state(self) -> None:
        self._model += self._optimizer * 0.01
        self._optimizer += 0.01
        self._position_offset += 1
        self._rng_offset += 0.01

    def save(self, step: int) -> Path:
        ckpt_dir = Path(self.config.run.ckpt_dir)
        ckpt_path = ckpt_dir / f"step_{step}"
        ckpt_path.mkdir(parents=True, exist_ok=True)
        state = {
            "step": self._step,
            "model": self._model,
            "optimizer": self._optimizer,
            "rng_offset": self._rng_offset,
            "position_offset": self._position_offset,
            "seed": self._seed,
        }
        (ckpt_path / "mock_state.json").write_text(json.dumps(state))
        (ckpt_path / "model.pt").write_text(json.dumps({"model": self._model}))
        (ckpt_path / "optimizer.pt").write_text(
            json.dumps({"optimizer": self._optimizer})
        )
        (ckpt_path / "scheduler.pt").write_text(json.dumps({"step": self._step}))
        (ckpt_path / "rng.pt").write_text(
            json.dumps({"rng_offset": self._rng_offset})
        )
        (ckpt_path / "dataloader.pt").write_text(
            json.dumps({"position": self._position_offset})
        )
        return ckpt_path

    def load(self, ckpt: str | Path) -> LoadResult:
        ckpt_path = Path(ckpt)
        state = json.loads((ckpt_path / "mock_state.json").read_text())
        loaded: List[str] = []
        missing: List[str] = []
        self._step = state["step"]
        self._model = state["model"]
        self._seed = state["seed"]
        loaded.append("model")
        if not self.drop_optimizer:
            self._optimizer = state["optimizer"]
            loaded.append("optimizer")
        else:
            self._optimizer = 0.1
            missing.append("optimizer")
        loaded.append("scheduler")
        if not self.drop_rng:
            self._rng_offset = state["rng_offset"]
            loaded.append("rng")
        else:
            self._rng_offset = 0.0
            missing.append("rng")
        if not self.drop_dataloader:
            self._position_offset = state["position_offset"]
            loaded.append("dataloader")
        else:
            self._position_offset = 0
            missing.append("dataloader")
        return LoadResult(
            path=str(ckpt_path),
            step=self._step,
            loaded_categories=loaded,
            missing_categories=missing,
        )

    def find_latest(self, ckpt_dir: str | Path) -> Optional[Path]:
        ckpt_dir_path = Path(ckpt_dir)
        if not ckpt_dir_path.exists():
            return None
        steps: list[tuple[int, Path]] = []
        for d in ckpt_dir_path.iterdir():
            if d.is_dir() and d.name.startswith("step_"):
                try:
                    steps.append((int(d.name.split("_")[1]), d))
                except (ValueError, IndexError):
                    pass
        if not steps:
            return None
        steps.sort()
        return steps[-1][1]

    def state_files(self, ckpt: str | Path) -> Dict[str, List[Path]]:
        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            return {}
        cat_files: Dict[str, List[Path]] = {}
        mapping = {
            "model": ["model.pt"],
            "optimizer": ["optimizer.pt"],
            "scheduler": ["scheduler.pt"],
            "rng": ["rng.pt"],
            "dataloader": ["dataloader.pt"],
        }
        for cat, filenames in mapping.items():
            paths: List[Path] = []
            for fn in filenames:
                p = ckpt_path / fn
                if p.is_file():
                    paths.append(p)
            if paths:
                cat_files[cat] = paths
        return cat_files

    def data_position(self) -> Dict[str, Any]:
        return {
            "cycle": 0,
            "epoch": 0,
            "worker_positions": {
                "0": self._position_offset,
                "1": self._position_offset,
            },
            "topology": {"world_size": 1, "tp": 1, "pp": 1, "cp": 1, "dp": 1},
        }


def make_config(tmp_path: Path, **identity_overrides: Any) -> ResumeGuardConfig:
    identity: Dict[str, Any] = {"num_workers": 2, "micro_batch_size": 1}
    identity.update(identity_overrides)
    return from_dict(
        {
            "run": {
                "framework": "mini",
                "ckpt_dir": str(tmp_path / "ckpt"),
                "save_interval": 2,
                "ckpt_format": "torch_dist",
            },
            "identity": identity,
            "policy": {"on_mismatch": "refuse", "target_level": "L0"},
            "verify": {
                "steps": 4,
                "report": str(tmp_path / "resume_report.md"),
            },
        }
    )


def healthy_factory(config: ResumeGuardConfig) -> MockBackend:
    return MockBackend(config)


def drop_optimizer_factory(config: ResumeGuardConfig) -> MockBackend:
    return MockBackend(config, drop_optimizer=True)


def drop_dataloader_factory(config: ResumeGuardConfig) -> MockBackend:
    return MockBackend(config, drop_dataloader=True)


def drop_rng_factory(config: ResumeGuardConfig) -> MockBackend:
    return MockBackend(config, drop_rng=True)
