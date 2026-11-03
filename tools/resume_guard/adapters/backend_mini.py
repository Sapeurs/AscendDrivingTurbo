from __future__ import annotations

import hashlib
import json
import random
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from ..config import ResumeGuardConfig
from ..identity import Identity
from ..rng import derive_worker_seed, encode_state, decode_state
from .base import LoadResult, ProbeResult, StepRecord
from .dataposition import DataPosition


class MiniModel(nn.Module):
    def __init__(self, vocab: int, hidden: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, vocab)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens)
        pooled = embedded.mean(dim=1)
        dropped = self.dropout(pooled)
        logits = self.linear(dropped)
        return logits


class MiniBackend:
    name = "mini"

    def __init__(self, config: ResumeGuardConfig) -> None:
        self.config = config
        self.identity = Identity.from_config(config.identity)
        self.ckpt_dir = Path(config.run.ckpt_dir)
        self.save_interval = config.run.save_interval
        
        self.vocab = 64
        self.hidden = 32
        self.seq_len = 4
        self.micro_batch_size = config.identity.micro_batch_size
        self.num_workers = config.identity.num_workers
        self.accum_steps = config.identity.accum_steps
        self.dataset_size = 256
        
        self.model: Optional[MiniModel] = None
        self.optimizer: Optional[Adam] = None
        self.scheduler: Optional[StepLR] = None
        self.data_position_obj: Optional[DataPosition] = None
        self.base_seed: int = 0
        self.current_step: int = 0
        self.consumed_samples: int = 0
        self.accum_position: int = 0
        self.last_loss: float = 0.0

    def probe(self) -> ProbeResult:
        return ProbeResult(
            backend="mini",
            available=True,
            framework="mini",
            version=torch.__version__,
            capabilities={
                "five_state_classes": True,
                "deterministic": True,
                "backend": "mini",
            },
            notes=["CPU-first mini training backend"],
        )

    def reset(self, seed: int) -> None:
        self.base_seed = seed
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        
        self.model = MiniModel(self.vocab, self.hidden)
        self.optimizer = Adam(self.model.parameters(), lr=1e-3)
        self.scheduler = StepLR(self.optimizer, step_size=5, gamma=0.9)
        
        self.data_position_obj = DataPosition(
            cycle=0,
            epoch=0,
            worker_positions={i: 0 for i in range(max(self.num_workers, 1))},
            seed_offset=self.identity.seed_offset,
            topology={
                "world_size": self.identity.world_size,
                "num_workers": self.num_workers,
                "tp": self.identity.tp,
                "pp": self.identity.pp,
                "cp": self.identity.cp,
                "dp": self.identity.dp,
            },
        )
        
        self.current_step = 0
        self.consumed_samples = 0
        self.accum_position = 0
        self.last_loss = 0.0

    def _generate_batch(self, step: int) -> torch.Tensor:
        worker_id = step % max(self.num_workers, 1)
        pos = self.data_position_obj
        
        seed = (
            self.base_seed * 1000003 +
            pos.seed_offset * 100003 +
            worker_id * 6271 +
            pos.worker_positions.get(worker_id, 0) * 101 +
            step * 17 +
            pos.cycle * 9176 +
            pos.epoch * 8191
        )
        
        gen = torch.Generator()
        gen.manual_seed(seed % (2**32))
        tokens = torch.randint(0, self.vocab, (self.micro_batch_size, self.seq_len), generator=gen)
        return tokens

    def _compute_batch_hash(self, batch: torch.Tensor) -> str:
        batch_np = batch.detach().cpu().numpy()
        data = batch_np.tobytes()
        shape_dtype = f"{batch_np.shape}_{batch_np.dtype}"
        return hashlib.sha256(data + shape_dtype.encode()).hexdigest()

    def _compute_loss_bits(self, loss: float) -> str:
        return struct.pack("<d", loss).hex()

    def _capture_rng(self) -> Dict[str, Any]:
        import random
        import numpy as np
        import torch

        state: Dict[str, Any] = {}
        state["python"] = encode_state(random.getstate())

        np_state = np.random.get_state()
        np_encoded = (
            np_state[0],
            encode_state(np_state[1].tobytes()),
            np_state[2],
            np_state[3],
            np_state[4],
        )
        state["numpy"] = np_encoded

        state["torch"] = encode_state(torch.get_rng_state().numpy().tobytes())
        return state

    def _restore_rng(self, state: Dict[str, Any]) -> None:
        import random
        import numpy as np
        import torch

        if "python" in state:
            decoded = decode_state(state["python"])
            if isinstance(decoded, list):
                decoded = tuple(decoded)
                if len(decoded) >= 2 and isinstance(decoded[1], list):
                    decoded = (decoded[0], tuple(decoded[1]), decoded[2])
            random.setstate(decoded)

        if "numpy" in state:
            np_state = state["numpy"]
            array_bytes = decode_state(np_state[1])
            array = np.frombuffer(array_bytes, dtype=np.uint32).copy()
            np.random.set_state((np_state[0], array, np_state[2], np_state[3], np_state[4]))

        if "torch" in state:
            raw = decode_state(state["torch"])
            torch.set_rng_state(torch.tensor(list(raw), dtype=torch.uint8))

    def _ensure_initialized(self) -> None:
        if self.model is None:
            self.reset(1234 + self.identity.seed_offset)

    def train_steps(
        self, steps: int, save_at_step: Optional[int] = None
    ) -> List[StepRecord]:
        self._ensure_initialized()
        records: List[StepRecord] = []
        self.model.train()
        
        for _ in range(steps):
            self.current_step += 1
            step = self.current_step
            
            batch = self._generate_batch(step)
            batch_hash = self._compute_batch_hash(batch)
            
            target = batch.sum(dim=1) % self.vocab
            
            logits = self.model(batch)
            loss = F.cross_entropy(logits, target)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            
            self.consumed_samples = step * self.micro_batch_size * self.accum_steps
            self.accum_position += 1
            
            worker_id = step % max(self.num_workers, 1)
            self.data_position_obj.worker_positions[worker_id] = \
                self.data_position_obj.worker_positions.get(worker_id, 0) + 1
            
            loss_val = loss.item()
            self.last_loss = loss_val
            loss_bits = self._compute_loss_bits(loss_val)
            record = StepRecord(
                step=step,
                batch_hash=batch_hash,
                loss=loss_val,
                loss_bits=loss_bits,
            )
            records.append(record)
            
            should_save = False
            if save_at_step is not None and step == save_at_step:
                should_save = True
            elif step % self.save_interval == 0:
                should_save = True
            
            if should_save:
                self.save(step)
        
        return records

    def save(self, step: int) -> Path:
        step_dir = self.ckpt_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = step_dir / "model.pt"
        torch.save({
            "model": self.model.state_dict(),
            "identity": self.identity.to_dict(),
        }, model_path)
        
        optimizer_path = step_dir / "optimizer.pt"
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "param_groups": self.optimizer.param_groups,
        }, optimizer_path)
        
        scheduler_path = step_dir / "scheduler.pt"
        torch.save({
            "scheduler": self.scheduler.state_dict(),
            "step": self.current_step,
            "consumed_samples": self.consumed_samples,
            "accum_position": self.accum_position,
            "amp": {"enabled": False, "scale": 1.0},
        }, scheduler_path)
        
        rng_path = step_dir / "rng.pt"
        rng_state = self._capture_rng()
        worker_seeds = {
            str(worker_id): derive_worker_seed(
                self.base_seed + self.identity.seed_offset,
                worker_id,
                self.data_position_obj.cycle,
                self.data_position_obj.epoch,
            )
            for worker_id in range(max(self.num_workers, 1))
        }
        torch.save({
            "provider": rng_state,
            "worker": worker_seeds,
        }, rng_path)
        
        dataloader_path = step_dir / "dataloader.pt"
        torch.save({
            "position": self.data_position_obj.to_dict(),
            "engine_state": {
                "current_step": self.current_step,
                "consumed_samples": self.consumed_samples,
                "accum_position": self.accum_position,
            },
        }, dataloader_path)
        
        meta_path = step_dir / "meta.json"
        meta = {
            "step": step,
            "loss": self.last_loss,
            "identity": self.identity.to_dict(),
            "data_position": self.data_position_obj.to_dict(),
            "tool": "resume_guard-mini",
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, sort_keys=True, indent=2)
        
        return step_dir

    def load(self, ckpt: str | Path) -> LoadResult:
        self._ensure_initialized()
        ckpt_path = Path(ckpt)
        result = LoadResult(
            path=str(ckpt_path),
            loaded_categories=[],
            missing_categories=[],
            warnings=[],
            meta={},
        )
        
        model_path = ckpt_path / "model.pt"
        if model_path.exists():
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
            result.loaded_categories.append("model")
        else:
            result.missing_categories.append("model")
            result.warnings.append("model.pt not found")
        
        optimizer_path = ckpt_path / "optimizer.pt"
        if optimizer_path.exists():
            checkpoint = torch.load(optimizer_path, map_location="cpu", weights_only=False)
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            result.loaded_categories.append("optimizer")
        else:
            result.missing_categories.append("optimizer")
            result.warnings.append("optimizer.pt not found")
        
        scheduler_path = ckpt_path / "scheduler.pt"
        if scheduler_path.exists():
            checkpoint = torch.load(scheduler_path, map_location="cpu", weights_only=False)
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.current_step = checkpoint["step"]
            self.consumed_samples = checkpoint["consumed_samples"]
            self.accum_position = checkpoint["accum_position"]
            result.loaded_categories.append("scheduler")
        else:
            result.missing_categories.append("scheduler")
            result.warnings.append("scheduler.pt not found")
        
        rng_path = ckpt_path / "rng.pt"
        if rng_path.exists():
            checkpoint = torch.load(rng_path, map_location="cpu", weights_only=False)
            self._restore_rng(checkpoint["provider"])
            result.loaded_categories.append("rng")
        else:
            result.missing_categories.append("rng")
            result.warnings.append("rng.pt not found")
        
        dataloader_path = ckpt_path / "dataloader.pt"
        if dataloader_path.exists():
            checkpoint = torch.load(dataloader_path, map_location="cpu", weights_only=False)
            self.data_position_obj = DataPosition.from_dict(checkpoint["position"])
            result.loaded_categories.append("dataloader")
        else:
            result.missing_categories.append("dataloader")
            result.warnings.append("dataloader.pt not found")
        
        meta_path = ckpt_path / "meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            result.meta = meta
            result.step = meta.get("step", 0)
        
        return result

    def find_latest(self, ckpt_dir: str | Path) -> Optional[Path]:
        ckpt_dir = Path(ckpt_dir)
        if not ckpt_dir.exists():
            return None
        
        step_dirs = []
        for entry in ckpt_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("step_"):
                try:
                    step_num = int(entry.name.split("_")[1])
                    step_dirs.append((step_num, entry))
                except (IndexError, ValueError):
                    continue
        
        if not step_dirs:
            return None
        
        step_dirs.sort(key=lambda x: x[0])
        return step_dirs[-1][1]

    def state_files(self, ckpt: str | Path) -> Dict[str, List[Path]]:
        ckpt_path = Path(ckpt)
        result: Dict[str, List[Path]] = {}
        
        categories = {
            "model": "model.pt",
            "optimizer": "optimizer.pt",
            "scheduler": "scheduler.pt",
            "rng": "rng.pt",
            "dataloader": "dataloader.pt",
        }
        
        for category, filename in categories.items():
            file_path = ckpt_path / filename
            if file_path.exists() and file_path.stat().st_size > 0:
                result[category] = [file_path]
        
        return result

    def data_position(self) -> Dict[str, Any]:
        if self.data_position_obj is None:
            return {}
        return self.data_position_obj.to_dict()
