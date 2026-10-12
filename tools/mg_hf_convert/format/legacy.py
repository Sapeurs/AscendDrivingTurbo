from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..config import ModelConfig
from ..layout.pp import split_pipeline_state_dict, gather_pipeline_stages
from ..layout.tp import split_tensor_parallel_by_key, gather_tensor_parallel_by_key
from .io import FormatBackend


class LegacyFormat(FormatBackend):
    name = "legacy"

    def save(
        self,
        state_dict: Dict[str, torch.Tensor],
        output_dir: str,
        tp_size: int = 1,
        pp_size: int = 1,
        config: Optional[ModelConfig] = None,
    ) -> None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        for pp_rank in range(pp_size):
            pp_state = split_pipeline_state_dict(state_dict, pp_rank, pp_size, config) if pp_size > 1 else state_dict

            for tp_rank in range(tp_size):
                shard: Dict[str, torch.Tensor] = {}
                for key, tensor in pp_state.items():
                    shard[key] = split_tensor_parallel_by_key(key, tensor, tp_rank, tp_size, config)

                rank_dir = out_path / f"mp_rank_{tp_rank:02d}_{pp_rank:03d}"
                rank_dir.mkdir(parents=True, exist_ok=True)
                torch.save(shard, rank_dir / "model.pt")

    def load(
        self,
        input_dir: str,
        tp_size: int = 1,
        pp_size: int = 1,
        config: Optional[ModelConfig] = None,
    ) -> Dict[str, torch.Tensor]:
        in_path = Path(input_dir)
        all_pp_shards: List[Dict[str, torch.Tensor]] = []

        for pp_rank in range(pp_size):
            tp_shards: List[Dict[str, torch.Tensor]] = []
            for tp_rank in range(tp_size):
                rank_dir = in_path / f"mp_rank_{tp_rank:02d}_{pp_rank:03d}"
                model_file = rank_dir / "model.pt"
                if not model_file.exists():
                    raise FileNotFoundError(f"Missing shard: {model_file}")
                tp_shards.append(torch.load(model_file, map_location="cpu", weights_only=True))

            merged_tp: Dict[str, torch.Tensor] = {}
            all_keys = set()
            for shard in tp_shards:
                all_keys.update(shard.keys())

            for key in sorted(all_keys):
                shards_for_key = [s[key] for s in tp_shards if key in s]
                if len(shards_for_key) == tp_size:
                    merged_tp[key] = gather_tensor_parallel_by_key(key, shards_for_key, config)
                elif len(shards_for_key) == 1:
                    merged_tp[key] = shards_for_key[0]
                else:
                    raise ValueError(f"Inconsistent TP shards for key: {key}")

            all_pp_shards.append(merged_tp)

        if pp_size > 1:
            return gather_pipeline_stages(all_pp_shards, config)
        return all_pp_shards[0]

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
        full_state = self.load(input_dir, src_tp, src_pp, config)
        self.save(full_state, output_dir, dst_tp, dst_pp, config)

    def detect(self, path: str) -> bool:
        p = Path(path)
        if not p.is_dir():
            return False
        for entry in p.iterdir():
            if entry.is_dir() and entry.name.startswith("mp_rank_"):
                model_file = entry / "model.pt"
                if model_file.exists():
                    return True
        return False

    def inspect(self, path: str) -> dict:
        p = Path(path)
        tp_ranks = set()
        pp_ranks = set()
        for entry in p.iterdir():
            if entry.is_dir() and entry.name.startswith("mp_rank_"):
                parts = entry.name.replace("mp_rank_", "").split("_")
                if len(parts) == 2:
                    tp_ranks.add(int(parts[0]))
                    pp_ranks.add(int(parts[1]))

        tp = max(tp_ranks) + 1 if tp_ranks else 1
        pp = max(pp_ranks) + 1 if pp_ranks else 1

        sample_file = None
        for entry in sorted(p.iterdir()):
            if entry.is_dir() and entry.name.startswith("mp_rank_"):
                candidate = entry / "model.pt"
                if candidate.exists():
                    sample_file = candidate
                    break

        keys = []
        if sample_file:
            sd = torch.load(sample_file, map_location="cpu", weights_only=True)
            keys = list(sd.keys())

        return {"format": "legacy", "tp": tp, "pp": pp, "sample_keys": keys[:20]}
