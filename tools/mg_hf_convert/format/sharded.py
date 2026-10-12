from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from safetensors.torch import load_file, save_file

from ..config import ModelConfig
from ..layout.pp import split_pipeline_state_dict, gather_pipeline_stages
from ..layout.tp import split_tensor_parallel_by_key, gather_tensor_parallel_by_key
from .io import FormatBackend

DEFAULT_SHARD_SIZE = 5 * 1024 * 1024 * 1024


def _dtype_str(dtype: torch.dtype) -> str:
    mapping = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float64: "F64",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    return mapping.get(dtype, "F32")


def _str_to_dtype(s: str) -> torch.dtype:
    mapping = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F64": torch.float64,
        "I32": torch.int32,
        "I64": torch.int64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    return mapping.get(s, torch.float32)


class ShardedFormat(FormatBackend):
    name = "sharded"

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

        all_entries: List[dict] = []
        shard_files: List[Dict[str, torch.Tensor]] = []
        current_shard: Dict[str, torch.Tensor] = {}
        current_size = 0
        shard_idx = 0

        for pp_rank in range(pp_size):
            pp_state = split_pipeline_state_dict(state_dict, pp_rank, pp_size, config) if pp_size > 1 else state_dict

            for tp_rank in range(tp_size):
                for key, tensor in sorted(pp_state.items()):
                    shard_tensor = split_tensor_parallel_by_key(key, tensor, tp_rank, tp_size, config)
                    numel = shard_tensor.nelement() * shard_tensor.element_size()

                    if current_size + numel > DEFAULT_SHARD_SIZE and current_shard:
                        shard_file = f"shard_{shard_idx:05d}.safetensors"
                        save_file(current_shard, str(out_path / shard_file))
                        shard_files.append(current_shard)
                        shard_idx += 1
                        current_shard = {}
                        current_size = 0

                    safe_key = f"__pp{pp_rank}__tp{tp_rank}__{key}"
                    current_shard[safe_key] = shard_tensor.contiguous()
                    current_size += numel

                    entry = {
                        "tensor_name": key,
                        "tp_rank": tp_rank,
                        "pp_rank": pp_rank,
                        "global_shape": list(tensor.shape),
                        "dtype": _dtype_str(tensor.dtype),
                        "shard_dim": self._get_shard_dim(key, config),
                        "shard_offset": 0,
                        "shard_size": list(shard_tensor.shape),
                        "total_shards": tp_size * pp_size,
                        "tp_size": tp_size,
                        "pp_size": pp_size,
                        "shard_file": f"shard_{shard_idx:05d}.safetensors",
                    }
                    all_entries.append(entry)

        if current_shard:
            shard_file = f"shard_{shard_idx:05d}.safetensors"
            save_file(current_shard, str(out_path / shard_file))

        metadata = {"format": "sharded", "tensors": all_entries, "tp_size": tp_size, "pp_size": pp_size}
        with open(out_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    def load(
        self,
        input_dir: str,
        tp_size: int = 1,
        pp_size: int = 1,
        config: Optional[ModelConfig] = None,
    ) -> Dict[str, torch.Tensor]:
        in_path = Path(input_dir)
        meta_path = in_path / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata.json in {input_dir}")

        with open(meta_path, "r") as f:
            metadata = json.load(f)

        src_tp = metadata.get("tp_size", tp_size)
        src_pp = metadata.get("pp_size", pp_size)

        loaded_files: Dict[str, Dict[str, torch.Tensor]] = {}
        for entry in metadata["tensors"]:
            shard_file = entry["shard_file"]
            if shard_file not in loaded_files:
                loaded_files[shard_file] = load_file(str(in_path / shard_file))

        all_pp_shards: List[Dict[str, torch.Tensor]] = []
        for pp_rank in range(src_pp):
            tp_shards: List[Dict[str, torch.Tensor]] = []
            for tp_rank in range(src_tp):
                tp_shards.append({})

            for entry in metadata["tensors"]:
                key = entry["tensor_name"]
                tp_rank = entry["tp_rank"]
                pp_rank_entry = entry["pp_rank"]
                shard_file = entry["shard_file"]
                safe_key = f"__pp{pp_rank_entry}__tp{tp_rank}__{key}"

                if safe_key in loaded_files.get(shard_file, {}):
                    tp_shards[tp_rank][key] = loaded_files[shard_file][safe_key]

            merged_tp: Dict[str, torch.Tensor] = {}
            all_keys = set()
            for shard in tp_shards:
                all_keys.update(shard.keys())

            for key in sorted(all_keys):
                shards_for_key = [s[key] for s in tp_shards if key in s]
                if len(shards_for_key) == src_tp:
                    merged_tp[key] = gather_tensor_parallel_by_key(key, shards_for_key, config)
                elif len(shards_for_key) == 1:
                    merged_tp[key] = shards_for_key[0]
                else:
                    raise ValueError(f"Inconsistent TP shards for key: {key}")

            all_pp_shards.append(merged_tp)

        if src_pp > 1:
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
        return (p / "metadata.json").exists()

    def inspect(self, path: str) -> dict:
        p = Path(path)
        meta_path = p / "metadata.json"
        if not meta_path.exists():
            return {"format": "unknown"}

        with open(meta_path, "r") as f:
            metadata = json.load(f)

        tp = metadata.get("tp_size", 1)
        pp = metadata.get("pp_size", 1)
        tensor_names = list(set(e["tensor_name"] for e in metadata.get("tensors", [])))

        return {"format": "sharded", "tp": tp, "pp": pp, "sample_keys": sorted(tensor_names)[:20]}

    def _get_shard_dim(self, key: str, config: Optional[ModelConfig]) -> int:
        from ..layout.tp import _is_column_parallel_key, _is_row_parallel_key
        if _is_column_parallel_key(key):
            return 0
        if _is_row_parallel_key(key):
            return 1
        return -1
