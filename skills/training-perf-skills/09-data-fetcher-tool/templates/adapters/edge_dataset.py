"""Edge dataset: index is local, frame bytes are fetched on demand.

Run this file together with ``index_store.py`` in the same directory (copy the
whole ``templates/adapters`` folder into your project, or execute from it);
only ``index_store`` (sibling), ``data_fetcher`` (package) and stdlib + numpy +
torch are required.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import pickle
import random
import threading
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset

# 让随附的 templates/data_fetcher 包可被直接运行时的脚本 import
_TEMPLATES_DIR = str(Path(__file__).resolve().parents[1])
if _TEMPLATES_DIR not in sys.path:
    sys.path.insert(0, _TEMPLATES_DIR)

from data_fetcher import data_fetcher_creator

from index_store import (
    build_index,
    fingerprint,
    open_index,
    records as index_records,
    wait_for_index,
)

LOGGER = logging.getLogger("edge_fetch.edge")


# --- inlined decode ---------------------------------------------------------
# Original demo helper (previously imported from the unshipped decode module).
# For self-containment the demo does not depend on cv2/PIL: JPEG bytes are
# stably expanded into a float pixel block via a seeded RNG.  When wiring this
# into a real project, replace _decode_frame_bytes with a true JPEG decode
# (cv2.imdecode / PIL) and keep BOTH data paths using make_sample, so the
# elementwise-equality check stays meaningful.
def _decode_frame_bytes(data: bytes, height: int, width: int) -> torch.Tensor:
    seed = int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")
    raw = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return torch.from_numpy(raw.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()


def make_sample(
    payload: Dict[str, bytes],
    camera_columns: List[str],
    label_column: str,
    model_size: Any = (96, 192),
) -> Dict[str, Any]:
    """Decode one fetched payload into the training sample dict.

    Returns ``images`` [num_cameras*3, H, W] float, ``speed`` float scalar,
    ``label`` long scalar.  ``skip`` is filled by the caller.
    """
    height, width = int(model_size[0]), int(model_size[1])
    images = torch.cat(
        [_decode_frame_bytes(payload[cam], height, width) for cam in camera_columns], dim=0
    )
    label = pickle.loads(payload[label_column])
    if isinstance(label, dict):
        cls = int(label.get("cls", -1))
        speed = float(label.get("speed", 0.0))
    else:
        cls = int(label)
        speed = 0.0
    return {
        "images": images,
        "speed": torch.tensor(speed, dtype=torch.float32),
        "label": torch.tensor(cls, dtype=torch.long),
    }


class EdgeDataset(Dataset):
    def __init__(
        self,
        cfg: Dict[str, Any],
        ann_path: str,
        cache_dir: str,
        stats_dir: str,
        *,
        prefetch: bool = False,
        prefetch_stride: int = 1,
        fault: Optional[Dict[str, Any]] = None,
        max_resample: int = 5,
        force_refresh: bool = False,
    ):
        self.cfg = cfg
        self.ann_path = str(ann_path)
        self.cache_dir = str(cache_dir)
        self.stats_dir = Path(stats_dir)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
        self.camera_columns = list(cfg["camera_columns"])
        self.label_column = cfg["label_column"]
        self.model_size = cfg.get("model_size", (96, 192))
        self.prefetch = bool(prefetch)
        self.prefetch_stride = int(prefetch_stride)
        self.fault = fault
        self.max_resample = int(max_resample)

        rank = dist.get_rank() if dist.is_initialized() else 0
        fp = fingerprint(self.ann_path)
        if rank == 0:
            build_index(self.ann_path, self.cache_dir, force=force_refresh, rank=rank)
        else:
            wait_for_index(self.cache_dir, fp)
        if dist.is_initialized():
            dist.barrier()

        self.index_fp = fp
        self.index_dir = str(Path(self.cache_dir) / fp)
        self._conn = open_index(self.cache_dir, fp)
        self.records = index_records(self._conn)

        self._pid = os.getpid()
        self._fetcher = None
        self._lock = threading.Lock()
        self._samples = 0
        self._skips = 0
        self._errors = 0
        self._prefetch_requests = 0
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self._flush_stats)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def columns(self) -> List[str]:
        return self.camera_columns + [self.label_column]

    def _ensure_fetcher(self):
        if os.getpid() != self._pid:
            self._pid = os.getpid()
            self._fetcher = None
            self._lock = threading.Lock()
        if self._fetcher is None:
            self._fetcher = data_fetcher_creator(
                self.cfg["data_fetcher_config"],
                self.cfg["cloud_identifier"],
                "pack",
                fault=self.fault,
            )
        return self._fetcher

    @property
    def fetcher(self):
        return self._ensure_fetcher()

    def _maybe_prefetch(self, idx: int) -> None:
        if not self.prefetch or len(self.records) <= 1:
            return
        rec = self.records[(idx + self.prefetch_stride) % len(self.records)]
        self.fetcher.prefetch_frames(
            [
                {
                    "dat_name": rec["dat_name"],
                    "time_stamp": rec["ts"],
                    "lance_infos": [(rec["pack_key"], self.columns)],
                }
            ]
        )
        self._prefetch_requests += 1

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fetcher = self._ensure_fetcher()
        if self.prefetch:
            self._maybe_prefetch(idx)
        skipped = False
        last_exc: Optional[BaseException] = None
        for _attempt in range(self.max_resample + 1):
            rec = self.records[idx % len(self.records)]
            try:
                payload = fetcher.fetch_frame_data(
                    rec["dat_name"], rec["ts"], [(rec["pack_key"], self.columns)]
                )[0]
                sample = make_sample(payload, self.camera_columns, self.label_column, self.model_size)
                sample["skip"] = torch.tensor(skipped, dtype=torch.bool)
                with self._lock:
                    self._samples += 1
                    if skipped:
                        self._skips += 1
                    self._flush_stats_locked()
                return sample
            except Exception as exc:  # bad frame -> resample, mark skip
                last_exc = exc
                with self._lock:
                    self._errors += 1
                skipped = True
                idx = random.randrange(len(self.records))
        raise RuntimeError(
            f"edge dataset failed after {self.max_resample + 1} resamples: {last_exc}"
        ) from last_exc

    def _flush_stats_locked(self) -> None:
        try:
            stats = self._fetcher.stats() if self._fetcher is not None else {}
        except Exception:
            stats = {}
        payload = {
            "pid": os.getpid(),
            "samples": self._samples,
            "skips": self._skips,
            "errors": self._errors,
            "prefetch_requests": self._prefetch_requests,
            "fetch_total": stats.get("fetch_total", 0),
            "error_count": stats.get("error_count", 0),
            "slow_count": stats.get("slow_count", 0),
            "bytes_read": stats.get("bytes_read", 0),
            "requests": stats.get("requests", 0),
            "cache_hits": stats.get("cache_hits", 0),
            "prefetch_issued": stats.get("prefetch_issued", 0),
            "source_counter": stats.get("source_counter", {}),
            "source_ratios": stats.get("source_ratios", {}),
        }
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stats_dir / f".worker_{os.getpid()}.tmp"
        dst = self.stats_dir / f"worker_{os.getpid()}.json"
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, dst)

    def _flush_stats(self) -> None:
        with self._lock:
            self._flush_stats_locked()

    def close(self) -> None:
        self._flush_stats()
        if self._fetcher is not None:
            self._fetcher.close()
            self._fetcher = None
