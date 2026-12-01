"""Train TinyDriveNet from local raw frames or from on-demand fetched packs.

Self-contained template: run this file together with ``edge_dataset.py`` and
``index_store.py`` in the same directory (copy the whole ``templates/adapters``
folder into your project, or execute from it).  On top of the siblings it only
needs ``data_fetcher`` (copy ``templates/data_fetcher`` to the project root)
plus numpy / torch / PyYAML.

Project YAML layout expected by ``section()`` (default ``configs/train.yaml``,
override the file with ``EDGE_SECTION_CONFIG``):

    epochs: 3
    batch_size: 8
    workers: 2
    device: npu
    LOCAL:                       # legacy "download everything first" baseline
      raw_root: data/local
      ann_path: data/local/ann_raw.json
    EDGE:                        # on-demand fetch
      ann_path: data/packs/ann.json
      cache_dir: data/edge_cache
      data_fetcher_config: configs/data_fetcher.yaml
      cloud_identifier: LOCAL    # or OBS
      ann_key: ann.json          # only for OBS
      camera_columns: [cam_front, cam_front_left, cam_front_right]
      label_column: label
      model_size: [96, 192]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from edge_dataset import EdgeDataset, make_sample

# --- inlined small tools (originally imported from the unshipped demo
# packages config/metrics; stdlib + PyYAML only) ------------------------------
REPO_ROOT = Path(os.environ.get("EDGE_REPO_ROOT") or Path.cwd())
SECTION_CONFIG = os.environ.get("EDGE_SECTION_CONFIG", "configs/train.yaml")


def repo_path(rel) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml(path) -> Dict[str, Any]:
    p = repo_path(path)
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def section(name: str) -> Dict[str, Any]:
    cfg = load_yaml(SECTION_CONFIG)
    if name not in cfg:
        known = ", ".join(sorted(k for k in cfg if k != "BASE")) or "<none>"
        raise KeyError(f"section {name!r} missing from {SECTION_CONFIG}; sections: {known}")
    return dict(cfg[name])


def edge_section() -> str:
    return os.environ.get("EDGE_SECTION", "EDGE")


def write_json(path, obj: Any) -> None:
    p = repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def dir_size_bytes(path) -> int:
    root = Path(path)
    if not root.exists():
        return 0
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def summarize_latencies(samples_ms: List[float]) -> Dict[str, float]:
    vals = sorted(float(v) for v in samples_ms)
    if not vals:
        return {"count": 0, "min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}

    def pct(p: float) -> float:
        k = max(0, min(len(vals) - 1, int(math.ceil(p / 100.0 * len(vals))) - 1))
        return round(vals[k], 3)

    return {
        "count": len(vals),
        "min": round(vals[0], 3),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": pct(50),
        "p95": pct(95),
        "p99": pct(99),
        "max": round(vals[-1], 3),
    }


def aggregate_worker_stats(stats_dir) -> Dict[str, Any]:
    """Sum the per-worker JSON stats files written by EdgeDataset."""
    root = Path(stats_dir)
    totals: Dict[str, Any] = {
        "workers": 0,
        "samples": 0,
        "skips": 0,
        "errors": 0,
        "prefetch_requests": 0,
        "fetch_total": 0,
        "error_count": 0,
        "slow_count": 0,
        "bytes_read": 0,
        "requests": 0,
        "cache_hits": 0,
        "prefetch_issued": 0,
    }
    source_counter: Dict[str, Dict[str, int]] = {}
    numeric_keys = [k for k in totals if k != "workers"]
    if root.exists():
        for f in sorted(root.glob("worker_*.json")):
            try:
                w = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            totals["workers"] += 1
            for k in numeric_keys:
                totals[k] += int(w.get(k, 0) or 0)
            for col, src in (w.get("source_counter") or {}).items():
                agg = source_counter.setdefault(str(col), {})
                for s, c in (src or {}).items():
                    agg[str(s)] = agg.get(str(s), 0) + int(c or 0)
    totals["source_counter"] = source_counter
    totals["source_ratios"] = {
        col: {s: round(c / max(sum(agg.values()), 1), 4) for s, c in agg.items()}
        for col, agg in source_counter.items()
    }
    totals["error_ratio"] = round(totals["error_count"] / max(totals["fetch_total"], 1), 6)
    totals["slow_ratio"] = round(totals["slow_count"] / max(totals["fetch_total"], 1), 6)
    return totals


# --- inlined legacy baseline dataset (originally imported from the unshipped
# demo raw-dataset module; the "download everything first" path) ---------------
class RawDataset(Dataset):
    """Baseline Dataset over fully local frames: {raw_root}/{dat_name}/{ts}/
    with {cam}.jpg files and label.pkl, listed via the raw annotation JSON."""

    def __init__(self, cfg: Dict[str, Any], raw_root, ann_path):
        self.camera_columns = list(cfg["camera_columns"])
        self.label_column = cfg["label_column"]
        self.model_size = cfg.get("model_size", (96, 192))
        self.raw_root = repo_path(raw_root)
        ann = json.loads(repo_path(ann_path).read_text(encoding="utf-8"))
        self.records: List[Tuple[str, str]] = [
            (dat["dat_name"], str(frame["ts"])) for dat in ann["dats"] for frame in dat["frames"]
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        dat_name, ts = self.records[idx % len(self.records)]
        frame_dir = self.raw_root / dat_name / ts
        payload = {cam: (frame_dir / f"{cam}.jpg").read_bytes() for cam in self.camera_columns}
        payload[self.label_column] = (frame_dir / "label.pkl").read_bytes()
        sample = make_sample(payload, self.camera_columns, self.label_column, self.model_size)
        sample["skip"] = torch.tensor(False, dtype=torch.bool)
        return sample


# --- inlined demo model (originally imported from the unshipped demo model
# package; same interface: forward(images [B, cams*3, H, W], speed [B])) ------
class TinyDriveNet(nn.Module):
    """Minimal demo net: shared conv trunk over stacked cameras + speed fusion."""

    def __init__(self, in_channels: int, num_classes: int = 3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.speed = nn.Linear(1, 8)
        self.head = nn.Linear(32 + 8, num_classes)

    def forward(self, images: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        feats = self.trunk(images).flatten(1)
        spd = torch.relu(self.speed(speed.float().reshape(-1, 1)))
        return self.head(torch.cat([feats, spd], dim=1))


def _setup_npu(device_arg: str) -> torch.device:
    if device_arg.startswith("npu"):
        try:
            import torch_npu  # noqa: F401

            idx = int(device_arg.split(":")[1]) if ":" in device_arg else 0
            torch.npu.set_device(idx)
            return torch.device(f"npu:{idx}")
        except Exception as exc:  # pragma: no cover
            print(f"[warn] NPU unavailable ({exc}); falling back to CPU")
            return torch.device("cpu")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def ensure_ann(cfg: Dict[str, Any], *, force: bool = False) -> Path:
    """Materialise the (small) annotation index locally."""
    local = Path(cfg["ann_path"])
    if local.exists() and not force and local.stat().st_size > 0:
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    if cfg["cloud_identifier"] == "OBS" and cfg.get("ann_key"):
        from data_fetcher import load_config
        from data_fetcher.stores import make_store

        store = make_store(load_config(cfg["data_fetcher_config"], "OBS"))
        try:
            data = store.read_all(cfg["ann_key"])
        finally:
            store.close()
    else:
        data = repo_path("data/packs/ann.json").read_bytes()
    tmp = local.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, local)
    return local


def build_dataset(cfg: Dict[str, Any], args) -> Tuple[torch.utils.data.Dataset, Dict[str, Any]]:
    info: Dict[str, Any] = {}
    if args.dataset == "legacy":
        ds = RawDataset(cfg, cfg["raw_root"], cfg["ann_path"])
        info["data_root"] = cfg["raw_root"]
        info["disk_bytes"] = dir_size_bytes(repo_path(cfg["raw_root"]))
    else:
        ann_path = ensure_ann(cfg)
        stats_dir = str(repo_path(cfg["stats_dir"]))
        fault = None
        if args.fault_fail_rate > 0:
            fault = {"fail_rate": args.fault_fail_rate, "delay_ms": args.fault_delay_ms}
        ds = EdgeDataset(
            cfg,
            str(ann_path),
            cfg["cache_dir"],
            stats_dir,
            prefetch=bool(args.prefetch),
            prefetch_stride=args.prefetch_stride,
            fault=fault,
            force_refresh=args.force_refresh_index,
        )
        info["data_root"] = cfg["cache_dir"]
        info["index_fp"] = ds.index_fp
        info["disk_bytes"] = dir_size_bytes(cfg["cache_dir"])
    info["num_samples"] = len(ds)
    return ds, info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["legacy", "edge"], required=True)
    parser.add_argument("--edge-section", default="EDGE")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit-steps", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--prefetch-stride", type=int, default=1)
    parser.add_argument("--force-refresh-index", action="store_true")
    parser.add_argument("--fault-fail-rate", type=float, default=0.0)
    parser.add_argument("--fault-delay-ms", type=float, default=0.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    train_cfg = load_yaml(args.config)
    args.epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 3))
    args.batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 8))
    args.workers = args.workers if args.workers is not None else int(train_cfg.get("workers", 2))
    args.device = args.device or train_cfg.get("device", "npu")
    seed = int(train_cfg.get("seed", 7))

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        dist.init_process_group(backend="hccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if args.device.startswith("npu"):
        args.device = f"npu:{local_rank}"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = section(args.edge_section if args.dataset == "edge" else "LOCAL")
    cfg.setdefault("stats_dir", train_cfg.get("stats_dir", "reports/stats"))
    if cfg.get("data_fetcher_config"):
        cfg["data_fetcher_config"] = str(repo_path(cfg["data_fetcher_config"]))

    stats_dir = repo_path(cfg["stats_dir"])
    if stats_dir.exists() and rank == 0:
        for f in stats_dir.glob("worker_*.json"):
            f.unlink()

    startup = time.time()
    dataset, data_info = build_dataset(cfg, args)
    startup_seconds = time.time() - startup

    sampler = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(), rank=rank, shuffle=True, seed=seed
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=False,
        drop_last=True,
        worker_init_fn=lambda wid: torch.manual_seed(seed + wid),
    )

    device = _setup_npu(args.device)
    model = TinyDriveNet(in_channels=len(cfg["camera_columns"]) * 3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg.get("lr", 1e-3)))
    loss_fn = nn.CrossEntropyLoss()

    steps = []
    epoch_summary = []
    for epoch in range(args.epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        total_loss = 0.0
        correct = 0
        seen = 0
        skips = 0
        epoch_times = []
        for step, batch in enumerate(loader):
            if args.limit_steps and step >= args.limit_steps:
                break
            images = batch["images"].to(device)
            speed = batch["speed"].to(device)
            labels = batch["label"].to(device)
            skip = batch["skip"].to(device).bool()

            start = time.perf_counter()
            logits = model(images, speed)
            if skip.any() and (~skip).any():
                loss = loss_fn(logits[~skip], labels[~skip])
            else:
                loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            _sync(device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            epoch_times.append(elapsed_ms)

            valid = ~skip
            seen += int(valid.sum().item())
            skips += int(skip.sum().item())
            if valid.any():
                correct += int((logits[valid].argmax(dim=1) == labels[valid]).sum().item())
            total_loss += float(loss.item()) * max(int(valid.sum().item()), 1)
            steps.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "loss": round(float(loss.item()), 6),
                    "ms": round(elapsed_ms, 3),
                    "batch": int(labels.numel()),
                    "skips": int(skip.sum().item()),
                }
            )
        mean_loss = total_loss / max(seen, 1)
        acc = correct / max(seen, 1)
        epoch_summary.append(
            {
                "epoch": epoch,
                "loss": round(mean_loss, 6),
                "acc": round(acc, 4),
                "steps": len(epoch_times),
                "skips": skips,
                "step_ms": summarize_latencies(epoch_times),
            }
        )
        if rank == 0:
            print(f"epoch {epoch}: loss={mean_loss:.4f} acc={acc:.4f} steps={len(epoch_times)} skips={skips}")

    del loader
    gc.collect()
    time.sleep(0.5)
    worker_stats = aggregate_worker_stats(stats_dir)
    if hasattr(dataset, "close"):
        dataset.close()
    disk_bytes = dir_size_bytes(
        repo_path(cfg["cache_dir"]) if args.dataset == "edge" else repo_path(cfg["raw_root"])
    )

    metrics = {
        "mode": args.dataset,
        "tag": args.tag,
        "device": str(device),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "distributed": distributed,
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "prefetch": bool(args.dataset == "edge" and args.prefetch),
        "startup_seconds": round(startup_seconds, 3),
        "data": data_info,
        "disk_bytes": disk_bytes,
        "steps": steps if rank == 0 else [],
        "epochs_summary": epoch_summary if rank == 0 else [],
        "worker_stats": worker_stats,
        "step_ms_overall": summarize_latencies([s["ms"] for s in steps]),
        "final_loss": epoch_summary[-1]["loss"] if epoch_summary else None,
        "final_acc": epoch_summary[-1]["acc"] if epoch_summary else None,
    }
    out = args.out or f"reports/metrics_{args.dataset}.json"
    if rank == 0:
        write_json(repo_path(out), metrics)
        print(json.dumps({k: metrics[k] for k in ("mode", "final_loss", "final_acc", "startup_seconds", "disk_bytes")}, ensure_ascii=False))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
