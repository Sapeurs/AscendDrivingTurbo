"""Train TinyDriveNet from local raw frames or from on-demand fetched packs."""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from drive_demo.config import load_yaml, repo_path, section
from drive_demo.data.edge_dataset import EdgeDataset
from drive_demo.data.raw_dataset import RawDataset
from drive_demo.metrics import (
    aggregate_worker_stats,
    dir_size_bytes,
    summarize_latencies,
    write_json,
)
from drive_demo.model import TinyDriveNet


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
