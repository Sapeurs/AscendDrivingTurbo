# -*- coding: utf-8 -*-
"""用 MMEngine 的配置 + 指标，单独评估一个权重（不训练）。

    python tools/eval_mmengine.py configs_mmengine/sft_100m_nuplan.py \
        --checkpoint work_dirs/cmp_100m/epoch_20.pth

走的是 `PlanningMetric`（l2_sel / l2_best / reward / hard），与训练时的验证口径
完全一致，方便离线对账或对比不同 checkpoint。
"""

import argparse
import os
import sys

import torch
from mmengine.config import Config, DictAction
from mmengine.registry import METRICS, MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import models.mmengine_api as api  # noqa: E402,F401  注册
from models.mmengine_api import PlanningMetric  # noqa: E402

METRICS.register_module(module=PlanningMetric, force=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cfg-options", nargs="+", action=DictAction)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    model = MODELS.build(cfg.model)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[eval] 载入 {args.checkpoint}：缺失 {len(missing)} / 多余 {len(unexpected)}")

    from torch.utils.data import DataLoader
    from models.mmengine_api import PlanningWindowDataset

    ds = PlanningWindowDataset(cfg.cache_path, split=args.split,
                               val_ratio=cfg.get("val_ratio", 0.15), seed=0)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=torch.utils.data.dataloader.default_collate)
    print(f"[eval] {args.split} 样本 {len(ds)}")

    metric = METRICS.build(cfg.val_evaluator)
    model.eval()
    for batch in dl:
        metric.process(batch, model.val_step(batch))
    res = metric.compute_metrics(metric.results)
    for k, v in sorted(res.items()):
        print(f"  {k:<16}{v:>10.4f}")


if __name__ == "__main__":
    main()
