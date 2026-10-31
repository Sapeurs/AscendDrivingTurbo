# -*- coding: utf-8 -*-
"""统计模型参数量 / 各子模块占比 / 单次前向 FLOPs。

    python tools/count_params.py configs_mmengine/sft_100m_nuplan.py
    python tools/count_params.py configs_mmengine/sft_9m_nuplan.py
    python tools/count_params.py configs_mmengine/sft_100m_nuplan.py \
        --cfg-options model.d_model=512 model.head_layers=2

也支持直接给一层层数组合，方便做规模扫描：
    python tools/count_params.py --sweep
"""

import argparse
import os
import sys

import torch
from mmengine.config import Config, DictAction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import models.mmengine_api as api  # noqa: E402,F401  注册
from mmengine.registry import MODELS  # noqa: E402


def count(model_cfg, with_flops=True):
    model = MODELS.build(model_cfg)
    net = model.model
    net.eval()
    total = sum(p.numel() for p in net.parameters())
    rows = []
    for name in ("adapter", "fusion", "head", "selector"):
        sub = getattr(net, name, None)
        if sub is not None:
            rows.append((name, sum(p.numel() for p in sub.parameters())))

    flops = None
    if with_flops:
        from torch.utils.flop_counter import FlopCounterMode
        mc = net.mc
        b = 1
        batch = {
            "agents": torch.randn(b, mc.max_agents, mc.agent_hist, mc.agent_feat_dim),
            "agent_mask": torch.ones(b, mc.max_agents, dtype=torch.bool),
            "agent_future": torch.randn(b, mc.max_agents, mc.traj_len, 2),
            "agent_boxes": torch.randn(b, mc.max_agents, 5),
            "map_lines": torch.randn(b, mc.max_map_lines, mc.map_points, mc.map_point_dim),
            "map_mask": torch.ones(b, mc.max_map_lines, dtype=torch.bool),
            "navi": torch.randn(b, mc.navi_points, mc.navi_dim),
            "ego": torch.randn(b, mc.ego_dim),
            "speed_limit": torch.rand(b) * 10 + 5,
            "gt_traj": torch.randn(b, mc.traj_len, 4),
        }
        with torch.no_grad():
            fc = FlopCounterMode(display=False)
            with fc:
                net.forward_train(batch)
            flops = fc.get_total_flops()
    return total, rows, flops, net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", help="MMEngine 配置文件")
    ap.add_argument("--cfg-options", nargs="+", action=DictAction)
    ap.add_argument("--sweep", action="store_true", help="打印规模扫描表")
    args = ap.parse_args()

    if args.sweep:
        print(f"{'d':>5}{'heads':>7}{'blocks':>8}{'fusion':>8}{'params':>15}{'MB(fp32)':>10}")
        # 固定 agent1 + map1 + selector1 + DiT 4 层(8 块) = 11 块，剩余给 fusion
        for d in (256, 384, 512, 640, 768, 896, 1024):
            heads = max(8, d // 64)
            for blocks in (11, 13, 14, 16, 20, 24):
                fusion = blocks - 11
                if fusion < 1:
                    continue
                cfg = dict(type="PlanningNet", d_model=d, n_heads=heads,
                           ffn_ratio=4, count_params=False,
                           agent_layers=1, map_layers=1,
                           fusion_layers=fusion, head_layers=4, selector_layers=1)
                total, _, _, _ = count(cfg, with_flops=False)
                mark = "  ← 100M 预设" if ((d, blocks) == (768, 14)) else ""
                print(f"{d:>5}{heads:>7}{blocks:>8}{fusion:>8}{total:>15,}"
                      f"{total * 4 / 2**20:>10.1f}{mark}")
        return

    if not args.config:
        ap.error("需要配置文件，或用 --sweep")
    cfg = Config.fromfile(args.config)
    model_cfg = dict(cfg.model)
    if args.cfg_options:
        for k, v in args.cfg_options.items():
            if k.startswith("model."):
                model_cfg[k[len("model."):]] = v
    model_cfg["count_params"] = False
    total, rows, flops, net = count(model_cfg)

    mc = net.mc
    n_blocks = (getattr(mc, "agent_layers", 1) + getattr(mc, "map_layers", 1)
                + getattr(mc, "navi_layers", 0) + mc.fusion_layers
                + 2 * mc.head_layers + getattr(mc, "selector_layers", 1))
    print(f"配置 {args.config}")
    print(f"  d_model={mc.d_model}  n_heads={mc.n_heads}  ffn_ratio={mc.ffn_ratio}")
    print(f"  注意力块：agent {getattr(mc, 'agent_layers', 1)} + map {getattr(mc, 'map_layers', 1)}"
          f" + navi {getattr(mc, 'navi_layers', 0)} + fusion {mc.fusion_layers}"
          f" + head {2 * mc.head_layers}（{mc.head_layers} 层×2）"
          f" + selector {getattr(mc, 'selector_layers', 1)} = {n_blocks}")
    print(f"  总参数 {total:,} ({total / 1e6:.2f} M)  fp32 {total * 4 / 2**20:.1f} MB")
    for name, n in rows:
        print(f"    {name:<10}{n:>13,}{n / total:>8.1%}")
    if flops:
        print(f"  训练前向（单样本）{flops / 1e6:.1f} MFLOPs")


if __name__ == "__main__":
    main()
