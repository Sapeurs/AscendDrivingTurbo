# -*- coding: utf-8 -*-
"""训练前提自检：环境 / 依赖 / 数据 / 权重 / 单步耗时。

在跑任何训练之前先执行，把「文档里的前提」变成可执行检查：

    python tools/preflight.py                                  # 默认 9M 配置
    python tools/preflight.py -c configs_mmengine/sft_100m_nuplan.py
    python tools/preflight.py -c configs_mmengine/sft_100m_nuplan.py --step 1

退出码 0 = 全部通过（允许 WARN）；非 0 = 有 FAIL，别开始训练。
"""

import argparse
import glob
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
_rows = []


def check(name, ok, detail="", warn_only=False):
    tag = OK if ok else (WARN if warn_only else FAIL)
    _rows.append((tag, name, detail))
    print(f"{tag} {name:<34}{detail}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="configs_mmengine/sft_9m_nuplan.py")
    ap.add_argument("--data", default=None, help="覆盖数据缓存路径")
    ap.add_argument("--step", action="store_true", help="跑一次 fwd+bwd 测耗时（较慢）")
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    print("=" * 78)
    print("规划模型训练前提自检")
    print("=" * 78)

    # ---------- 1. Python / 框架 ----------
    check("Python 版本", sys.version_info[:2] >= (3, 9),
          f"{sys.version.split()[0]}（需 ≥3.9）")

    try:
        import torch
        check("torch 可导入", True, torch.__version__)
    except Exception as exc:                                    # noqa: BLE001
        check("torch 可导入", False, repr(exc))
        return _summary()

    import numpy as np
    np_ver = tuple(int(x) for x in np.__version__.split(".")[:2])
    torch22 = torch.__version__.startswith("2.2")
    check("numpy 与 torch 匹配", not (torch22 and np_ver >= (2, 0)),
          f"numpy {np.__version__}" + ("（torch 2.2 需 numpy<2）" if torch22 else ""))

    dev = "cpu"
    if hasattr(torch, "npu") and torch.npu.is_available():
        dev = "npu"
    elif torch.cuda.is_available():
        dev = "cuda"
    check("计算设备", True, f"{dev}" + ("" if dev != "cpu" else "（CPU 训练会慢，见文档 §11.6）"))

    for mod, hint in (("mmengine", "pip install --no-deps mmengine==0.10.7"),
                      ("cv2", "pip install --no-deps opencv-python-headless"),
                      ("matplotlib", "pip install --no-deps matplotlib==3.8.4 …"),
                      ("yapf", "pip install --no-deps yapf")):
        try:
            m = __import__(mod)
            check(f"依赖 {mod}", True, getattr(m, "__version__", "?"))
        except Exception:                                       # noqa: BLE001
            check(f"依赖 {mod}", False, f"缺失 → {hint}")

    # ---------- 2. 配置 ----------
    from mmengine.config import Config
    import models.mmengine_api as api                            # noqa: F401  注册
    from mmengine.registry import MODELS

    if not os.path.exists(args.config):
        check("配置文件存在", False, args.config)
        return _summary()
    cfg = Config.fromfile(args.config)
    check("配置文件存在", True, args.config)

    model_cfg = dict(cfg.model)
    model_cfg["count_params"] = False
    try:
        model = MODELS.build(model_cfg)
        total = sum(p.numel() for p in model.parameters())
        check("模型可构建", True, f"{total:,} 参数（{total / 1e6:.2f} M）")
    except Exception as exc:                                    # noqa: BLE001
        check("模型可构建", False, repr(exc))
        return _summary()

    # ---------- 3. 数据 ----------
    cache = args.data or cfg.get("cache_path", "data/nuplan_samples")
    if not os.path.exists(cache):
        check("数据缓存存在", False, f"{cache} 不存在 → 先跑 python data/nuplan/nuplan_dataset.py")
        return _summary()
    if os.path.isdir(cache):
        parts = sorted(glob.glob(os.path.join(cache, "*.pt")))
        size_mb = sum(os.path.getsize(p) for p in parts) / 2 ** 20
        note = f"{len(parts)} 个分片"
    else:
        size_mb = os.path.getsize(cache) / 2 ** 20
        note = "单文件"
    samples = api.load_cache(cache)
    n = len(samples)
    check("数据缓存存在", True, f"{cache}  {size_mb:.1f} MB  {n} 个样本（{note}）")

    need = ("agents", "agent_mask", "map_lines", "map_mask", "navi", "ego",
            "speed_limit", "gt_traj")
    miss = [k for k in need if k not in samples[0]]
    check("数据字段完整", not miss, "缺失 " + str(miss) if miss else "全部齐备")

    mc = model.model.mc
    s0 = samples[0]
    shape_ok = (tuple(s0["agents"].shape) == (mc.max_agents, mc.agent_hist, mc.agent_feat_dim)
                and tuple(s0["map_lines"].shape)[:2] == (mc.max_map_lines, mc.map_points)
                and tuple(s0["gt_traj"].shape)[:2] == (mc.traj_len, 4))
    check("数据形状与配置一致", shape_ok,
          f"agents{tuple(s0['agents'].shape)} map{tuple(s0['map_lines'].shape)} "
          f"gt{tuple(s0['gt_traj'].shape)}")

    val_ratio = cfg.get("val_ratio", 0.15)
    n_val = max(1, int(round(n * val_ratio)))
    check("train/val 可切分", n - n_val >= 20 and n_val >= 5,
          f"train {n - n_val} / val {n_val}（val_ratio={val_ratio}）",
          warn_only=(n < 500))

    # 数据质量抽样（能挡住"空数据/全静止"这类问题）
    gt = torch.stack([s["gt_traj"] for s in samples])[..., :2]
    disp = gt[:, -1].norm(dim=-1)
    check("GT 位移合理", 5.0 < float(disp.median()) < 120.0,
          f"8s 位移中位数 {float(disp.median()):.1f} m（预期 5~120）")
    speed = torch.stack([s["ego"] for s in samples])[:, 0]
    check("自车速度合理", 0.0 <= float(speed.median()) < 40.0,
          f"中位数 {float(speed.median()):.1f} m/s")

    # ---------- 4. 权重 ----------
    init_from = model_cfg.get("init_from")
    sft = os.path.join(ROOT, "checkpoints", "v3_sft", "final.pt")
    if os.path.exists(sft):
        check("Stage A 参考权重", True, f"checkpoints/v3_sft/final.pt "
              f"（{os.path.getsize(sft) / 2**20:.1f} MB，Stage B 可用它初始化）")
    else:
        check("Stage A 参考权重", False, "checkpoints/v3_sft/final.pt 不存在（Stage A 不需要，Stage B 需要）",
              warn_only=True)
    if init_from:
        check("配置里的 init_from 存在", os.path.exists(init_from), init_from)

    # ---------- 5. 磁盘 ----------
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    need_gb = total * 4 * 3 / 2 ** 30 + 0.5      # 权重 + Adam + 余量
    check("磁盘空间", free > need_gb, f"剩余 {free:.1f} GB，单次训练约需 {need_gb:.2f} GB")

    # ---------- 6. 单步 fwd+bwd ----------
    if args.step:
        b = args.batch_size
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
        model.train()
        t0 = time.time()
        out = model(batch, mode="loss")          # PlanningNet 包装 → 内部 forward_train
        t_fwd = time.time() - t0
        t0 = time.time()
        out["total_loss"].backward()
        t_bwd = time.time() - t0
        per_iter = t_fwd + t_bwd
        n_train = n - n_val
        epochs = cfg.train_cfg.get("max_epochs", 30)
        iters = max(1, n_train // cfg.train_dataloader.batch_size)
        est = per_iter * iters * epochs / 60
        check("单步 fwd+bwd", True,
              f"batch {b}: {per_iter * 1000:.0f} ms（fwd {t_fwd * 1000:.0f} / bwd {t_bwd * 1000:.0f}）")
        check("本次训练预估耗时", True,
              f"{epochs} epoch × {iters} iter × {cfg.train_dataloader.batch_size} batch ≈ {est:.1f} min（本机）")

    return _summary()


def _summary():
    n_fail = sum(1 for tag, _, _ in _rows if tag == FAIL)
    n_warn = sum(1 for tag, _, _ in _rows if tag == WARN)
    print("-" * 78)
    if n_fail:
        print(f"结论：{n_fail} 项未通过 —— 先修完再训练（WARN {n_warn} 项）")
    else:
        print(f"结论：全部通过（WARN {n_warn} 项）—— 可以开始训练")
    print("=" * 78)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
