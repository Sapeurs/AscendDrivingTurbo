"""Inference script for the planning & control model.

用法：
    python inference.py                                  # 随机权重 demo
    python inference.py --checkpoint checkpoints/final.pt
    python inference.py --num_steps 1 --show_all         # 单步生成 + 打印全部候选
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import get_config
from data.loaders import build_dataloader
from models.anchor_prior import ANCHOR_NAMES
from models.planning_model import PlanningControlModel
from reward.reward import RewardScorer


def get_device():
    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu")
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run(args):
    device = get_device()
    cfg = get_config()
    cfg.infer.num_steps = args.num_steps
    cfg.infer.select_mode = args.select

    model = PlanningControlModel(cfg).to(device)
    model.eval()

    if args.checkpoint and os.path.exists(args.checkpoint):
        state = torch.load(args.checkpoint, map_location=device)
        # 兼容两种存法：MMEngine Runner 存的是 {"state_dict": ...} 且键带 "model." 前缀
        # （因为它把模型挂在 runner.model 下）；早期手写循环存的是 {"model_state_dict": ...}。
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict"):
                if key in state:
                    state = state[key]
                    break
        if isinstance(state, dict) and state and all(k.startswith("model.") for k in state):
            state = {k[len("model."):]: v for k, v in state.items()}
        model.load_state_dict(state)
        print(f"loaded checkpoint: {args.checkpoint}")
    else:
        print("no checkpoint -> random weights (demo mode)")

    loader = build_dataloader(getattr(args, "data", "mock"), cfg=cfg, batch_size=1,
                              num_samples=4, shuffle=False,
                              cache=args.ngsim_cache if getattr(args, "data", "mock") == "ngsim"
                              else getattr(args, "nuplan_cache", None))
    scorer = RewardScorer(cfg, spec_path=args.reward_config)

    if args.print_reward:
        print("\n--- reward config ---")
        print(scorer.describe())
        print()

    for idx, batch in enumerate(loader):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        results = model.inference(batch, scorer=scorer, select=args.select)
        res = results[0]

        print(f"\n--- frame {idx} ---")
        print(f"candidates: {res['traj_all'].shape[0]}, steps: {cfg.infer.num_steps}, "
              f"select: {res['selected_by']}")

        if args.show_all:
            for m in range(res["traj_all"].shape[0]):
                name = ANCHOR_NAMES[m] if m < len(ANCHOR_NAMES) else f"anchor{m}"
                end = res["traj_all"][m, -1, :2].tolist()
                print(
                    f"  [{m}] {name:<6} score={res['scores'][m].item():>7.3f} "
                    f"p={res['anchor_probs'][m].item():.3f} "
                    f"end=({end[0]:6.2f}, {end[1]:6.2f})"
                )

        best = res["traj"]
        end = best[-1, :2].tolist()
        print(f"selected -> score={res['scores'].max().item():.3f} end=({end[0]:.2f}, {end[1]:.2f})")
        print("waypoints (x, y):")
        dt = cfg.model.traj_dt
        for t in range(best.shape[0]):
            print(f"  t={(t + 1) * dt:.1f}s  ({best[t, 0]:6.2f}, {best[t, 1]:6.2f})")


def main():
    parser = argparse.ArgumentParser(description="Inference: Planning & Control")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num_steps", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument(
        "--select",
        type=str,
        default="veto_then_learned",
        choices=["reward", "prior", "learned", "veto_then_learned", "none"],
        help="多候选决策策略：reward=规则打分 / prior=意图分数 s_k / "
             "learned=简化选择器 fine 分数（v2 §4.6）/ "
             "veto_then_learned（默认）=规则硬否决剔除后按 fine 排序 / none=返回全部",
    )
    parser.add_argument("--show_all", action="store_true")
    parser.add_argument("--data", type=str, default="mock",
                        choices=["mock", "ngsim", "nuplan"],
                        help="推理用的数据源")
    parser.add_argument("--ngsim-cache", type=str, default=None)
    parser.add_argument("--nuplan-cache", type=str, default="data/nuplan_samples")
    parser.add_argument(
        "--reward-config",
        type=str,
        default=None,
        help="reward 打分配置文件（.toml/.json），覆盖 reward/defaults.py",
    )
    parser.add_argument(
        "--print-reward",
        action="store_true",
        help="打印当前生效的 reward 分项、权重和参数",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
