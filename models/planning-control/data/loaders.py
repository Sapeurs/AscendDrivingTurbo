# -*- coding: utf-8 -*-
"""统一的数据源工厂：mock / ngsim / nuplan 三种，Stage1 与 Stage2 共用。

早期 Stage2 写死了 mock，导致「有真实数据也只能在合成场景上做 RL」，
这个模块把选择逻辑收在一处，SFT / GRPO 两条训练路径都走这里。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import get_config  # noqa: E402

KINDS = ("mock", "ngsim", "nuplan")


def build_dataloader(kind="mock", cfg=None, batch_size=4, num_samples=32,
                     shuffle=True, cache=None, num_workers=0):
    """按 kind 造 DataLoader。

    kind="mock"   合成数据（无外部依赖，smoke test 用）
    kind="ngsim"  真实轨迹，需 cache=.pt（prepare_ngsim 生成）
    kind="nuplan" 真实结构化数据，需 cache=.pt（data/nuplan/nuplan_dataset.py 生成）
    """
    cfg = cfg or get_config()
    if kind not in KINDS:
        raise ValueError(f"未知数据源 {kind}，可选 {KINDS}")

    if kind == "mock":
        from data.mock_dataset import get_mock_dataloader

        return get_mock_dataloader(num_samples=num_samples, batch_size=batch_size,
                                   cfg=cfg, shuffle=shuffle,
                                   num_workers=num_workers)

    if not cache or not os.path.exists(cache):
        raise FileNotFoundError(f"--data {kind} 需要 --{kind}-cache 指向缓存 .pt：{cache}")

    if kind == "ngsim":
        from data.ngsim_dataset import get_ngsim_dataloader

        return get_ngsim_dataloader(cache, batch_size=batch_size, shuffle=shuffle)

    from data.nuplan.nuplan_dataset import get_nuplan_dataloader

    return get_nuplan_dataloader(cache, batch_size=batch_size, shuffle=shuffle,
                                 num_workers=num_workers)
