# -*- coding: utf-8 -*-
"""用 MMEngine Runner 训练/验证规划模型。

    python train_mmengine.py configs_mmengine/sft_100m_nuplan.py
    python train_mmengine.py configs_mmengine/sft_100m_nuplan.py --work-dir work_dirs/exp1
    python train_mmengine.py configs_mmengine/sft_100m_nuplan.py \
        --cfg-options model.d_model=512 model.head_layers=3 train_cfg.max_epochs=1
    python train_mmengine.py configs_mmengine/sft_100m_nuplan.py --resume auto

只做两件事：把 `models.mmengine_api` 里的 Registry 注册进来，然后交给 Runner。
所有超参都在配置文件里（支持 `_base_` 继承与 `--cfg-options` 覆盖）。
"""

import argparse
import os
import sys

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import models.mmengine_api  # noqa: E402,F401  注册 MODELS / DATASETS / METRICS


def _patch_collect_env():
    """Windows + Python 3.12：mmengine 的 collect_env() 会尝试初始化 MSVC 编译器，
    没装 VS C++ Build Tools 时直接抛 PlatformError，导致 Runner 根本建不起来
    （与训练本身无关，它只是往日志里写环境信息）。
    这里降级为「记录失败原因」，不让环境探测挡住训练。"""
    try:
        import mmengine.runner.runner as _runner_mod
        from mmengine.utils.dl_utils import collect_env as _collect_env

        def _safe_collect_env(*args, **kwargs):
            try:
                return _collect_env(*args, **kwargs)
            except Exception as exc:                       # noqa: BLE001
                return {"sys.platform": sys.platform, "collect_env_error": repr(exc)}

        _runner_mod.collect_env = _safe_collect_env
    except Exception:                                      # noqa: BLE001
        pass


_patch_collect_env()


def parse_args():
    ap = argparse.ArgumentParser("MMEngine runner for planning-control")
    ap.add_argument("config", help="配置文件路径（.py）")
    ap.add_argument("--work-dir", default=None, help="覆盖 cfg.work_dir")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="断点续训：--resume 或 --resume <path>")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--cfg-options", nargs="+", action=DictAction,
                    help="覆盖配置，如 model.d_model=512 train_cfg.max_epochs=1")
    ap.add_argument("--print-config", action="store_true", help="只打印最终配置")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if args.work_dir:
        cfg.work_dir = args.work_dir
    if args.resume:
        cfg.resume = True
        cfg.load_from = None
        if args.resume != "auto":
            cfg.load_from = args.resume
    if args.no_validate:
        cfg.train_cfg.val_interval = 10 ** 9

    if args.print_config:
        print(cfg.pretty_text)
        return

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()
