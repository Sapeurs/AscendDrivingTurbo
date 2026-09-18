#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
precision_debugger.py - msprobe 精度数据采集工具

功能：
    - 通过环境变量零侵入地开启 msprobe（ModelSlim Probe）精度数据采集
    - NPU_PRECISION_DUMP_PATH 指定 dump 落盘目录（未设置时工具不启用，返回 None）
    - NPU_PRECISION_DUMP_STEP 指定采集 step，逗号分隔（如 "0,5,10"），
      未设置时使用配置文件中的默认值
    - 基础配置从随仓的 precision_debugger_config.json 加载，可通过参数覆盖

使用方式（嵌入训练脚本）：
    from precision_debugger import init_npu_precision_debugger

    debugger = init_npu_precision_debugger(model)
    if debugger is not None:
        debugger.start()

    for iter_count, batch in enumerate(dataloader):
        train_step(batch)
        if debugger is not None:
            debugger.step()

    if debugger is not None:
        debugger.stop()

    启动训练时开启采集：

        NPU_PRECISION_DUMP_PATH=./dump_data NPU_PRECISION_DUMP_STEP=0,5,10 bash train.sh

    采集结果可配合 msprobe 的精度比对脚本定位精度问题。

依赖：
    msprobe（函数内按需导入，仅开启采集时需要）
"""

import os
import json
import tempfile

# 随仓发布的默认基础配置
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "precision_debugger_config.json",
)


def _parse_step_list(raw):
    """
    解析逗号分隔的 step 字符串为整数列表。

    参数:
        raw (str): 形如 "0,5,10" 的字符串。

    返回:
        list[int]: step 整数列表。

    异常:
        ValueError: 存在无法解析为整数的元素。
    """
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


def init_npu_precision_debugger(model, config_path=None):
    """
    初始化 msprobe PrecisionDebugger（环境变量驱动，未启用时返回 None）。

    参数:
        model (torch.nn.Module): 需要钩取的模型对象。
        config_path (str): msprobe 基础配置文件路径，
            默认使用随仓的 precision_debugger_config.json。

    返回:
        msprobe.pytorch.PrecisionDebugger: 已配置的采集器实例；
        未设置 NPU_PRECISION_DUMP_PATH 时返回 None。

    说明:
        - NPU_PRECISION_DUMP_PATH 未设置时视为关闭采集，直接返回 None；
        - 内部基于基础配置生成临时配置文件（注入 dump_path / step）后
          传给 PrecisionDebugger，原基础配置文件不会被修改；
        - 采集器会固定随机种子（seed_all），保证精度比对可复现；
        - 调用方拿到实例后自行调用 start() / step() / stop()。
    """
    dump_dir = os.environ.get("NPU_PRECISION_DUMP_PATH")
    if not dump_dir:
        return None

    from msprobe.pytorch import PrecisionDebugger, seed_all

    seed_all(mode=True)

    base_config_path = config_path or DEFAULT_CONFIG_PATH
    with open(base_config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    config["dump_path"] = dump_dir

    dump_step = os.environ.get("NPU_PRECISION_DUMP_STEP")
    if dump_step:
        config["step"] = _parse_step_list(dump_step)

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_f:
        json.dump(config, tmp_f, indent=2)

    return PrecisionDebugger(config_path=tmp_path, model=model)
