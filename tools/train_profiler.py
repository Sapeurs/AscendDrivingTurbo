#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
train_profiler.py - NPU 训练性能采集工具

功能：
    - 通过环境变量零侵入地开启 torch_npu Profiler 采集，不改动训练逻辑
    - NPU_PROFILER_DIR 指定落盘目录（未设置时工具不启用，返回 None）
    - NPU_PROFILER_LEVEL 控制采集级别：
        0 = 不采集调用栈 / 内存 / 算子形状
        1 = 采集调用栈（with_stack）
        2 = 采集调用栈 + 内存（profile_memory）
        3 = 采集调用栈 + 内存 + 算子形状（record_shapes）
    - 采集调度（wait/warmup/active/repeat/skip_first）可通过参数自定义

使用方式（嵌入训练脚本）：
    from train_profiler import init_npu_profiler

    prof = init_npu_profiler()
    if prof is not None:
        prof.start()

    for iter_count, batch in enumerate(dataloader):
        train_step(batch)
        if prof is not None:
            prof.step()

    if prof is not None:
        prof.stop()

    启动训练时开启采集：

        NPU_PROFILER_DIR=./prof_data NPU_PROFILER_LEVEL=2 bash train.sh

    采集结果可用 MindStudio Insight 打开分析。

依赖：
    torch_npu（仅 NPU 环境，函数内按需导入）
"""

import os


def _parse_profiler_level(default=1):
    """
    解析环境变量 NPU_PROFILER_LEVEL 为 0~3 的采集级别。

    参数:
        default (int): 环境变量未设置时使用的默认级别。

    返回:
        int: 采集级别（0~3）。

    异常:
        ValueError: 环境变量不是整数，或不在 0~3 范围内。
    """
    val = os.environ.get("NPU_PROFILER_LEVEL")
    if val is None:
        return default

    try:
        level = int(val)
    except ValueError:
        raise ValueError(f"NPU_PROFILER_LEVEL must be int 0~3, got {val!r}")

    if level not in (0, 1, 2, 3):
        raise ValueError(f"NPU_PROFILER_LEVEL must be 0~3, got {level}")

    return level


def init_npu_profiler(wait=1, warmup=3, active=1, repeat=1, skip_first=10):
    """
    初始化 torch_npu Profiler（环境变量驱动，未启用时返回 None）。

    参数:
        wait (int): 采集调度 wait 阶段的 step 数。
        warmup (int): 采集调度 warmup 阶段的 step 数。
        active (int): 采集调度 active（实际采集）阶段的 step 数。
        repeat (int): 采集调度循环次数。
        skip_first (int): 跳过训练开头的 step 数（避开初始化抖动）。

    返回:
        torch_npu.profiler.profile: 已配置的 Profiler 上下文对象；
        未设置 NPU_PROFILER_DIR 时返回 None。

    说明:
        - NPU_PROFILER_DIR 未设置时视为关闭采集，直接返回 None，训练零开销；
        - 采集级别由 NPU_PROFILER_LEVEL 控制（含义见模块 docstring）；
        - 调用方拿到对象后自行调用 start() / step() / stop()。
    """
    profiler_dir = os.environ.get("NPU_PROFILER_DIR")
    if not profiler_dir:
        return None

    import torch_npu

    level = _parse_profiler_level()
    with_stack = level >= 1
    profile_memory = level >= 2
    record_shapes = level >= 3

    print(
        f"NPU Profiling enabled. "
        f"level={level}, "
        f"with_stack={with_stack}, "
        f"profile_memory={profile_memory}, "
        f"record_shapes={record_shapes}, "
        f"dir={profiler_dir}"
    )

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        l2_cache=False,
        data_simplification=True,
    )

    return torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        with_stack=with_stack,
        profile_memory=profile_memory,
        record_shapes=record_shapes,
        experimental_config=experimental_config,
        schedule=torch_npu.profiler.schedule(
            wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profiler_dir),
    )
