#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
loss_graph_check.py - 分布式训练 Loss 一致性检测工具（反向断图 / 前向 loss 缺失检测）

功能：
    - 自动检测分布式训练中各 rank 间 loss 计算不一致的问题，覆盖两类场景：
      1. 反向图断裂（断图）：某卡因数据缺失导致 loss 计算分支不同，
         各 rank 的 gradFn 不一致；若该 loss 独占参数，反向集合通信
         缺少对端，会进一步引发 HCCL 通信超时 / 训练卡死
      2. 前向 loss 缺失：某卡前向未产出某项 loss（FORWARD_NOT_PRODUCED），
         说明各 rank 的数据或计算分支不一致
    - 检测到问题时，在 rank 0 上打印标记 BROKEN 的各 rank 对比表
    - 注意：BROKEN 不必然导致训练卡死——若断裂的 loss 与其他 loss 共享参数，
      反向仍可正常完成；但这类问题通常意味着业务代码逻辑不严谨
      （各 rank 分支不一致），本工具的价值在于提前暴露并定位此类问题

使用方式（嵌入训练脚本，loss 计算后、反向传播前调用）：
    from loss_graph_check import check_loss_graph_consistency

    loss_dict = criterion(model_out, batch)           # {loss_key: loss_value}
    loss_module_map = {"loss_key": "module_name"}     # 每项 loss 归属的子模块名
    check_loss_graph_consistency(
        loss=loss_dict,
        loss_module_map=loss_module_map,
        rank=rank,
        world_size=world_size,
        iter_count=iter_count,
    )

    指定仅在某些 step 检测（建议，避免每步 all_gather 的通信开销）：

        NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100 bash train.sh

环境变量：
    NPU_CHECK_GRAPH_CONSISTENCY_STEP: 逗号分隔的 step 列表；
        未设置且未传 check_iters 参数时，每个 step 都检测。

依赖：
    torch（模块级依赖），torch.distributed（函数内按需导入）
"""

import os
import sys

import torch


def _parse_step_list(raw):
    """
    解析逗号分隔的 step 字符串为整数列表。

    参数:
        raw (str): 形如 "50,100" 的字符串。

    返回:
        list[int]: step 整数列表。

    异常:
        ValueError: 存在无法解析为整数的元素。
    """
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


def check_loss_graph_consistency(loss, loss_module_map, rank, world_size, iter_count, check_iters=None):
    """
    检测各 rank 的 loss 反向图是否一致，存在断裂时在 rank 0 打印诊断表。

    参数:
        loss (dict): {loss_key: loss_value}，value 为 Tensor 或其他类型。
        loss_module_map (dict): {loss_key: module_name}，标记每项 loss 的归属模块。
        rank (int): 当前进程 rank。
        world_size (int): 总进程数。
        iter_count (int): 当前迭代序号（与过滤列表中的编号保持同一口径即可）。
        check_iters (list[int]): 指定检测的 step 列表；
            默认读取环境变量 NPU_CHECK_GRAPH_CONSISTENCY_STEP，
            两者均未设置时每个 step 都检测。

    说明:
        - 判定规则：同一 loss_key 在部分 rank 上 gradFn 缺失（NONE/MISSING）、
          其余 rank 上正常时，判定为断图（BROKEN）；某 rank 完全缺失该
          loss_key 时标记 FORWARD_NOT_PRODUCED（前向未产出）；
        - BROKEN 不必然导致训练卡死：断裂的 loss 与其他 loss 共享参数时，
          反向仍可正常完成，此时检测结果更多用于暴露各 rank 分支不一致
          的业务逻辑问题；
        - 检测通过 dist.all_gather_object 聚合各 rank 信息，建议通过
          check_iters / 环境变量限定检测 step，降低通信开销；
        - 分布式进程组未初始化时，回退为仅基于本 rank 信息检测。
    """
    import torch.distributed as dist

    if check_iters is None:
        raw = os.environ.get("NPU_CHECK_GRAPH_CONSISTENCY_STEP")
        if raw is not None:
            check_iters = _parse_step_list(raw)
    if check_iters is not None and iter_count not in check_iters:
        return

    local_info = {}
    for k, v in loss.items():
        mod = loss_module_map.get(k, "unknown")
        if isinstance(v, torch.Tensor):
            rg = v.requires_grad
            gf = str(v.grad_fn) if v.grad_fn else "NONE"
            val = f"{v.item():.5f}" if v.numel() == 1 else f"shape={v.shape}"
        else:
            rg, gf, val = False, "NONE", str(type(v).__name__)
        local_info[k] = {"mod": mod, "rg": rg, "gf": gf, "val": val}

    gathered_info = [None for _ in range(world_size)]
    try:
        dist.all_gather_object(gathered_info, local_info)
    except Exception as e:
        print(f"[loss_graph_check] all_gather_object failed ({e}), fall back to local-rank-only check")
        gathered_info = [local_info]

    all_keys = set()
    for info in gathered_info:
        if isinstance(info, dict):
            all_keys.update(info.keys())

    broken_keys = set()
    for key in all_keys:
        has_none = False
        has_real = False

        for r in range(world_size):
            info = gathered_info[r].get(key)
            gf = info.get("gf") if info else "MISSING"
            if gf in ("NONE", "MISSING"):
                has_none = True
            else:
                has_real = True

        if has_none and has_real:
            broken_keys.add(key)

    if not broken_keys:
        return

    if rank == 0:
        print(f"\n{'='*80}")
        print(f"[iter={iter_count}] LOSS BACKWARD GRAPH CONSISTENCY CHECK (BROKEN ONLY)")
        print(f"{'='*80}")

        for key in sorted(broken_keys):
            print(f"[{key}]")
            for r in range(world_size):
                info = gathered_info[r].get(key)
                if info:
                    line = (
                        f"rank{r}: mod={info['mod']} "
                        f"rg={info['rg']} gf={info['gf']} val={info['val']}"
                    )
                    if info["gf"] == "NONE":
                        line += "  !!!!!!BROKEN"
                else:
                    line = f"rank{r}: Missing Loss, FORWARD_NOT_PRODUCED in loss_{key} !!!!!!BROKEN"
                print(line)
            print("-" * 60)

        print("BROKEN GRAPH DETECTED! This can cause HCCL timeout during backward pass.")
        print(f"{'='*80}\n", flush=True)
        sys.stdout.flush()
