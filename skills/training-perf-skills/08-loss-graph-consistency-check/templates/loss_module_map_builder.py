#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
loss_module_map_builder.py - loss_module_map 辅助构建工具

自动分析 loss dict 结构，辅助构建 {loss_key: module_name} 映射。

使用方式:
    1. 在训练第一步（或 dry run）时调用 analyze_loss_dict
    2. 根据输出的 loss_key 列表，手动标注或自动推断归属模块
    3. 生成最终的 loss_module_map

    # 在训练代码中插入（第一步时执行一次）:
    from loss_module_map_builder import analyze_loss_dict
    analyze_loss_dict(loss_dict, model, rank=0)

    # 或通过 grep 辅助定位:
    # python loss_module_map_builder.py --code-path /path/to/project
"""

import argparse
import os
import re
import sys


def analyze_loss_dict(loss_dict, model=None, rank=0):
    """
    分析 loss dict 结构，打印每个 loss_key 的 grad_fn / requires_grad / value 信息。

    参数:
        loss_dict (dict): {loss_key: loss_value}
        model (nn.Module, optional): 模型实例，用于推断归属模块
        rank (int): 当前 rank，仅在 rank 0 打印

    使用方式:
        # 在训练循环第一步插入（仅执行一次）
        if iter_count == 0 and rank == 0:
            analyze_loss_dict(loss_dict, model, rank)
    """
    if rank != 0:
        return

    import torch

    print(f"\n{'='*70}")
    print("LOSS DICT ANALYSIS")
    print(f"{'='*70}")

    loss_module_map = {}

    for key, val in loss_dict.items():
        if isinstance(val, torch.Tensor):
            rg = val.requires_grad
            gf = str(val.grad_fn) if val.grad_fn else "NONE"
            val_str = f"{val.item():.6f}" if val.numel() == 1 else f"shape={tuple(val.shape)}"
            risk = "⚠️ BROKEN RISK" if gf == "NONE" else "✅"
        else:
            rg = False
            gf = "NONE"
            val_str = str(type(val).__name__)
            risk = "⚠️ NOT TENSOR"

        mod = _infer_module(key, model)
        loss_module_map[key] = mod

        print(f"  [{key}]")
        print(f"    module:    {mod}")
        print(f"    grad_fn:   {gf}")
        print(f"    req_grad:  {rg}")
        print(f"    value:     {val_str}")
        print(f"    status:    {risk}")
        print()

    print(f"{'='*70}")
    print("GENERATED loss_module_map:")
    print(f"{'='*70}")
    print("loss_module_map = {")
    for key, mod in loss_module_map.items():
        print(f'    "{key}": "{mod}",')
    print("}")
    print(f"\n复制上方 loss_module_map 到 check_loss_graph_consistency 调用处。")
    print(f"{'='*70}\n")


def _infer_module(loss_key, model=None):
    """
    根据 loss_key 名称推断归属模块。

    参数:
        loss_key (str): loss 字典的键名，如 "loss_cls"
        model (nn.Module, optional): 模型实例

    返回:
        str: 推断的模块名
    """
    key_lower = loss_key.lower().replace("loss_", "").replace("_loss", "")

    module_hints = {
        "cls":      "det_head",
        "reg":      "det_head",
        "bbox":     "det_head",
        "loc":      "det_head",
        "map":      "map_head",
        "lane":     "lane_head",
        "traj":     "plan_model",
        "plan":     "plan_model",
        "depth":    "depth_head",
        "seg":      "seg_head",
        "segm":     "seg_head",
        "heatmap":  "heatmap_head",
        "center":   "center_head",
        "corner":   "corner_head",
        "motion":   "motion_head",
        "occ":      "occ_head",
        "occupancy": "occ_head",
        "edge":     "edge_head",
        "boundary": "boundary_head",
        "bev":      "bev_encoder",
        "aux":      "aux_head",
    }

    for hint, module in module_hints.items():
        if hint in key_lower:
            return module

    if model is not None:
        for name, module in model.named_modules():
            if key_lower in name.lower():
                return name.split(".")[-1]

    return "unknown"


def grep_loss_sources(code_path):
    """
    通过 grep 搜索代码中 loss_key 的赋值位置，辅助定位归属模块。

    参数:
        code_path (str): 代码根目录
    """
    print(f"\n{'='*70}")
    print(f"LOSS KEY SOURCE ANALYSIS: {code_path}")
    print(f"{'='*70}\n")

    import subprocess

    try:
        result = subprocess.run(
            ["grep", "-rn", "--include=*.py", "-E",
             r"loss_\w+\s*=", code_path],
            capture_output=True, text=True, timeout=30
        )
        lines = result.stdout.strip().split("\n") if result.stdout else []

        loss_locations = {}
        for line in lines:
            if not line.strip():
                continue
            parts = line.split(":")
            if len(parts) >= 3:
                filepath = parts[0]
                lineno = parts[1]
                content = ":".join(parts[2:]).strip()

                match = re.search(r'(loss_\w+)\s*=', content)
                if match:
                    key = match.group(1)
                    if key not in loss_locations:
                        loss_locations[key] = []
                    loss_locations[key].append(f"{filepath}:{lineno}")

        if not loss_locations:
            print("未找到 loss_* 赋值语句。")
            return

        for key in sorted(loss_locations.keys()):
            locations = loss_locations[key]
            print(f"  [{key}]")
            for loc in locations[:5]:
                print(f"    {loc}")
            if len(locations) > 5:
                print(f"    ... 共 {len(locations)} 处")
            print()

        print(f"\n建议 loss_module_map:")
        print("loss_module_map = {")
        for key in sorted(loss_locations.keys()):
            mod = _infer_module(key)
            print(f'    "{key}": "{mod}",')
        print("}")

    except FileNotFoundError:
        print("错误: 需要 grep 命令")
    except Exception as e:
        print(f"错误: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="loss_module_map 辅助构建工具")
    parser.add_argument("--code-path", type=str, help="代码根目录，用于 grep 搜索 loss 赋值位置")
    args = parser.parse_args()

    if args.code_path:
        grep_loss_sources(args.code_path)
    else:
        parser.print_help()
        print("\n使用示例:")
        print("  # 搜索代码中的 loss 赋值位置")
        print("  python loss_module_map_builder.py --code-path /path/to/project")
        print()
        print("  # 在训练代码中分析 loss dict 结构")
        print("  from loss_module_map_builder import analyze_loss_dict")
        print("  analyze_loss_dict(loss_dict, model, rank=0)")
