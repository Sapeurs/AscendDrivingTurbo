#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
train_loop_integration.py - loss_graph_check 训练循环集成模板

将 loss_graph_check 集成到训练循环中，在 loss 计算后、反向传播前检测各 rank 一致性。

使用方式:
    1. 修改 LOSS_MODULE_MAP 为实际项目的 loss 归属映射
    2. 修改插入位置为实际训练循环的 loss → backward 之间
    3. 通过环境变量 NPU_CHECK_GRAPH_CONSISTENCY_STEP 控制检测 step

环境变量:
    NPU_CHECK_GRAPH_CONSISTENCY_STEP: 逗号分隔的 step 列表
        未设置时每个 step 都检测（开销大，建议设置）
"""

import os

# ============================================================
# 配置区（按实际项目修改）
# ============================================================

LOSS_MODULE_MAP = {
    "loss_cls":  "det_head",
    "loss_reg":  "det_head",
    "loss_bbox": "det_head",
    "loss_map":  "map_head",
    "loss_lane": "lane_head",
    "loss_traj": "plan_model",
    # 按实际 loss dict 补充...
}


# ============================================================
# 集成代码
# ============================================================

def integrate_loss_graph_check(train_loop_func):
    """
    装饰器：在训练循环的 loss 计算后、反向传播前插入断图检测。

    使用方式:
        @integrate_loss_graph_check
        def train_one_epoch(model, dataloader, optimizer, ...):
            for iter_count, batch in enumerate(dataloader):
                loss_dict = forward_and_compute_loss(model, batch)
                # check_loss_graph_consistency 在此处自动插入
                backward_and_update(loss_dict)
            ...

    或直接在训练循环中手动调用（见下方 train_loop_with_check 函数）。
    """
    import torch.distributed as dist
    from loss_graph_check import check_loss_graph_consistency

    def wrapper(*args, **kwargs):
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

        iter_count = [0]

        original_train = train_loop_func

        def patched_train(model, dataloader, *a, **kw):
            for batch in dataloader:
                loss_dict = original_train.__wrapped_step__(model, batch, *a, **kw) \
                    if hasattr(original_train, '__wrapped_step__') else None
                if loss_dict is None:
                    break
                check_loss_graph_consistency(
                    loss=loss_dict,
                    loss_module_map=LOSS_MODULE_MAP,
                    rank=rank,
                    world_size=world_size,
                    iter_count=iter_count[0],
                )
                iter_count[0] += 1

        return patched_train(*args, **kwargs)

    return wrapper


def train_loop_with_check(model, dataloader, optimizer, rank=0, world_size=1):
    """
    带断图检测的训练循环模板（直接嵌入方式）。

    将此函数的逻辑复制到实际训练循环中，修改 forward_and_compute_loss
    和 backward_and_update 为实际调用。
    """
    from loss_graph_check import check_loss_graph_consistency

    for iter_count, batch in enumerate(dataloader):
        # ---- 前向 + loss 计算 ----
        loss_dict = forward_and_compute_loss(model, batch)

        # ---- Loss 一致性检测（loss 计算后、反向传播前）----
        check_loss_graph_consistency(
            loss=loss_dict,
            loss_module_map=LOSS_MODULE_MAP,
            rank=rank,
            world_size=world_size,
            iter_count=iter_count,
        )

        # ---- 反向传播 + 参数更新 ----
        backward_and_update(loss_dict, optimizer)


def forward_and_compute_loss(model, batch):
    """
    前向计算 + loss 计算（占位，按实际项目实现）。

    返回: dict[str, torch.Tensor] — {loss_key: loss_value}
    """
    # model 前向
    outputs = model(batch)

    # loss 计算（按实际项目实现）
    loss_dict = {}
    # loss_dict["loss_cls"] = ...
    # loss_dict["loss_reg"] = ...
    return loss_dict


def backward_and_update(loss_dict, optimizer):
    """
    反向传播 + 参数更新（占位，按实际项目实现）。
    """
    import torch

    # 加权求和
    total_loss = sum(loss_dict.values())

    # 反向传播
    total_loss.backward()

    # 参数更新
    optimizer.step()
    optimizer.zero_grad()


# ============================================================
# mmengine 集成模板（monkey-patch 方式，零业务代码修改）
# ============================================================

def integrate_with_mmengine(loss_module_map=None):
    """
    mmengine 框架集成：monkey-patch parse_losses，在反向前插入检测。

    使用方式:
        # 在训练启动脚本入口（tools/train.py 或 config 文件开头）添加:
        from train_loop_integration import integrate_with_mmengine
        integrate_with_mmengine({
            "loss_cls": "det_head",
            "loss_map": "map_head",
            # ...
        })
    """
    import torch.distributed as dist

    if loss_module_map is None:
        loss_module_map = LOSS_MODULE_MAP

    _iter_count = [0]
    _original_parse_losses = None

    def _patched_parse_losses(self, losses):
        global _original_parse_losses

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

        from loss_graph_check import check_loss_graph_consistency
        check_loss_graph_consistency(
            loss=losses,
            loss_module_map=loss_module_map,
            rank=rank,
            world_size=world_size,
            iter_count=_iter_count[0],
        )

        _iter_count[0] += 1
        return _original_parse_losses(self, losses)

    try:
        from mmengine.model import BaseDDP
        _original_parse_losses = BaseDDP.parse_losses
        BaseDDP.parse_losses = _patched_parse_losses
        print("[loss_graph_check] mmengine parse_losses patched successfully")
    except ImportError:
        print("[loss_graph_check] mmengine not available, skip patch")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    print("train_loop_integration.py - loss_graph_check 训练循环集成模板")
    print()
    print("集成方式:")
    print("  A. 直接嵌入: 将 train_loop_with_check 的逻辑复制到训练循环")
    print("  B. 装饰器:   使用 @integrate_loss_graph_check 装饰训练函数")
    print("  C. mmengine: 调用 integrate_with_mmengine(loss_module_map)")
    print()
    print("环境变量:")
    print("  NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100  指定检测 step")
    print()
    print("当前 LOSS_MODULE_MAP:")
    for k, v in LOSS_MODULE_MAP.items():
        print(f"  {k}: {v}")
