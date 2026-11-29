#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
stateful_dataloader_integration.py - StatefulDataLoader 断点续训集成模板

覆盖断点续训增强的四个修改点:
  修改点一: DataLoader → StatefulDataLoader 升级
  修改点二: Checkpoint 保存时集成 dataloader 状态
  修改点三: 断点恢复时 load_state_dict + resume(start_iter) 重构完整训练上下文
  修改点四: 训练入口异常捕获, 支撑平台自动拉起

使用方式:
    将下方各段代码复制到实际训练工程中对应位置,
    并按注释调整 sampler / checkpoint 结构 / 入口函数名。
"""

import os
import pickle
import traceback


# ============================================================
# 修改点一: StatefulDataLoader 升级
# ============================================================

def build_stateful_dataloader(dataset, batch_size=1, num_workers=0, **kwargs):
    """
    构造 StatefulDataLoader (替代标准 DataLoader)。

    修改前:
        from torch.utils.data import DataLoader
        data_loader = DataLoader(dataset, batch_size=..., num_workers=...)

    修改后:
        from torchdata.stateful_dataloader import StatefulDataLoader
        data_loader = StatefulDataLoader(dataset, batch_size=..., num_workers=...)

    StatefulDataLoader 额外暴露:
        - state_dict(): 序列化采样器/批采样器/迭代器状态
        - load_state_dict(sd): 精确恢复内部状态
    """
    from torchdata.stateful_dataloader import StatefulDataLoader
    return StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        **kwargs,
    )


class MultiTaskBatchSampler:
    """
    自定义多任务混合 batch_sampler 的状态化改造示例。

    要求实现三个方法:
        state_dict()      -> 返回全部内部状态 (各任务进度/混合权重/轮次等)
        load_state_dict() -> 回填全部内部状态
        resume(start_iter) -> 接收迭代索引, 重算并同步所有内部子状态

    说明: resume() 是"业务层显式对齐"的关键——load_state_dict 恢复的是
    可序列化的框架状态, 而 batch_sampler 维护着 N 个子任务各自的采样
    进度/权重等复杂状态, 必须通过 resume(start_iter) 据此重新计算
    全部子状态, 确保恢复后第一个 batch 正是混合策略下应产生的下一个 batch。
    """

    def __init__(self, task_sizes, mix_weights, batch_size=1):
        self.task_sizes = list(task_sizes)
        self.mix_weights = list(mix_weights)
        self.batch_size = batch_size
        self.iter_yielded = 0            # 已产出批次数 (resume 锚点)
        self.task_counters = {i: 0 for i in range(len(task_sizes))}  # 各任务采样计数

    def __iter__(self):
        # ... 原有采样逻辑 (按 mix_weights 动态比例混合各任务 batch) ...
        raise NotImplementedError("按实际项目实现采样逻辑")

    def state_dict(self):
        """返回全部内部状态。"""
        return {
            "sampler_iter_yielded": self.iter_yielded,
            "task_counters": dict(self.task_counters),
            "mix_weights": list(self.mix_weights),
        }

    def load_state_dict(self, state):
        """回填全部内部状态。"""
        self.iter_yielded = state["sampler_iter_yielded"]
        self.task_counters = dict(state["task_counters"])
        self.mix_weights = list(state["mix_weights"])

    def resume(self, start_iter):
        """
        显式迭代对齐: 接收已产出迭代索引, 重新计算并同步所有内部子状态。

        start_iter 来自:
            checkpoint['train_dataloader']['snapshot']
                        ['main_snapshot']['sampler_iter_yielded']
        """
        self.iter_yielded = start_iter
        # 根据 start_iter 重算各任务进度 / 混合权重,
        # 确保下一个 batch 是既定混合策略下应产生的 batch。
        # (按实际采样器的权重衰减/轮次逻辑实现)
        for i in range(len(self.task_counters)):
            self.task_counters[i] = self._recompute_task_progress(i, start_iter)

    def _recompute_task_progress(self, task_idx, start_iter):
        """按 start_iter 重算单个任务的采样进度 (占位, 按实际逻辑实现)。"""
        return start_iter  # 占位


# ============================================================
# 修改点二: Checkpoint 保存时集成 dataloader 状态
# ============================================================

def save_checkpoint(checkpoint_dir, step, model, message_hub,
                    optimizer_wrapper, train_dataloader, dataset_meta):
    """
    保存完整训练上下文 checkpoint。

    修改前: checkpoint 仅含 state_dict / message_hub / optimizer
    修改后: 新增 'train_dataloader' 与 'dataset_meta'
    """
    import torch

    ckpt_path = os.path.join(checkpoint_dir, f"iter_{step:08d}.ckpt")
    checkpoint = {
        "state_dict": model.state_dict(),
        "message_hub": message_hub.state_dict(),
        "optimizer": optimizer_wrapper.state_dict(),
        # ★ 新增: dataloader 状态 (完整训练上下文) ★
        "train_dataloader": train_dataloader.state_dict(),
        # ★ 新增: 数据集元信息 (恢复时校验一致性) ★
        "dataset_meta": dataset_meta,
    }
    torch.save(checkpoint, ckpt_path)
    print(f"[checkpoint] saved to {ckpt_path}")
    return ckpt_path


# ============================================================
# 修改点三: 断点恢复时重构完整训练上下文
# ============================================================

def resume_from_checkpoint(ckpt_path, model, message_hub,
                           optimizer_wrapper, train_dataloader,
                           dataset_meta, resume_optimizer=True,
                           drop_batches=0, logger=None):
    """
    从 checkpoint 恢复完整训练上下文。

    双重恢复保证:
        (1) load_state_dict  — 框架行为: 恢复采样器随机状态/迭代索引
        (2) resume(start_iter) — 业务层显式对齐: 重算 batch_sampler 全部子状态

    Worker 状态实用策略 (num_workers>0):
        逻辑迭代点对齐到中断位置后, 丢弃 worker 重新初始化时预取的
        前 drop_batches 个批次, 保证数据序列绝对正确。
    """
    import torch

    checkpoint = torch.load(ckpt_path, map_location="cpu")

    # 数据集元信息一致性校验 (数据集变更时告警)
    resumed_meta = checkpoint.get("dataset_meta")
    if resumed_meta is not None and \
            pickle.dumps(resumed_meta) != pickle.dumps(dataset_meta):
        (logger or print)(
            "WARNING: The dataset metainfo from the resumed checkpoint is "
            "different from the current training dataset, please check the "
            "correctness of the checkpoint or the training dataset."
        )

    # 恢复模型
    model.load_state_dict(checkpoint["state_dict"])

    # 恢复元信息
    message_hub.load_state_dict(checkpoint["message_hub"])

    # ★ 恢复 dataloader (完整训练上下文重构) ★
    if "train_dataloader" in checkpoint:
        # (1) 框架行为
        train_dataloader.load_state_dict(checkpoint["train_dataloader"])
        # (2) 业务层显式对齐 (关键锚点)
        start_iter = checkpoint["train_dataloader"]["snapshot"] \
                               ["main_snapshot"]["sampler_iter_yielded"]
        train_dataloader.batch_sampler.resume(start_iter)
        (logger or print)(f"[resume] dataloader resumed at start_iter={start_iter}")

        # (3) num_workers>0 时丢弃 worker 预取批次 (按 worker 预取深度设定)
        if drop_batches > 0:
            _drop_prefetched_batches(train_dataloader, drop_batches, logger)
    else:
        (logger or print)(
            "WARNING: checkpoint has no 'train_dataloader' state; "
            "falling back to legacy 3-state resume. The resumed data "
            "sequence MAY diverge from the original plan."
        )

    # 恢复优化器 (保持原有逻辑)
    if "optimizer" in checkpoint and resume_optimizer:
        optimizer_wrapper.load_state_dict(checkpoint["optimizer"])

    return checkpoint


def _drop_prefetched_batches(train_dataloader, drop_batches, logger=None):
    """丢弃重新初始化 workers 时预取的前 drop_batches 个批次。"""
    dropped = 0
    for _batch in train_dataloader:
        if dropped < drop_batches:
            dropped += 1
            continue
        # 注意: 实际集成时, 第一个有效 batch 应交给训练循环消费,
        # 此处仅为示意丢弃逻辑; 按框架迭代器语义调整。
        break
    (logger or print)(f"[resume] dropped {dropped} prefetched batch(es)")


# ============================================================
# 修改点四: 训练入口异常捕获
# ============================================================

def entry_wrapper(parse_args, main):
    """
    训练入口异常捕获: 异常场景向平台抛出异常, 使平台能及时发现并重新拉起。

    修改前:
        args = parse_args(sys.argv)
        main(args)

    修改后:
        try:
            args = parse_args(sys.argv)
            main(args)
        except OSError as e:
            print(f">>>OSError Occur:{e}")
            traceback.print_exc()
            os.exit(1)
        except Exception as e:
            print(f">>>Exception Occur:{e}")
            traceback.print_exc()
            os.exit(2)

    要点:
        - 必须打印异常对象 + 完整 traceback (便于定位)
        - 必须非零退出码 (平台依赖退出码判定失败并触发拉起)
    """
    import sys

    try:
        args = parse_args(sys.argv)
        main(args)
    except OSError as e:
        print(f">>>OSError Occur:{e}")
        traceback.print_exc()
        os.exit(1)
    except Exception as e:
        print(f">>>Exception Occur:{e}")
        traceback.print_exc()
        os.exit(2)


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    print("stateful_dataloader_integration.py - 断点续训集成模板")
    print()
    print("四个修改点:")
    print("  修改点一: build_stateful_dataloader / MultiTaskBatchSampler")
    print("  修改点二: save_checkpoint (新增 train_dataloader 键)")
    print("  修改点三: resume_from_checkpoint (load_state_dict + resume)")
    print("  修改点四: entry_wrapper (try/except + 非零退出码)")
