"""
模板：TrainStep DEBUG 日志注入（monkey-patch 方式）
===================================================
注入目标: MMDistributedDataParallel.train_step（mmengine 模型包装器）
注入方式: monkey-patch train_step 方法（零侵入）
日志标签:
  基础: [TRAIN_STEP_PROFILE] [MOD_DIAG]
  增强: [FORWARD_HOOK] [BACKWARD_SPLIT] [GRAD_NORM] [BACKWARD_BARRIER]

使用方式:
  1. 通过 inject_debug_hooks.py 统一注入（推荐）:
     import inject_debug_hooks
     inject_debug_hooks.inject_all()

  2. 单独使用:
     from train_step_debug import patch_train_step
     patch_train_step()  # import 时自动 patch，也可显式调用

  3. 自动注入:
     import train_step_debug  # import 时自动执行 monkey-patch

适配要点:
  - _sync() 自动适配 NPU/CUDA/CPU
  - 采样步控制: step_cnt % 10 == 0 或 total > 阈值
  - 只在 rank 0 打印
  - backward/opt_step/zero_grad 拆分需要修改 update_params 调用方式
  - FORWARD_HOOK: 对模型子模块注册 forward_hook，采样步启用
  - BACKWARD_SPLIT: 利用 register_post_accumulate_grad_hook 拆分
  - GRAD_NORM: backward 后计算全参数梯度 L2 norm
  - BACKWARD_BARRIER: all_gather 各 rank backward 耗时
"""

import os
import time as _tmod
import torch
import torch.distributed as dst


# ============================================================================
# monkey-patch 控制
# ============================================================================

_train_step_patched = False
_orig_train_step = None


def patch_train_step():
    """Monkey-patch MMDistributedDataParallel.train_step 方法。

    注入方式: monkey-patch（保存原始 train_step 引用并替换）
    日志标签:
      [TRAIN_STEP_PROFILE] — preproc/forward/parse_loss/backward/opt_step/zero_grad
      [MOD_DIAG]           — 首次调用，打印模型结构信息

    幂等: 只 patch 一次。
    """
    global _train_step_patched, _orig_train_step

    if _train_step_patched:
        return

    try:
        from mmengine.model.wrappers import MMDistributedDataParallel
    except ImportError:
        print("[TRAIN_STEP] WARNING: mmengine not found. Skipping patch.",
              flush=True)
        return

    _orig_train_step = MMDistributedDataParallel.train_step

    MMDistributedDataParallel.train_step = _profiled_mm_ddp_train_step
    _train_step_patched = True
    print("[TRAIN_STEP] Patched MMDistributedDataParallel.train_step",
          flush=True)


# ============================================================================
# 辅助函数：提取样本 ID（用于日志溯源）
# ============================================================================

def _extract_sample_ids(data):
    """Defensively extract sample identifiers from a data batch dict."""
    _ids = []
    for _key in ("data_samples", "data_metas", "img_metas"):
        _metas = data.get(_key) if isinstance(data, dict) else None
        if _metas is None:
            continue
        if isinstance(_metas, list):
            for _m in _metas:
                _id = None
                if isinstance(_m, dict):
                    for _ik in ("sample_idx", "sample_id", "sample_info",
                                "sample_name", "file_name"):
                        _id = _m.get(_ik)
                        if _id is not None:
                            break
                elif hasattr(_m, "metainfo"):
                    _info = _m.metainfo
                    if isinstance(_info, dict):
                        for _ik in ("sample_idx", "sample_id", "sample_info",
                                    "sample_name", "file_name"):
                            _id = _info.get(_ik)
                            if _id is not None:
                                break
                _ids.append(str(_id) if _id is not None else "?")
        elif isinstance(_metas, dict):
            for _ik in ("sample_idx", "sample_id", "sample_info",
                        "sample_name", "file_name"):
                if _ik in _metas:
                    _ids.append(str(_metas[_ik]))
                    break
    return _ids if _ids else ["unknown"]


# ============================================================================
# 核心: monkey-patched train_step
# ============================================================================

def _profiled_mm_ddp_train_step(self, data, optim_wrapper):
    """
    替换 MMDistributedDataParallel.train_step，添加细粒度计时。

    计时分解:
      preproc    = data_preprocessor + sync
      forward    = _run_forward(loss mode) + sync
      parse_loss = parse_losses + sync
      backward   = optim_wrapper.backward + sync
      opt_step   = optim_wrapper.step + sync (含 DDP allreduce)
      zero_grad  = optim_wrapper.zero_grad + sync
      total      = 全部之和

    日志标签:
      [MOD_DIAG]           — 首次调用，打印模型结构信息
      [TRAIN_STEP_PROFILE] — 每 10 步 / 慢步
    """
    # --- 自适应 sync 函数 ---
    _sync = (torch.npu.synchronize
             if hasattr(torch, 'npu') and torch.npu.is_available()
             else (torch.cuda.synchronize
                   if torch.cuda.is_available()
                   else (lambda: None)))

    # --- 计数器 ---
    if not hasattr(self, '_train_step_profile_cnt'):
        self._train_step_profile_cnt = 0
    self._train_step_profile_cnt += 1
    _rank = dst.get_rank() if dst.is_available() and dst.is_initialized() else 0

    # --- [MOD_DIAG] 首次调用打印模型结构 ---
    if _rank == 0 and not getattr(self, '_mod_diag_printed', False):
        self._mod_diag_printed = True
        _mt = type(self.module).__name__
        _has_sn = hasattr(self.module, 'shared_net')
        _has_tn = hasattr(self.module, 'task_net')
        _has_heads = hasattr(self.module, 'heads')
        _sn_keys = (list(self.module.shared_net.keys()) if _has_sn and
                    isinstance(self.module.shared_net, torch.nn.ModuleDict) else [])
        _tn_keys = (list(self.module.task_net.keys()) if _has_tn and
                    isinstance(self.module.task_net, torch.nn.ModuleDict) else [])
        _heads_list = list(self.module.heads) if _has_heads else []
        print(f"[MOD_DIAG] module_type={_mt} "
              f"has_shared_net={_has_sn} shared_keys={_sn_keys} "
              f"has_task_net={_has_tn} task_keys={_tn_keys} "
              f"has_heads={_has_heads} heads={_heads_list}")

    # ======================== 计时开始 ========================
    _sync()
    _tf0 = _tmod.time()

    with optim_wrapper.optim_context(self):
        # --- preproc: data_preprocessor ---
        data = self.module.data_preprocessor(data, training=True)
        _sync()
        _tf1 = _tmod.time()

        # --- forward: _run_forward ---
        losses = self._run_forward(data, mode='loss')
        _sync()
        _tf2 = _tmod.time()

    # --- parse_loss ---
    parsed_losses, log_vars = self.module.parse_losses(losses)
    _sync()
    _tf3 = _tmod.time()

    # --- backward / opt_step / zero_grad 拆分 ---
    _scaled_loss = optim_wrapper.scale_loss(parsed_losses)
    optim_wrapper.backward(_scaled_loss)
    _sync()
    _tf3b = _tmod.time()
    optim_wrapper.step()
    _sync()
    _tf3c = _tmod.time()
    optim_wrapper.zero_grad()
    _sync()
    _tf4 = _tmod.time()

    # ======================== 计时计算 ========================
    _preproc_t = _tf1 - _tf0
    _fwd_t = _tf2 - _tf1
    _parse_t = _tf3 - _tf2
    _bkwd_t = _tf3b - _tf3
    _opt_step_t = _tf3c - _tf3b
    _zero_grad_t = _tf4 - _tf3c
    _total_t = _tf4 - _tf0
    _step_cnt = self._train_step_profile_cnt

    # ======================== 采样控制 ========================
    if (_step_cnt % 10 == 0 or _total_t > 6.0
            or _opt_step_t > 3.0 or _bkwd_t > 4.0):
        _sample_ids = _extract_sample_ids(data)
        _img_shape = ""
        try:
            if isinstance(data, dict) and 'inputs' in data:
                _img_shape = str(list(data['inputs'].shape))
        except Exception:
            pass
        print(f"[TRAIN_STEP_PROFILE] rank={_rank:2d} step={_step_cnt:5d} "
              f"preproc={_preproc_t:.3f}s forward={_fwd_t:.3f}s "
              f"parse_loss={_parse_t:.3f}s "
              f"backward={_bkwd_t:.3f}s opt_step={_opt_step_t:.3f}s "
              f"zero_grad={_zero_grad_t:.3f}s total={_total_t:.3f}s"
              f"{' img_shape=' + _img_shape if _img_shape else ''}")


# ============================================================================
# 增强 L1 标签: [FORWARD_HOOK] [BACKWARD_SPLIT] [GRAD_NORM] [BACKWARD_BARRIER]
#
# 以上标签为按需启用的扩展诊断，注入思路（详见 SKILL.md §1.3 注入点总览）:
#   [FORWARD_HOOK]   — 采样步为模型子模块临时注册 forward/pre hook，
#                      forward 结束后移除并打印 top-N 耗时
#   [BACKWARD_SPLIT] — backward 前对首个参数 register_post_accumulate_grad_hook，
#                      以最后一次 hook 时间拆分 autograd 与 allreduce_tail
#   [GRAD_NORM]      — backward 后、step 前计算全参数梯度 L2 norm，
#                      与 clip_grad 阈值比较输出 clipped 状态
#   [BACKWARD_BARRIER] — backward 后 all_gather 各 rank backward 耗时，
#                        输出 max/min/gap/straggler_rank
#
# 日志格式示例:
#   [FORWARD_HOOK] rank= 0 step=   50 backbone=0.823s neck=0.234s <head_a>=0.456s ...
#   [BACKWARD_SPLIT] rank= 0 step=   50 autograd=3.210s allreduce_tail=0.010s hook_fired=YES
#   [GRAD_NORM] rank= 0 step=   50 grad_norm=12.34 threshold=10.0 clipped=YES
#   [BACKWARD_BARRIER] rank= 0 step=   50 max=4.300s min=3.100s gap=1.200s straggler_rank=3
# ============================================================================


# ============================================================================
# 自动执行 monkey-patch（import 时）
# ============================================================================

# 默认在 import 时自动 patch
patch_train_step()


# ============================================================================
# 回滚函数
# ============================================================================

def rollback_train_step():
    """回滚 train_step 的 monkey-patch"""
    global _train_step_patched, _orig_train_step

    if not _train_step_patched or _orig_train_step is None:
        return

    try:
        from mmengine.model.wrappers import MMDistributedDataParallel
        MMDistributedDataParallel.train_step = _orig_train_step
    except ImportError:
        pass

    _train_step_patched = False
    _orig_train_step = None
    print("[TRAIN_STEP] Rolled back", flush=True)
