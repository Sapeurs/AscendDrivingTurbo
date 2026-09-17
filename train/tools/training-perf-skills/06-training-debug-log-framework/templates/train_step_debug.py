"""
模板：TrainStep DEBUG 日志注入
==============================
注入目标: MMDistributedDataParallel.train_step（mmengine 模型包装器）
注入方式: monkey-patch train_step 方法
日志标签:
  基础: [TRAIN_STEP_PROFILE] [MOD_DIAG]
  增强: [FORWARD_HOOK] [BACKWARD_SPLIT] [GRAD_NORM] [BACKWARD_BARRIER]

使用方法:
  在 model wrapper 文件中（如 distributed.py），添加以下 monkey-patch 代码。
  在模块加载时自动替换 MMDistributedDataParallel.train_step。

适配要点:
  - _sync() 自动适配 NPU/CUDA/CPU
  - 采样步控制: step_cnt % 10 == 0 或 total > 阈值
  - 只在 rank 0 打印
  - backward/opt_step/zero_grad 拆分需要修改 update_params 调用方式
  - FORWARD_HOOK: 对模型子模块注册 forward_hook，采样步启用
  - BACKWARD_SPLIT: 利用 register_post_accumulate_grad_hook 拆分 autograd vs allreduce_tail
  - GRAD_NORM: backward 后计算全参数梯度 L2 norm，检测 clip_grad 触发
  - BACKWARD_BARRIER: all_gather 各 rank backward 耗时，检测 straggler
"""

import os
import time as _tmod
import torch
import torch.distributed as dst
from mmengine.model.wrappers import MMDistributedDataParallel


# ============================================================================
# 保存原始 train_step
# ============================================================================
_orig_mm_ddp_train_step = MMDistributedDataParallel.train_step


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
        _sn_keys = list(self.module.shared_net.keys()) if _has_sn and \\
            isinstance(self.module.shared_net, torch.nn.ModuleDict) else []
        _tn_keys = list(self.module.task_net.keys()) if _has_tn and \\
            isinstance(self.module.task_net, torch.nn.ModuleDict) else []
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
    if _step_cnt % 10 == 0 or _total_t > 6.0 or _opt_step_t > 3.0 or _bkwd_t > 4.0:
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
# 应用 monkey-patch
# ============================================================================
MMDistributedDataParallel.train_step = _profiled_mm_ddp_train_step


# ============================================================================
# 增强 L1 标签: [FORWARD_HOOK] [BACKWARD_SPLIT] [GRAD_NORM] [BACKWARD_BARRIER]
# 以下代码需要在 _profiled_mm_ddp_train_step 内按需调用
# ============================================================================

# ────────────────────────────────────────────────────────────────────────────
# [FORWARD_HOOK] 模型子模块 forward 耗时
# ────────────────────────────────────────────────────────────────────────────
# 使用方式: 在 forward 前注册 hook，forward 后移除
# 注入位置: _profiled_mm_ddp_train_step 中 forward 前后
#
# _fwd_hook_timings = {}
# _fwd_hook_handles = []
#
# def _make_fwd_hook(name):
#     def _hook_fn(module, input, output):
#         _t = _tmod.time()
#         _dt = _t - getattr(module, '_fwd_hook_start', _t)
#         _fwd_hook_timings[name] = _dt
#     return _hook_fn
#
# def _register_fwd_hooks(model):
#     for name, mod in model.named_modules():
#         if name and isinstance(mod, torch.nn.Module):
#             def _pre_hook(module, inputs, _name=name):
#                 module._fwd_hook_start = _tmod.time()
#             h = mod.register_forward_hook(_make_fwd_hook(name))
#             _fwd_hook_handles.append(h)
#             # 同时注册 pre-hook 记录开始时间
#             mod.register_forward_pre_hook(
#                 lambda m, i, _n=name: setattr(m, '_fwd_hook_start', _tmod.time())
#             )
#     return _fwd_hook_handles
#
# # 在 forward 前:
# if _do_log:
#     _handles = _register_fwd_hooks(self.module)
# losses = self._run_forward(data, mode='loss')
# if _do_log:
#     for h in _handles:
#         h.remove()
#     # 打印 top-5 最慢子模块
#     _top5 = sorted(_fwd_hook_timings.items(), key=lambda x: -x[1])[:5]
#     _timing_str = " ".join(f"{n}={t:.3f}s" for n, t in _top5)
#     print(f"[FORWARD_HOOK] rank={_rank:2d} step={_step_cnt:5d} {_timing_str}")
#
# 日志格式:
# [FORWARD_HOOK] rank= 0 step=   50 backbone=0.823s neck=0.234s det_head=0.456s ...

# ────────────────────────────────────────────────────────────────────────────
# [BACKWARD_SPLIT] autograd vs allreduce_tail 拆分
# ────────────────────────────────────────────────────────────────────────────
# 使用方式: backward 前注册 post_accumulate_grad_hook，backward 后读取时间
# 注入位置: optim_wrapper.backward() 前后
#
# _bkwd_start = _tmod.time()
# _bkwd_last_hook_time = [0.0]
# _bkwd_hook_fired = [False]
# _hook = None
# try:
#     _first_p = next(self.module.parameters())
#     def _bwd_hook_fn(_grad):
#         _bkwd_last_hook_time[0] = _tmod.time()
#         _bkwd_hook_fired[0] = True
#     _hook = _first_p.register_post_accumulate_grad_hook(_bwd_hook_fn)
# except StopIteration:
#     pass
#
# optim_wrapper.backward(_scaled_loss)
#
# if _hook is not None:
#     _hook.remove()
# _sync()
# _bkwd_sync_end = _tmod.time()
#
# _autograd_t = _bkwd_last_hook_time[0] - _bkwd_start if _bkwd_hook_fired[0] else _bkwd_sync_end - _bkwd_start
# _allreduce_tail_t = _bkwd_sync_end - _bkwd_last_hook_time[0] if _bkwd_hook_fired[0] else 0.0
#
# if _do_log:
#     print(f"[BACKWARD_SPLIT] rank={_rank:2d} step={_step_cnt:5d} "
#           f"autograd={_autograd_t:.3f}s allreduce_tail={_allreduce_tail_t:.3f}s "
#           f"hook_fired={'YES' if _bkwd_hook_fired[0] else 'NO'}")
#
# 诊断价值:
#   1 机: allreduce_tail ≈ 0（单 intra-host allreduce 很快）
#   8 机: allreduce_tail > 1.0s → cross-host allreduce 是慢的主因

# ────────────────────────────────────────────────────────────────────────────
# [GRAD_NORM] 梯度范数监控
# ────────────────────────────────────────────────────────────────────────────
# 使用方式: backward() 后、step() 前计算全参数 grad L2 norm
# 注入位置: optim_wrapper.backward() 之后
#
# _grad_norm_val = 0.0
# _clip_threshold = getattr(optim_wrapper, '_clip_grad_norm', 0.0)  # 从配置获取
# try:
#     _all_grads = [p.grad.data.float().norm(2).item()
#                   for p in self.module.parameters()
#                   if p.grad is not None]
#     _grad_norm_val = sum(g * g for g in _all_grads) ** 0.5
# except Exception:
#     _grad_norm_val = -1.0
#
# if _do_log:
#     _clipped = "YES" if (_clip_threshold > 0 and _grad_norm_val > _clip_threshold) else "no"
#     print(f"[GRAD_NORM] rank={_rank:2d} step={_step_cnt:5d} "
#           f"grad_norm={_grad_norm_val:.2f} threshold={_clip_threshold:.1f} clipped={_clipped}")
#
# 诊断价值:
#   clipped=YES → backward 冲高可能因 clip_grad 引入额外计算
#   grad_norm 突增 → 训练不稳定，可能 loss spike

# ────────────────────────────────────────────────────────────────────────────
# [BACKWARD_BARRIER] 跨 rank backward 耗时均衡性检测
# ────────────────────────────────────────────────────────────────────────────
# 使用方式: backward 后 all_gather 各 rank 的 backward 耗时
# 注入位置: backward 完成后，logging block 内
#
# if _do_log and dst.is_available() and dst.is_initialized():
#     try:
#         _bkwd_t_tensor = torch.tensor([_bkwd_t], dtype=torch.float32,
#                                        device='npu' if IS_NPU_AVAILABLE else 'cpu')
#         _all_bkwd = [torch.zeros(1, dtype=torch.float32,
#                                   device='npu' if IS_NPU_AVAILABLE else 'cpu')
#                      for _ in range(dst.get_world_size())]
#         dst.all_gather(_all_bkwd, _bkwd_t_tensor)
#         _all_bkwd_vals = [t.item() for t in _all_bkwd]
#         _max_bkwd = max(_all_bkwd_vals)
#         _min_bkwd = min(_all_bkwd_vals)
#         _straggler_rank = _all_bkwd_vals.index(_max_bkwd)
#         if _max_bkwd - _min_bkwd > 0.5:  # 仅不均衡时打印
#             print(f"[BACKWARD_BARRIER] rank={_rank:2d} step={_step_cnt:5d} "
#                   f"max={_max_bkwd:.3f}s min={_min_bkwd:.3f}s "
#                   f"gap={_max_bkwd - _min_bkwd:.3f}s straggler_rank={_straggler_rank}")
#     except Exception as e:
#         print(f"[BACKWARD_BARRIER ERROR] {e}")
#
# 诊断价值:
#   gap > 0.5s → 存在 straggler rank，可能是数据不均或硬件问题
#   straggler_rank 固定 → 特定 rank 硬件/die 问题
#   straggler_rank 随机 → 数据切片不均
