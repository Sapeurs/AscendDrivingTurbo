"""
训练性能诊断日志 — 统一注入入口（hook / monkey-patch）
=====================================================

核心理念: 通过 register_forward_hook 和 monkey-patch 机制，零侵入地注入
DEBUG 日志到训练流程中，不修改任何用户业务代码或框架源文件。

注入优先级:
  1. register_forward_hook — PyTorch 原生 hook 机制，最安全
  2. monkey-patch 类/方法 — 保存原始引用并替换，可回滚
  3. 侵入式修改 — 仅在上述两种方式均不可用时使用（当前无此场景）

使用方式:
  方式 1: 在训练启动脚本中 import（推荐）
    import inject_debug_hooks
    inject_debug_hooks.inject_all()

  方式 2: 通过环境变量控制日志级别
    DEBUG_LOG_LEVEL=L1 python train.py    # 仅框架层
    DEBUG_LOG_LEVEL=L2 python train.py    # 框架层 + 业务层（默认）
    DEBUG_LOG_LEVEL=L3 python train.py    # 全量（含 Head 计时）

  方式 3: 在 config 文件中 import
    # configs/xxx.py 开头添加
    import inject_debug_hooks; inject_debug_hooks.inject_all()

  方式 4: 命令行注入
    python -c "import inject_debug_hooks; inject_debug_hooks.inject_all()" \\
        tools/train.py configs/xxx.py 8

分级控制:
  L1 = 仅框架层（monkey-patch PyTorch/mmengine 内部代码）
       覆盖: 训练循环 / DataLoader / Worker / Fetcher / train_step / SBN
  L2 = L1 + 业务层（monkey-patch Dataset/Compose）
       覆盖: L1 + Pipeline transform 计时 + Dataset getitem 计时
  L3 = L1+L2 + Head 层（register_forward_hook 模型各 head）
       覆盖: L1+L2 + 各 head forward 耗时分解

零侵入保证:
  - 移除 import 后，原代码完全不受影响
  - 无需修改任何用户文件（Dataset / Loop / Model / Worker）
  - NPU 环境兼容（自动适配 torch.npu.synchronize）
"""

import os
import sys
import time as _tmod

# ============================================================================
# 全局配置
# ============================================================================

# 日志级别: L1 / L2 / L3
DEBUG_LOG_LEVEL = os.environ.get("DEBUG_LOG_LEVEL", "L2").upper()

# 采样控制
SAMPLE_INTERVAL = int(os.environ.get("DEBUG_SAMPLE_INTERVAL", "10"))
SLOW_THRESHOLD = float(os.environ.get("DEBUG_SLOW_THRESHOLD", "6.0"))
WORKER_SLOW_THRESHOLD = float(os.environ.get("DEBUG_WORKER_SLOW_THRESHOLD", "3.0"))

# 注入状态追踪（幂等控制）
_injected = False
_injected_level = None
_patch_registry = {}  # {name: (orig_fn, patched_fn)} 用于回滚
_head_hooks = []      # L3 head forward-hook handles（inject 时登记，rollback 时移除）
_sbn_handles = []     # SyncBatchNorm forward-hook handles


# ============================================================================
# 通用工具函数
# ============================================================================

def _get_sync():
    """获取设备同步函数，自动适配 NPU/CUDA/CPU"""
    import torch
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.npu.synchronize
    elif torch.cuda.is_available():
        return torch.cuda.synchronize
    else:
        return lambda: None


def _get_rank():
    """获取当前 rank，未初始化时返回 0"""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _register_patch(name, orig_fn, patched_fn):
    """注册 patch 记录，用于回滚"""
    _patch_registry[name] = (orig_fn, patched_fn)


def _detect_dataset_classes():
    """自动探测所有 Dataset 子类。

    返回: [(cls, method_name), ...]
    method_name: 'getitem' 或 '__getitem__'
    """
    results = []
    try:
        from mmengine.dataset import BaseDataset
        for cls in BaseDataset.__subclasses__():
            if hasattr(cls, 'getitem'):
                results.append((cls, 'getitem'))
            elif hasattr(cls, '__getitem__'):
                results.append((cls, '__getitem__'))
    except ImportError:
        pass
    return results


# ============================================================================
# L1 框架层 Patch 函数
# ============================================================================

def _patch_train_loop(loop_cls=None):
    """Monkey-patch 训练循环类的 run_epoch 和 run_iter 方法。

    日志标签: [STEP] [CROSS-RANK SPIKE] [PREFETCH HEALTH] [QUEUE_DEPTH]
              [QUEUE STATE] [QUEUE TREND] [EPOCH QUEUE SUMMARY] [SBN SLOW]

    Args:
        loop_cls: 训练循环类。None 时自动探测。
    """
    from train_loop_debug import patch_train_loop as _do_patch
    _do_patch(loop_cls)
    print("[DEBUG HOOKS] L1: train_loop patched", flush=True)


def _patch_train_step():
    """Monkey-patch MMDistributedDataParallel.train_step。

    日志标签: [TRAIN_STEP_PROFILE] [MOD_DIAG] [FORWARD_HOOK]
              [BACKWARD_SPLIT] [GRAD_NORM] [BACKWARD_BARRIER]
    """
    # train_step_debug.py 在 import 时自动执行 monkey-patch
    import train_step_debug  # noqa: F401
    print("[DEBUG HOOKS] L1: train_step patched", flush=True)


def _patch_queue_monitor():
    """Monkey-patch multiprocessing.Queue.put/get。

    日志标签: [QUEUE PUT SLOW] [QUEUE GET SLOW]
    """
    from train_loop_debug import enable_queue_monitoring
    enable_queue_monitoring()
    print("[DEBUG HOOKS] L1: queue monitor patched", flush=True)


def _patch_dataloader_iter():
    """Monkey-patch _MultiProcessingDataLoaderIter 内部方法。

    日志标签: [DL GET_DATA BLOCKED] [DL NEXT_DATA]
    """
    from train_loop_debug import enable_dataloader_iter_monitoring
    enable_dataloader_iter_monitoring()
    print("[DEBUG HOOKS] L1: dataloader iter patched", flush=True)


def _patch_fetcher():
    """Monkey-patch _MapDatasetFetcher.fetch 方法。

    日志标签: [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE SLOW]
    """
    from fetch_worker_debug import patch_fetcher as _do_patch
    _do_patch()
    print("[DEBUG HOOKS] L1: fetcher patched", flush=True)


def _patch_worker_loop():
    """Monkey-patch _worker_loop 函数。

    日志标签: [WORKER DIAG] [WORKER SUMMARY]

    ⚠️ 必须在 DataLoader.__iter__() 创建 worker 进程之前调用。
    """
    from fetch_worker_debug import patch_worker_loop as _do_patch
    _do_patch()
    print("[DEBUG HOOKS] L1: worker_loop patched", flush=True)


def _register_sbn_hooks_entry(model):
    """为 SyncBatchNorm 注册 forward hook。

    日志标签: [SBN SLOW]

    Args:
        model: 训练模型
    """
    from train_loop_debug import register_sbn_hooks
    global _sbn_handles
    _sbn_handles.extend(register_sbn_hooks(model))
    print("[DEBUG HOOKS] L1: SBN hooks registered", flush=True)


# ============================================================================
# L2 业务层 Patch 函数
# ============================================================================

def _patch_compose():
    """Monkey-patch Compose.__call__，添加 transform 级计时。

    日志标签: [IO DETAIL] [TASK_TRANSFORMS]
    """
    from dataset_debug import patch_compose as _do_patch
    _do_patch()
    print("[DEBUG HOOKS] L2: compose patched", flush=True)


def _patch_dataset(dataset_cls=None):
    """Monkey-patch Dataset 子类的 getitem 方法。

    日志标签: [WORKER SLOW] [WORKER TASK DETAIL] [WORKER DATA INFO]

    Args:
        dataset_cls: Dataset 类。None 时自动探测。
    """
    from dataset_debug import patch_dataset as _do_patch
    _do_patch(dataset_cls)
    print("[DEBUG HOOKS] L2: dataset patched", flush=True)


# ============================================================================
# L3 Head 层 Hook 函数
# ============================================================================

def _register_head_hooks_entry(model, head_configs=None):
    """为模型 head 注册 forward timing hooks。

    日志标签: [HEAD HOOK]（数据）、[HEAD_TIMING]（状态）

    Args:
        model: 训练模型
        head_configs: {name: attr_path} 或 None（自动探测）
    """
    from head_timing_debug import patch_head_timing
    timings, hooks = patch_head_timing(model, head_configs)
    global _head_hooks
    _head_hooks.extend(hooks)
    print(f"[DEBUG HOOKS] L3: {len(hooks)//2} head hooks registered", flush=True)
    return timings, hooks


# ============================================================================
# 主入口
# ============================================================================

def inject_all(level=None, model=None, loop_cls=None, dataset_cls=None,
               head_configs=None):
    """统一注入入口。按 level 分级注入 DEBUG 日志。

    Args:
        level: 日志级别 ("L1"/"L2"/"L3")。None 时从环境变量读取。
        model: 训练模型（L3 需要）。L1/L2 可省略。
        loop_cls: 训练循环类。None 时自动探测。
        dataset_cls: Dataset 类。None 时自动探测。
        head_configs: Head 配置。None 时自动探测。

    Returns:
        dict: {"hooks": [...], "timings": {...}} — L3 hook 信息
    """
    global _injected, _injected_level

    if _injected:
        print(f"[DEBUG HOOKS] Already injected at level {_injected_level}, "
              f"skipping.", flush=True)
        return {}

    if level is None:
        level = DEBUG_LOG_LEVEL
    level = level.upper()
    _injected_level = level

    result = {}

    print(f"[DEBUG HOOKS] Injecting at level {level} ...", flush=True)

    # ========== L1: 框架层 ==========
    print("[DEBUG HOOKS] === L1: Framework layer ===", flush=True)

    # L1-1: Queue 监控（最先 patch，确保后续队列操作被监控）
    _patch_queue_monitor()

    # L1-2: DataLoader 迭代器监控
    _patch_dataloader_iter()

    # L1-3: Fetcher 监控
    _patch_fetcher()

    # L1-4: Worker loop 监控
    # ⚠️ 必须在 DataLoader 创建 worker 之前调用
    _patch_worker_loop()

    # L1-5: 训练循环监控
    _patch_train_loop(loop_cls)

    # L1-6: train_step 监控
    _patch_train_step()

    # L1-7: SBN hooks（需要 model，延迟到 model 构建后调用）
    if model is not None:
        _register_sbn_hooks_entry(model)

    # ========== L2: 业务层 ==========
    if level in ("L2", "L3"):
        print("[DEBUG HOOKS] === L2: Business layer ===", flush=True)

        # L2-1: Compose transform 计时
        _patch_compose()

        # L2-2: Dataset getitem 计时
        _patch_dataset(dataset_cls)

    # ========== L3: Head 层 ==========
    if level == "L3":
        print("[DEBUG HOOKS] === L3: Head layer ===", flush=True)

        if model is not None:
            timings, hooks = _register_head_hooks_entry(model, head_configs)
            result["timings"] = timings
            result["hooks"] = hooks
        else:
            print("[DEBUG HOOKS] WARNING: model not provided, "
                  "L3 head hooks skipped. "
                  "Call inject_head_hooks(model) after model is built.",
                  flush=True)

    _injected = True
    print(f"[DEBUG HOOKS] Injection complete at level {level}. "
          f"Patches registered: {len(_patch_registry)}", flush=True)
    return result


def inject_head_hooks(model, head_configs=None):
    """延迟注入 L3 Head hooks（在模型构建后调用）。

    使用场景: 当 inject_all() 时 model 尚未构建，可先注入 L1/L2，
    待模型构建后再调用此函数注入 L3。

    Args:
        model: 训练模型
        head_configs: {name: attr_path} 或 None（自动探测）

    Returns:
        (timings, hooks)
    """
    return _register_head_hooks_entry(model, head_configs)


def rollback():
    """回滚所有 monkey-patch，恢复原始函数。

    通常在测试完成后调用，确保不影响后续运行。
    逐一调用各模块的模块级回滚函数（未注入/未提供的自动跳过），
    移除 forward hook 句柄，最后清理通用注册表。
    """
    global _injected, _injected_level, _head_hooks, _sbn_handles

    def _try(mod_name, fn_name, *args):
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name, None)
            if fn is not None:
                fn(*args)
        except Exception as e:
            print(f"[DEBUG HOOKS] Rollback {mod_name}.{fn_name} skipped: {e}",
                  flush=True)

    _try("train_loop_debug", "rollback_train_loop")
    _try("train_loop_debug", "rollback_queue_monitoring")
    _try("train_loop_debug", "rollback_dataloader_iter_monitoring")
    _try("train_step_debug", "rollback_train_step")
    _try("fetch_worker_debug", "rollback_fetcher")
    _try("fetch_worker_debug", "rollback_worker_loop")
    _try("dataset_debug", "rollback_compose")
    _try("dataset_debug", "rollback_dataset")
    if _head_hooks:
        _try("head_timing_debug", "rollback_head_hooks", _head_hooks)
        _head_hooks = []
    for _h in _sbn_handles:
        try:
            _h.remove()
        except Exception:
            pass
    _sbn_handles = []

    _patch_registry.clear()
    _injected = False
    _injected_level = None
    print("[DEBUG HOOKS] Rollback complete.", flush=True)


# ============================================================================
# 便捷别名
# ============================================================================

def enable():
    """inject_all() 的别名，方便在 config 中使用"""
    return inject_all()


# ============================================================================
# 模块级说明
# ============================================================================
"""
依赖关系:
  inject_debug_hooks.py
  ├── train_loop_debug.py   (patch_train_loop, enable_queue_monitoring,
  │                          enable_dataloader_iter_monitoring, register_sbn_hooks)
  ├── train_step_debug.py   (import 时自动 monkey-patch)
  ├── fetch_worker_debug.py (patch_fetcher, patch_worker_loop)
  ├── dataset_debug.py      (patch_compose, patch_dataset)
  └── head_timing_debug.py  (patch_head_timing)

注入时序:
  训练启动
  ├─ import inject_debug_hooks
  ├─ inject_all(level="L2")
  │   ├─ _patch_queue_monitor()          ← Queue.put/get monkey-patch
  │   ├─ _patch_dataloader_iter()        ← DataLoader iter monkey-patch
  │   ├─ _patch_fetcher()                ← _MapDatasetFetcher.fetch monkey-patch
  │   ├─ _patch_worker_loop()            ← _worker_loop monkey-patch
  │   ├─ _patch_train_loop()             ← Loop.run_epoch/run_iter monkey-patch
  │   ├─ _patch_train_step()             ← MMDistributedDataParallel.train_step
  │   ├─ _patch_compose()                ← Compose.__call__ monkey-patch
  │   └─ _patch_dataset()                ← Dataset.getitem monkey-patch
  ├─ 模型构建
  ├─ inject_head_hooks(model) [L3]       ← register_forward_hook
  └─ 训练开始 ...
"""
