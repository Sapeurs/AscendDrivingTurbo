"""
模板：Dataset & Compose DEBUG 日志注入（monkey-patch 方式）
============================================================
注入目标: Dataset.getitem() + Compose.__call__()
注入方式: monkey-patch 方法（零侵入，无需修改用户类或替换 Compose）
日志标签:
  Dataset: [WORKER SLOW] [WORKER TASK DETAIL] [WORKER DATA INFO]
  Compose: [IO DETAIL] [LD_TRANSFORMS]

使用方式:
  1. 通过 inject_debug_hooks.py 统一注入（推荐）:
     import inject_debug_hooks
     inject_debug_hooks.inject_all()

  2. 单独使用:
     from dataset_debug import patch_compose, patch_dataset
     patch_compose()
     patch_dataset()  # 自动探测所有 BaseDataset 子类

  3. 指定特定 Dataset 类:
     from my_dataset import MyDataset
     patch_dataset(MyDataset)

适配要点:
  - Compose: monkey-patch Compose.__call__，在每个 transform 前后添加计时
  - Dataset: monkey-patch getitem/__getitem__，自动探测 pipeline 名称
  - 自动适配 NPU/CUDA/CPU 环境
  - 幂等: 只 patch 一次
"""

import os
import time
import torch.distributed as dist


# ============================================================================
# 通用工具
# ============================================================================

def _get_rank():
    """获取当前 rank"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


# ============================================================================
# Part 1: Compose monkey-patch → [IO DETAIL] [LD_TRANSFORMS]
# ============================================================================

_compose_patched = False


def patch_compose(compose_cls=None):
    """Monkey-patch Compose.__call__，添加每个 transform 的计时。

    注入方式: monkey-patch（保存原始 __call__ 引用并替换）
    日志标签:
      [IO DETAIL]      单个 transform > 1.0s（最多 30 次）
      [LD_TRANSFORMS]  pipeline 级汇总（total >= 0.5s）

    Args:
        compose_cls: Compose 类。None 时使用 mmengine.dataset.Compose。

    幂等: 只 patch 一次。
    """
    global _compose_patched
    if _compose_patched:
        return
    _compose_patched = True

    if compose_cls is None:
        try:
            from mmengine.dataset import Compose
        except ImportError:
            print("[COMPOSE] WARNING: mmengine not found. Skipping patch.",
                  flush=True)
            return
    else:
        Compose = compose_cls

    _orig_call = Compose.__call__

    def _patched_call(self, data):
        """增强版 __call__，添加 transform 级计时"""
        self._last_timings = []
        _t_total_start = time.time()

        for t in self.transforms:
            _t0 = time.time()
            t(data)
            _dt = time.time() - _t0
            self._last_timings.append((t.__class__.__name__, _dt))

            # [IO DETAIL] 单个 transform > 1s，最多 30 次
            if _dt > 1.0:
                if not hasattr(self, '_slow_log_count'):
                    self._slow_log_count = 0
                if self._slow_log_count < 30:
                    print(f"[IO DETAIL] pid={os.getpid()} "
                          f"transform={t.__class__.__name__} time={_dt:.2f}s")
                    self._slow_log_count += 1

        self._last_total = time.time() - _t_total_start

        # 为 print_timing_summary 添加辅助方法
        if not hasattr(self, 'get_timing_summary'):
            def _get_timing_summary(top_n=10):
                if not hasattr(self, '_last_timings') or not self._last_timings:
                    return [], getattr(self, '_last_total', 0.0)
                ranked = sorted(self._last_timings, key=lambda x: -x[1])
                return ranked[:top_n], getattr(self, '_last_total', 0.0)
            self.get_timing_summary = _get_timing_summary

        if not hasattr(self, 'print_timing_summary'):
            def _print_timing_summary(rank, pid, idx,
                                      pipeline_name="pipeline", top_n=8):
                if not hasattr(self, '_last_timings') or not self._last_timings:
                    return
                summary, total = self.get_timing_summary(top_n)
                if total < 0.5:
                    return
                parts = [f"{n}={dt:.2f}s" for n, dt in summary if dt >= 0.01]
                print(f"[{pipeline_name.upper().replace('_DATA_PIPELINE', '')}_TRANSFORMS] "
                      f"rank={rank:2d} pid={pid:6d} idx={idx:5d} "
                      f"{pipeline_name}_total={total:.2f}s "
                      f"breakdown=[{' '.join(parts)}]")
            self.print_timing_summary = _print_timing_summary

    Compose.__call__ = _patched_call
    print("[COMPOSE] Patched Compose.__call__", flush=True)


# ============================================================================
# Part 2: Dataset monkey-patch → [WORKER SLOW] [WORKER TASK DETAIL]
#                                    [WORKER DATA INFO]
# ============================================================================

_dataset_classes_patched = []


def patch_dataset(dataset_cls=None):
    """Monkey-patch Dataset 子类的 getitem 方法。

    注入方式: monkey-patch（保存原始 getitem 引用并替换）
    日志标签:
      [WORKER SLOW]         total > 3s 时触发
      [WORKER TASK DETAIL]  task > 4s 时触发
      [WORKER DATA INFO]    task > 4s 时触发（数据复杂度快照）

    Args:
        dataset_cls: Dataset 类。None 时自动探测所有 BaseDataset 子类。

    幂等: 同一类只 patch 一次。
    """
    if dataset_cls is not None:
        _patch_single_dataset(dataset_cls)
        return

    # 自动探测所有 Dataset 子类
    dataset_classes = _detect_dataset_classes()
    if not dataset_classes:
        print("[DATASET] WARNING: No Dataset subclasses found. "
              "Skipping patch.", flush=True)
        return

    for cls, method_name in dataset_classes:
        _patch_single_dataset(cls, method_name)

    print(f"[DATASET] Patched {len(dataset_classes)} dataset classes",
          flush=True)


def _detect_dataset_classes():
    """自动探测所有 Dataset 子类。

    Returns:
        list: [(cls, method_name), ...]
        method_name: 'getitem' 或 '__getitem__'
    """
    results = []

    # 探测 mmengine BaseDataset 子类
    try:
        from mmengine.dataset import BaseDataset
        for cls in BaseDataset.__subclasses__():
            if hasattr(cls, 'getitem'):
                results.append((cls, 'getitem'))
            elif hasattr(cls, '__getitem__'):
                results.append((cls, '__getitem__'))
    except ImportError:
        pass

    # 探测 torch Dataset 子类
    try:
        from torch.utils.data import Dataset as TorchDataset
        for cls in TorchDataset.__subclasses__():
            if cls not in [r[0] for r in results]:
                if hasattr(cls, '__getitem__'):
                    results.append((cls, '__getitem__'))
    except ImportError:
        pass

    return results


def _patch_single_dataset(dataset_cls, method_name=None):
    """Patch 单个 Dataset 类。

    Args:
        dataset_cls: Dataset 类
        method_name: 方法名 ('getitem' 或 '__getitem__')
    """
    global _dataset_classes_patched

    # 幂等检查
    if dataset_cls in _dataset_classes_patched:
        return

    if method_name is None:
        method_name = 'getitem' if hasattr(dataset_cls, 'getitem') else '__getitem__'

    if not hasattr(dataset_cls, method_name):
        print(f"[DATASET] WARNING: {dataset_cls.__name__} has no "
              f"{method_name} method. Skipping.", flush=True)
        return

    _orig_method = getattr(dataset_cls, method_name)

    def _patched_method(self, idx, *args, **kwargs):
        """增强版 getitem，添加计时诊断"""
        t_start = time.time()
        pid = os.getpid()
        rank = _get_rank()

        try:
            # --- Stage 1: get_data_info ---
            t_getinfo_start = time.time()
            data = self.get_data_info(idx)
            getinfo_time = time.time() - t_getinfo_start
        except Exception as e:
            print(f"[DATASET ERROR] get_data_info failed: {e}")
            # 降级：直接调用原始方法
            return _orig_method(self, idx, *args, **kwargs)

        # --- 检测 pipeline 结构 ---
        pipeline_times = {}

        # 尝试检测标准 pipeline 名称
        pipeline_names = _detect_pipeline_names(self)

        if pipeline_names:
            # 有明确的 pipeline 结构
            # --- Stage 2: IO pipeline ---
            t_pio_start = time.time()
            io_pipeline = getattr(self, pipeline_names.get('io', ''), None)
            if io_pipeline is not None:
                try:
                    io_pipeline(data)
                except Exception:
                    pass
            pipeline_io_time = time.time() - t_pio_start

            # --- Stage 3: Task pipelines ---
            t_pipeline_start = time.time()
            for pname, attr_name in pipeline_names.get('tasks', {}).items():
                pipeline = getattr(self, attr_name, None)
                if pipeline is not None:
                    _t_p0 = time.time()
                    try:
                        pipeline(data)
                    except Exception as e:
                        pass
                    pipeline_times[pname] = time.time() - _t_p0
            task_time = time.time() - t_pipeline_start

            # --- Stage 4: Pack pipeline ---
            t_pack_start = time.time()
            pack_pipeline = getattr(self, pipeline_names.get('pack', ''), None)
            if pack_pipeline is not None:
                try:
                    pack_pipeline(data)
                except Exception:
                    pass
            pack_time = time.time() - t_pack_start

        else:
            # 没有明确的 pipeline 结构，直接调用原始方法
            return _orig_method(self, idx, *args, **kwargs)

        # --- Deploy pipeline (如有) ---
        if hasattr(self, 'deploy_pipeline'):
            try:
                if len(self.deploy_pipeline.transforms) != 0:
                    self.deploy_pipeline(data)
            except Exception:
                pass

        # --- 总计时 & 日志打印 ---
        total_time = time.time() - t_start

        # [WORKER SLOW] total > 3s
        if total_time > 3.0:
            print(f"[WORKER SLOW] rank={rank:2d} pid={pid:6d} idx={idx:5d} "
                  f"getinfo={getinfo_time:.2f}s "
                  f"pio={pipeline_io_time:.2f}s "
                  f"task={task_time:.2f}s pack={pack_time:.2f}s "
                  f"total={total_time:.2f}s")

            # [WORKER TASK DETAIL] task > 4s
            if task_time > 4.0 and pipeline_times:
                _ppl_str = " ".join(
                    f"{n}={t:.2f}s" for n, t in pipeline_times.items()
                )
                print(f"[WORKER TASK DETAIL] rank={rank:2d} pid={pid:6d} "
                      f"idx={idx:5d} task={task_time:.2f}s "
                      f"breakdown=[{_ppl_str}]")

                # [WORKER DATA INFO] 数据复杂度快照
                try:
                    _complexity = _describe_data_complexity(data)
                    print(f"[WORKER DATA INFO] rank={rank:2d} pid={pid:6d} "
                          f"idx={idx:5d} {_complexity}")
                except Exception:
                    pass

                # 各 pipeline 的 transform 分解
                for _name, _dt in pipeline_times.items():
                    _p = getattr(self, pipeline_names.get('tasks', {}).get(_name, ''), None)
                    if (_p is not None and hasattr(_p, "print_timing_summary")
                            and _dt > 4.0):
                        try:
                            _p.print_timing_summary(
                                rank=rank, pid=pid, idx=idx,
                                pipeline_name=_name, top_n=8,
                            )
                        except Exception:
                            pass

        return data

    # 应用 monkey-patch
    setattr(dataset_cls, method_name, _patched_method)
    _dataset_classes_patched.append(dataset_cls)
    print(f"[DATASET] Patched {dataset_cls.__name__}.{method_name}",
          flush=True)


def _detect_pipeline_names(dataset_instance):
    """自动检测 Dataset 实例中的 pipeline 结构。

    Returns:
        dict: {
            'io': 'data_pipeline',       # IO pipeline 属性名
            'tasks': {                    # Task pipeline 属性名映射
                'od_data_pipeline': 'od_data_pipeline',
                'ld_data_pipeline': 'ld_data_pipeline',
                ...
            },
            'pack': 'data_package_pipeline'  # Pack pipeline 属性名
        }
        如果无法检测，返回 None。
    """
    result = {'tasks': {}}

    # 检测 IO pipeline
    for name in ['data_pipeline', 'io_pipeline', 'pipeline']:
        if hasattr(dataset_instance, name):
            result['io'] = name
            break

    # 检测 Task pipelines
    task_pipeline_attrs = [
        'od_data_pipeline', 'ld_data_pipeline',
        'tl_data_pipeline', 'ts_data_pipeline',
        'db_data_pipeline', 'task_pipeline',
    ]
    for attr in task_pipeline_attrs:
        if hasattr(dataset_instance, attr):
            result['tasks'][attr] = attr

    # 检测 Pack pipeline
    for name in ['data_package_pipeline', 'pack_pipeline']:
        if hasattr(dataset_instance, name):
            result['pack'] = name
            break

    # 如果没有任何 pipeline，返回 None
    if not result['io'] and not result['tasks']:
        return None

    return result


# ============================================================================
# Part 3: 数据复杂度快照函数
# ============================================================================

def _describe_data_complexity(data, max_items=5):
    """生成数据复杂度快照字符串，用于 [WORKER DATA INFO]。

    通用实现: 遍历 data dict，提取 tensor/ndarray/list 的 shape 信息。
    """
    parts = []
    if not isinstance(data, dict):
        return f"type={type(data).__name__}"

    # 尝试提取定位信息
    for key in ('clip_name', 'frame_info', 'dataset_name'):
        val = data.get(key)
        if val is not None:
            parts.append(f"{key}={val}")

    # 提取 anno_labels 中的 shape 信息
    anno = data.get('anno_labels')
    if isinstance(gt, dict):
        anno_parts = []
        for k, v in gt.items():
            try:
                if hasattr(v, 'shape'):
                    nz = 0
                    try:
                        import numpy as np
                        if isinstance(v, np.ndarray):
                            nz = int(np.count_nonzero(v))
                        elif hasattr(v, 'data'):
                            import torch
                            if isinstance(v, torch.Tensor):
                                nz = int(torch.count_nonzero(v).item())
                    except Exception:
                        pass
                    shape_str = ','.join(str(d) for d in v.shape)
                    nz_str = f",nz={nz}" if nz > 0 else ""
                    anno_parts.append(f"{k}({shape_str}{nz_str})")
                elif isinstance(v, (list, tuple)):
                    anno_parts.append(f"{k}(len={len(v)})")
            except Exception:
                anno_parts.append(f"{k}(?)")
        if anno_parts:
            parts.append(f"anno_labels=[{', '.join(anno_parts[:max_items])}]")

    # 提取 img_inputs 形状
    img = data.get('img_inputs') or data.get('img')
    if img is not None:
        try:
            if hasattr(img, 'shape'):
                parts.append(f"img_shape={list(img.shape)}")
            elif isinstance(img, list) and len(img) > 0 and hasattr(img[0], 'shape'):
                parts.append(f"img_inputs=[{list(img[0].shape)}] x{len(img)}")
        except Exception:
            pass

    return ' '.join(parts) if parts else "no_complexity_info"


# ============================================================================
# 回滚函数
# ============================================================================

def rollback_compose():
    """回滚 Compose 的 monkey-patch"""
    global _compose_patched
    if not _compose_patched:
        return

    try:
        from mmengine.dataset import Compose
        import importlib
        import mmengine.dataset
        importlib.reload(mmengine.dataset)
    except ImportError:
        pass

    _compose_patched = False
    print("[COMPOSE] Rolled back", flush=True)


def rollback_dataset(dataset_cls=None):
    """回滚 Dataset 的 monkey-patch"""
    global _dataset_classes_patched

    if dataset_cls is not None:
        if dataset_cls in _dataset_classes_patched:
            _dataset_classes_patched.remove(dataset_cls)
    else:
        _dataset_classes_patched.clear()

    print("[DATASET] Rolled back", flush=True)
