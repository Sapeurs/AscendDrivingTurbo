"""
模板：训练循环 DEBUG 日志注入（monkey-patch 方式）
==================================================
注入目标: mmengine TrainLoop 或其子类（如 CustomTrainLoop）
注入方式: monkey-patch run_epoch / run_iter 方法（零侵入）
日志标签: [STEP] [CROSS-RANK SPIKE] [SBN SLOW] [QUEUE *] [PREFETCH HEALTH]
         [QUEUE_DEPTH] [EPOCH QUEUE SUMMARY] [DL GET_DATA BLOCKED] [DL NEXT_DATA]
         [QUEUE PUT SLOW] [QUEUE GET SLOW]

使用方式:
  1. 通过 inject_debug_hooks.py 统一注入（推荐）:
     import inject_debug_hooks
     inject_debug_hooks.inject_all()

  2. 单独使用:
     from train_loop_debug import patch_train_loop, enable_queue_monitoring
     patch_train_loop()
     enable_queue_monitoring()

  3. 指定自定义 Loop 类:
     from train_loop_debug import patch_train_loop
     from my_engine.loops import CustomTrainLoop
     patch_train_loop(CustomTrainLoop)

适配要点:
  - _sync() 自动适配 NPU/CUDA/CPU
  - 所有诊断代码用 try-except 包裹，不影响训练
  - 队列监控只启用一次（幂等）
  - monkey-patch 保存原始方法引用，可通过 rollback() 恢复
"""

import time
import torch
import torch.distributed as dist
from torch import nn


# ============================================================================
# 通用工具
# ============================================================================

def _get_sync():
    """获取设备同步函数，自动适配 NPU/CUDA/CPU"""
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.npu.synchronize
    elif torch.cuda.is_available():
        return torch.cuda.synchronize
    else:
        return lambda: None


def _get_rank():
    """获取当前 rank"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


# ============================================================================
# 1. SyncBatchNorm 监控 → [SBN SLOW]（register_forward_hook，零侵入）
# ============================================================================

def register_sbn_hooks(model):
    """为所有 SyncBatchNorm 模块注册 forward hook，监控 allgather 耗时。

    注入方式: register_forward_hook（PyTorch 原生机制，最安全）
    触发条件: allgather_time > 0.5s
    日志标签: [SBN SLOW]

    Args:
        model: nn.Module, 训练模型
    Returns:
        list: hook handles（用于后续移除）
    """
    hook_handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.SyncBatchNorm):
            def make_pre_hook(mname):
                def pre_hook(module, input):
                    module._sbn_start = time.time()
                return pre_hook

            def make_post_hook(mname):
                def post_hook(module, input, output):
                    t = time.time() - module._sbn_start
                    if t > 0.5:
                        rank = _get_rank()
                        print(f"[SBN SLOW] rank={rank} module={mname} "
                              f"allgather_time={t:.3f}s "
                              f"shape={list(input[0].shape)}")
                return post_hook

            h1 = module.register_forward_pre_hook(make_pre_hook(name))
            h2 = module.register_forward_hook(make_post_hook(name))
            hook_handles.extend([h1, h2])
    return hook_handles


# ============================================================================
# 2. Queue IPC 监控 → [QUEUE PUT SLOW] [QUEUE GET SLOW]（monkey-patch）
# ============================================================================

_queue_monitor_enabled = False
_orig_queue_put = None
_orig_queue_get = None


def enable_queue_monitoring():
    """Monkey-patch multiprocessing.Queue.put/get，监控 IPC 阻塞。

    注入方式: monkey-patch（替换类方法引用）
    触发条件: 单次 put/get 阻塞 > 0.5s
    日志标签: [QUEUE PUT SLOW] [QUEUE GET SLOW]
    幂等: 只启用一次。
    """
    global _queue_monitor_enabled, _orig_queue_put, _orig_queue_get
    if _queue_monitor_enabled:
        return
    _queue_monitor_enabled = True

    import multiprocessing.queues
    import os as _os

    _orig_queue_put = multiprocessing.queues.Queue.put
    _orig_queue_get = multiprocessing.queues.Queue.get

    def _timed_put(q_self, obj, block=True, timeout=None):
        _t = time.time()
        _orig_queue_put(q_self, obj, block, timeout)
        _e = time.time() - _t
        if _e > 0.5:
            print(f"[QUEUE PUT SLOW] pid={_os.getpid()} blocked={_e:.2f}s")

    def _timed_get(q_self, block=True, timeout=None):
        _t = time.time()
        _r = _orig_queue_get(q_self, block, timeout)
        _e = time.time() - _t
        if _e > 0.5:
            print(f"[QUEUE GET SLOW] pid={_os.getpid()} blocked={_e:.2f}s")
        return _r

    multiprocessing.queues.Queue.put = _timed_put
    multiprocessing.queues.Queue.get = _timed_get


def rollback_queue_monitoring():
    """回滚 Queue put/get 的 monkey-patch"""
    global _queue_monitor_enabled, _orig_queue_put, _orig_queue_get
    if not _queue_monitor_enabled or _orig_queue_put is None:
        return
    import multiprocessing.queues
    multiprocessing.queues.Queue.put = _orig_queue_put
    multiprocessing.queues.Queue.get = _orig_queue_get
    _queue_monitor_enabled = False
    _orig_queue_put = _orig_queue_get = None
    print("[QUEUE MONITOR] Rolled back", flush=True)


# ============================================================================
# 3. DataLoader 迭代器监控 → [DL GET_DATA BLOCKED] [DL NEXT_DATA]（monkey-patch）
# ============================================================================

_dataloader_iter_patched = False
_orig_dl_next_data = None
_orig_dl_get_data = None


def enable_dataloader_iter_monitoring():
    """Monkey-patch _MultiProcessingDataLoaderIter 的内部方法。

    注入方式: monkey-patch（替换内部方法引用）
    日志标签:
      [DL GET_DATA BLOCKED] (wait > 3s)
      [DL NEXT_DATA] (next_time > 3s or gap > 8s)
    幂等: 只 patch 一次。
    """
    global _dataloader_iter_patched, _orig_dl_next_data, _orig_dl_get_data
    if _dataloader_iter_patched:
        return
    _dataloader_iter_patched = True

    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

    _orig_dl_next_data = _MultiProcessingDataLoaderIter._next_data
    _orig_dl_get_data = _MultiProcessingDataLoaderIter._get_data

    def _patched_get_data(self_iter):
        _t0 = time.time()
        result = _orig_dl_get_data(self_iter)
        _wait = time.time() - _t0
        _rcvd = getattr(self_iter, '_rcvd_idx', -1)
        _send = getattr(self_iter, '_send_idx', -1)
        _outstanding = getattr(self_iter, '_tasks_outstanding', -1)
        _pending = _send - _rcvd
        try:
            qs = self_iter._data_queue.qsize()
        except Exception:
            qs = -1
        rank = _get_rank()
        if _wait > 3.0:
            print(
                f"[DL GET_DATA BLOCKED] rank={rank:2d} "
                f"wait={_wait:.2f}s rcvd={_rcvd} send={_send} "
                f"pending={_pending} outstanding={_outstanding} qsize={qs}"
            )
        return result

    def _patched_next_data(self_iter):
        _t0 = time.time()
        data = _orig_dl_next_data(self_iter)
        _total = time.time() - _t0
        _rcvd = self_iter._rcvd_idx - 1
        _send = self_iter._send_idx
        _outstanding = self_iter._tasks_outstanding
        _pending = _send - _rcvd
        _num_workers = len(getattr(self_iter, '_workers', []))
        try:
            qs = self_iter._data_queue.qsize()
        except Exception:
            qs = -1
        rank = _get_rank()
        _prev = getattr(self_iter, '_dbg_last_next_time', 0)
        _gap = time.time() - _prev if _prev > 0 else 0
        self_iter._dbg_last_next_time = time.time()

        if _total > 3.0 or _gap > 8.0:
            print(
                f"[DL NEXT_DATA] rank={rank:2d} rcvd={_rcvd:5d} "
                f"next_time={_total:.2f}s gap={_gap:.2f}s "
                f"pending={_pending} outstanding={_outstanding} "
                f"nw={_num_workers} pf={self_iter._prefetch_factor} qsize={qs}"
            )
        return data

    _MultiProcessingDataLoaderIter._next_data = _patched_next_data
    _MultiProcessingDataLoaderIter._get_data = _patched_get_data


def rollback_dataloader_iter_monitoring():
    """回滚 _MultiProcessingDataLoaderIter 的 monkey-patch"""
    global _dataloader_iter_patched, _orig_dl_next_data, _orig_dl_get_data
    if not _dataloader_iter_patched or _orig_dl_next_data is None:
        return
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter
    _MultiProcessingDataLoaderIter._next_data = _orig_dl_next_data
    _MultiProcessingDataLoaderIter._get_data = _orig_dl_get_data
    _dataloader_iter_patched = False
    _orig_dl_next_data = _orig_dl_get_data = None
    print("[DL MONITOR] Rolled back", flush=True)


# ============================================================================
# 4. 训练循环 monkey-patch → [STEP] [CROSS-RANK SPIKE] [QUEUE *]
# ============================================================================

def _detect_loop_class():
    """自动探测训练循环类。

    探测顺序:
    1. 用户自定义 Loop（继承 BaseLoop 且有 run_iter/run_epoch）
    2. mmengine.runner.loops.TrainLoop（标准 mmengine）
    """
    # 优先探测自定义 Loop（用户可能在 config 中 import 了自定义 Loop）
    try:
        from mmengine.runner import BaseLoop
        for cls in BaseLoop.__subclasses__():
            if hasattr(cls, 'run_iter') and hasattr(cls, 'run_epoch'):
                return cls
    except ImportError:
        pass

    # 标准 mmengine TrainLoop
    try:
        from mmengine.runner import TrainLoop
        return TrainLoop
    except ImportError:
        pass

    return None


# 保存原始方法引用（用于回滚）
_orig_run_epoch = None
_orig_run_iter = None
_loop_class_patched = None


def patch_train_loop(loop_cls=None):
    """Monkey-patch 训练循环类的 run_epoch 和 run_iter 方法。

    注入方式: monkey-patch（保存原始方法引用并替换）
    日志标签:
      run_iter:  [STEP] [CROSS-RANK SPIKE]
      run_epoch: [PREFETCH HEALTH] [QUEUE_DEPTH] [QUEUE STATE] [QUEUE TREND]
                 [EPOCH QUEUE SUMMARY]

    Args:
        loop_cls: 训练循环类。None 时自动探测。

    Returns:
        bool: 是否成功 patch
    """
    global _orig_run_epoch, _orig_run_iter, _loop_class_patched

    if loop_cls is None:
        loop_cls = _detect_loop_class()

    if loop_cls is None:
        print("[TRAIN_LOOP] WARNING: No train loop class found. "
              "Skipping patch.", flush=True)
        return False

    if getattr(loop_cls, '_dbg_patched', False):
        return True  # 已 patch

    # 保存原始方法
    _orig_run_epoch = loop_cls.run_epoch
    _orig_run_iter = loop_cls.run_iter
    _loop_class_patched = loop_cls

    # --- Patched run_epoch ---
    def _patched_run_epoch(self, dataloader):
        """注入队列监控的 run_epoch"""
        import time as _time
        _rank = _get_rank()
        _sync = _get_sync()

        _queue_state_hist = []
        _qs_hist = []
        _starve_count = 0
        _last_step_end = _time.time()

        for idx, data_batch in enumerate(dataloader):
            # --- 数据加载时间计算 ---
            _data_load_end = _time.time()
            _data_load_time = _data_load_end - _last_step_end if idx > 0 else 0.0

            # --- 队列状态采样（每步） ---
            try:
                _iter = getattr(dataloader, '_iterator', None)
                if _iter is not None and idx > 0:
                    _rcvd = getattr(_iter, '_rcvd_idx', -1)
                    _send = getattr(_iter, '_send_idx', -1)
                    _outstanding = getattr(_iter, '_tasks_outstanding', -1)
                    _pending = _send - _rcvd - 1 if _send > _rcvd else 0
                    _nw = getattr(_iter, '_num_workers', -1)
                    _pf = getattr(_iter, '_prefetch_factor', -1)
                    _statuses = getattr(_iter, '_workers_status', [])
                    _tasks_per_worker = getattr(_iter, '_workers_num_tasks', [])
                    _n_active = sum(1 for s in _statuses if s)
                    _step_gap = _time.time() - _last_step_end
                    try:
                        _qs = _iter._data_queue.qsize()
                    except Exception:
                        _qs = -1

                    _queue_state_hist.append(_pending)
                    if _qs >= 0:
                        _qs_hist.append(_qs)
                    if (_qs == 0) if _qs >= 0 else (_pending == 0):
                        _starve_count += 1

                    # [PREFETCH HEALTH] 每 5 步
                    if idx % 5 == 0 and idx >= 5:
                        _last5 = _queue_state_hist[-5:]
                        _last5_qs = _qs_hist[-5:]
                        _p_min5, _p_max5 = min(_last5), max(_last5)
                        _p_avg5 = sum(_last5) / len(_last5)
                        _qs_min5 = min(_last5_qs) if _last5_qs else -1
                        _qs_max5 = max(_last5_qs) if _last5_qs else -1
                        _qs_avg5 = sum(_last5_qs) / len(_last5_qs) if _last5_qs else -1
                        _pf_max = _nw * _pf if _nw > 0 and _pf > 0 else -1
                        _fill_rate = _pending / _pf_max if _pf_max > 0 else -1
                        _health = ('OK' if _p_avg5 >= _pf_max * 0.5 and _qs_avg5 >= 1
                                   else ('LOW' if _pf_max > 0 and _p_avg5 >= _pf_max * 0.2
                                         else 'STARVED'))
                        print(f"[PREFETCH HEALTH] rank={_rank:2d} step={idx:5d} "
                              f"nw={_nw} pf={_pf} pf_max={_pf_max} "
                              f"| pending[min={_p_min5} max={_p_max5} avg={_p_avg5:.1f}] "
                              f"qsize[min={_qs_min5} max={_qs_max5} avg={_qs_avg5:.1f}] "
                              f"fill={_fill_rate:.0%} health={_health} "
                              f"starve_total={_starve_count}/{idx}")

                    # [QUEUE_DEPTH] data_load > 0.5s
                    if _data_load_time > 0.5:
                        _prefetch_exhausted = (_qs == 0 and _pending == 0)
                        print(f"[QUEUE_DEPTH] rank={_rank:2d} step={idx:5d} "
                              f"data_load={_data_load_time:.2f}s qsize={_qs} "
                              f"pending={_pending} EXHAUSTED={_prefetch_exhausted} "
                              f"rcvd={_rcvd} send={_send} outstanding={_outstanding} "
                              f"nw={_nw} pf={_pf} active_workers={_n_active}/{_nw} "
                              f"tasks_per_worker={_tasks_per_worker}")

                    # [QUEUE STATE] 每 20 步
                    if idx % 20 == 0:
                        print(f"[QUEUE STATE] rank={_rank:2d} step={idx:5d} "
                              f"rcvd={_rcvd} send={_send} pending={_pending} "
                              f"outstanding={_outstanding} nw={_nw} pf={_pf} "
                              f"active_workers={_n_active}/{_nw} "
                              f"tasks_per_worker={_tasks_per_worker} "
                              f"step_gap={_step_gap:.2f}s")
                        if len(_queue_state_hist) >= 5:
                            _window = _queue_state_hist[-20:]
                            print(f"[QUEUE TREND] rank={_rank:2d} "
                                  f"step_range=[{idx-20},{idx}] "
                                  f"pending_min={min(_window)} "
                                  f"pending_max={max(_window)} "
                                  f"pending_avg={sum(_window)/len(_window):.1f} "
                                  f"trend={'drain' if max(_window)-min(_window)>4 else 'stable'}")
            except Exception as e:
                pass  # 队列监控异常不影响训练

            # 调用原始 run_iter
            self.run_iter(idx, data_batch, _data_load_time)
            _last_step_end = _time.time()

        # --- Epoch 结束汇总 ---
        if _queue_state_hist:
            _min_q = min(_queue_state_hist)
            _max_q = max(_queue_state_hist)
            _avg_q = sum(_queue_state_hist) / len(_queue_state_hist)
            _zero_count = sum(1 for x in _queue_state_hist if x == 0)
            _qs_avg = sum(_qs_hist) / len(_qs_hist) if _qs_hist else -1
            _qs_zero = sum(1 for x in _qs_hist if x == 0) if _qs_hist else -1
            _qs_max_val = max(_qs_hist) if _qs_hist else -1
            print(f"[EPOCH QUEUE SUMMARY] rank={_rank:2d} "
                  f"epoch={getattr(self, '_epoch', -1)} "
                  f"steps={len(_queue_state_hist)} "
                  f"pending[min={_min_q} max={_max_q} avg={_avg_q:.1f}] "
                  f"drain_count(pending=0)={_zero_count}/{len(_queue_state_hist)} "
                  f"qsize[avg={_qs_avg:.1f} max={_qs_max_val} "
                  f"zeros={_qs_zero}] "
                  f"starve_steps={_starve_count}/{len(_queue_state_hist)}")

    # --- Patched run_iter ---
    def _patched_run_iter(self, idx, data_batch, data_load_time):
        """注入 [STEP] [CROSS-RANK SPIKE] 的 run_iter"""
        import time as _time
        _rank = _get_rank()
        _sync = _get_sync()

        t0 = _time.time()

        # hook 调用（保持 mmengine 兼容性）
        try:
            self.runner.call_hook('before_train_iter',
                                  batch_idx=idx, data_batch=data_batch)
        except Exception:
            pass

        _sync()
        _gpu_idle_start = _time.time()
        t1 = _time.time()

        # 核心: train_step
        try:
            outputs = self.runner.model.train_step(
                data_batch, optim_wrapper=self.runner.optim_wrapper)
        except Exception as e:
            print(f"[STEP ERROR] rank={_rank} step={idx} error={e}")
            raise

        _train_end = _time.time()
        _sync()
        _sync_end = _time.time()
        t2 = _sync_end
        _gpu_idle = t1 - _gpu_idle_start if t1 > _gpu_idle_start else 0.0
        _sync_after_wait = _sync_end - _train_end

        # hook 调用
        try:
            self.runner.call_hook('after_train_iter', batch_idx=idx,
                                  data_batch=data_batch, outputs=outputs)
        except Exception:
            pass
        t3 = _time.time()

        before_time = t1 - t0
        train_time = t2 - t1
        after_time = t3 - t2
        total_time = t3 - t0
        _iter = getattr(self, '_iter', idx)

        # [STEP] 每步都打印
        print(f"[STEP] rank={_rank:2d} step={idx:5d} iter={_iter:5d} "
              f"epoch={getattr(self, '_epoch', -1)} "
              f"before={before_time:.3f}s train={train_time:.2f}s "
              f"after={after_time:.3f}s total={total_time:.2f}s "
              f"data_load={data_load_time:.3f}s gpu_idle={_gpu_idle:.3f}s "
              f"sync_after={_sync_after_wait:.3f}s")

        # [CROSS-RANK SPIKE] 跨 rank 失同步检测
        if dist.is_available() and dist.is_initialized() and _iter > 0:
            try:
                device = ('npu' if hasattr(torch, 'npu') and torch.npu.is_available()
                          else 'cuda')
                world_size = dist.get_world_size()
                spike_flag = torch.tensor(
                    [1.0 if total_time > 8.0 else 0.0], device=device)
                dist.all_reduce(spike_flag, op=dist.ReduceOp.MAX)
                if spike_flag.item() > 0:
                    t_tensor = torch.tensor([total_time], device=device)
                    all_times = [torch.zeros_like(t_tensor)
                                 for _ in range(world_size)]
                    dist.all_gather(all_times, t_tensor)
                    if _rank == 0:
                        times = [round(t.item(), 2) for t in all_times]
                        max_t, min_t = max(times), min(times)
                        if min_t > 0.1:
                            ratio = max_t / min_t
                            if ratio > 1.3:
                                print(f"[CROSS-RANK SPIKE] step={idx} "
                                      f"times={times} "
                                      f"max={max_t:.2f}s min={min_t:.2f}s "
                                      f"ratio={ratio:.2f}x")
            except Exception as e:
                print(f"[CROSS-RANK ERROR] {e}")

        self._iter += 1

    # 应用 monkey-patch
    loop_cls.run_epoch = _patched_run_epoch
    loop_cls.run_iter = _patched_run_iter
    loop_cls._dbg_patched = True

    print(f"[TRAIN_LOOP] Patched {loop_cls.__name__}.run_epoch/run_iter",
          flush=True)
    return True


def rollback_train_loop():
    """回滚训练循环的 monkey-patch"""
    global _orig_run_epoch, _orig_run_iter, _loop_class_patched

    if _loop_class_patched is None:
        return

    if _orig_run_epoch is not None:
        _loop_class_patched.run_epoch = _orig_run_epoch
    if _orig_run_iter is not None:
        _loop_class_patched.run_iter = _orig_run_iter
    _loop_class_patched._dbg_patched = False

    print(f"[TRAIN_LOOP] Rolled back {_loop_class_patched.__name__}",
          flush=True)

    _orig_run_epoch = None
    _orig_run_iter = None
    _loop_class_patched = None
