"""
训练性能诊断日志 — 针对当前工程的适配注入脚本 (v3.0)
=====================================================
零侵入: 通过 hook/monkey-patch 注入 DEBUG 日志，不修改任何用户代码。

适配目标:
  - CustomDistributedDataParallel (qcraft 模型包装器)
  - QCompose (qcraft 数据管道)
  - PerceptionOneModelDataSet (qcraft 数据集)
  - FvpTrainLoop (qcraft 训练循环)

使用方式:
  在 tools/train.py 开头添加:
    import inject_debug_hooks_v3
    inject_debug_hooks_v3.inject_all()
"""
import os
import sys
import time as _tmod
import traceback

# ============================================================================
# 全局配置
# ============================================================================
DEBUG_LOG_LEVEL = os.environ.get("DEBUG_LOG_LEVEL", "L2").upper()
SAMPLE_INTERVAL = int(os.environ.get("DEBUG_SAMPLE_INTERVAL", "10"))
SLOW_THRESHOLD = float(os.environ.get("DEBUG_SLOW_THRESHOLD", "6.0"))

_injected = False


def _get_sync():
    import torch
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.npu.synchronize
    elif torch.cuda.is_available():
        return torch.cuda.synchronize
    return lambda: None


def _get_rank():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


# ============================================================================
# L1-1: Queue 监控
# ============================================================================
def _patch_queue_monitor():
    import multiprocessing.queues
    if getattr(multiprocessing.queues.Queue, '_mf_diag_patched', False):
        return
    multiprocessing.queues.Queue._mf_diag_patched = True

    _orig_put = multiprocessing.queues.Queue.put
    _orig_get = multiprocessing.queues.Queue.get

    def _timed_put(self, obj, block=True, timeout=None):
        _t = _tmod.time()
        _orig_put(self, obj, block, timeout)
        _e = _tmod.time() - _t
        if _e > 0.5:
            print(f"[QUEUE PUT SLOW] pid={os.getpid()} blocked={_e:.2f}s", flush=True)

    def _timed_get(self, block=True, timeout=None):
        _t = _tmod.time()
        _r = _orig_get(self, block, timeout)
        _e = _tmod.time() - _t
        if _e > 0.5:
            print(f"[QUEUE GET SLOW] pid={os.getpid()} blocked={_e:.2f}s", flush=True)
        return _r

    multiprocessing.queues.Queue.put = _timed_put
    multiprocessing.queues.Queue.get = _timed_get
    print("[DEBUG HOOKS] L1: queue monitor patched", flush=True)


# ============================================================================
# L1-2: DataLoader 迭代器监控
# ============================================================================
def _patch_dataloader_iter():
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter
    if getattr(_MultiProcessingDataLoaderIter, '_mf_diag_patched', False):
        return
    _MultiProcessingDataLoaderIter._mf_diag_patched = True

    _orig_get_data = _MultiProcessingDataLoaderIter._get_data
    _orig_next_data = _MultiProcessingDataLoaderIter._next_data

    def _patched_get_data(self_iter):
        _t0 = _tmod.time()
        result = _orig_get_data(self_iter)
        _wait = _tmod.time() - _t0
        _rcvd = getattr(self_iter, '_rcvd_idx', -1)
        _send = getattr(self_iter, '_send_idx', -1)
        if _wait > 3.0:
            rank = _get_rank()
            try:
                qs = self_iter._data_queue.qsize()
            except Exception:
                qs = -1
            print(f"[DL GET_DATA BLOCKED] rank={rank:2d} "
                  f"wait={_wait:.2f}s rcvd={_rcvd} send={_send} qsize={qs}", flush=True)
        return result

    def _patched_next_data(self_iter):
        _t0 = _tmod.time()
        data = _orig_next_data(self_iter)
        _total = _tmod.time() - _t0
        _rcvd = self_iter._rcvd_idx - 1
        _prev = getattr(self_iter, '_mf_last_next_time', 0)
        _gap = _tmod.time() - _prev if _prev > 0 else 0
        self_iter._mf_last_next_time = _tmod.time()
        if _total > 3.0 or _gap > 8.0:
            rank = _get_rank()
            try:
                qs = self_iter._data_queue.qsize()
            except Exception:
                qs = -1
            print(f"[DL NEXT_DATA] rank={rank:2d} rcvd={_rcvd:5d} "
                  f"next_time={_total:.2f}s gap={_gap:.2f}s qsize={qs}", flush=True)
        return data

    _MultiProcessingDataLoaderIter._get_data = _patched_get_data
    _MultiProcessingDataLoaderIter._next_data = _patched_next_data
    print("[DEBUG HOOKS] L1: dataloader iter patched", flush=True)


# ============================================================================
# L1-3: Fetcher 监控
# ============================================================================
def _patch_fetcher():
    from torch.utils.data._utils.fetch import _MapDatasetFetcher
    if getattr(_MapDatasetFetcher, '_mf_diag_patched', False):
        return
    _MapDatasetFetcher._mf_diag_patched = True

    _orig_fetch = _MapDatasetFetcher.fetch

    def _patched_fetch(self, possibly_batched_index):
        _wid = int(os.environ.get("LOCAL_RANK", 0)) if os.environ.get("LOCAL_RANK") else 0
        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
                data = self.dataset.__getitems__(possibly_batched_index)
            else:
                data = []
                _per_sample_times = []
                for idx in possibly_batched_index:
                    _t0 = _tmod.time()
                    item = self.dataset[idx]
                    _dt = _tmod.time() - _t0
                    _per_sample_times.append(_dt)
                    data.append(item)

                for i, (idx, dt) in enumerate(zip(possibly_batched_index, _per_sample_times)):
                    if dt > 1.5:
                        print(f"[FETCH SAMPLE SLOW] lr={_wid} pid={os.getpid()} "
                              f"dataset_idx={idx} slot={i}/{len(possibly_batched_index)} "
                              f"time={dt:.3f}s", flush=True)

                if _per_sample_times and len(possibly_batched_index) > 1:
                    _total = sum(_per_sample_times)
                    _max_t = max(_per_sample_times)
                    _max_i = _per_sample_times.index(_max_t)
                    print(f"[FETCH BATCH] lr={_wid} pid={os.getpid()} "
                          f"n={len(possibly_batched_index)} "
                          f"total={_total:.3f}s max={_max_t:.3f}s "
                          f"max_idx={possibly_batched_index[_max_i]} "
                          f"min={min(_per_sample_times):.3f}s", flush=True)
        else:
            data = self.dataset[possibly_batched_index]

        _collate_t0 = _tmod.time()
        result = self.collate_fn(data)
        _collate_time = _tmod.time() - _collate_t0
        if _collate_time > 0.5:
            print(f"[FETCH COLLATE SLOW] pid={os.getpid()} "
                  f"n={len(data) if isinstance(data, list) else 1} "
                  f"collate_time={_collate_time:.3f}s", flush=True)
        return result

    _MapDatasetFetcher.fetch = _patched_fetch
    print("[DEBUG HOOKS] L1: fetcher patched", flush=True)


# ============================================================================
# L1-4: 训练循环 monkey-patch
# ============================================================================
def _patch_train_loop():
    try:
        from qcraft.engine.loops.fvp.fvp_loop import FvpTrainLoop
    except ImportError:
        print("[DEBUG HOOKS] WARNING: FvpTrainLoop not found", flush=True)
        return

    if getattr(FvpTrainLoop, '_mf_diag_patched', False):
        return

    _orig_run_epoch = FvpTrainLoop.run_epoch
    _orig_run_iter = FvpTrainLoop.run_iter

    def _patched_run_epoch(self):
        """注入队列监控的 run_epoch"""
        import time as _time
        import torch.distributed as dist
        _rank = _get_rank()

        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()

        _queue_state_hist = []
        _qs_hist = []
        _starve_count = 0
        _last_step_end = _time.time()
        epoch_length = len(self.dataloader)

        for idx, data_batch in enumerate(self.dataloader):
            if idx >= epoch_length:
                break

            _data_load_end = _time.time()
            _data_load_time = _data_load_end - _last_step_end if idx > 0 else 0.0

            # 队列状态采样
            try:
                _iter = getattr(self.dataloader, '_iterator', None)
                if _iter is not None and idx > 0:
                    _rcvd = getattr(_iter, '_rcvd_idx', -1)
                    _send = getattr(_iter, '_send_idx', -1)
                    _outstanding = getattr(_iter, '_tasks_outstanding', -1)
                    _pending = _send - _rcvd - 1 if _send > _rcvd else 0
                    _nw = getattr(_iter, '_num_workers', -1)
                    _pf = getattr(_iter, '_prefetch_factor', -1)
                    _statuses = getattr(_iter, '_workers_status', [])
                    _n_active = sum(1 for s in _statuses if s)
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
                        _p_min5, _p_max5 = min(_last5), max(_last5)
                        _p_avg5 = sum(_last5) / len(_last5)
                        _last5_qs = _qs_hist[-5:]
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
                              f"starve={_starve_count}/{idx}", flush=True)

                    # [QUEUE_DEPTH] data_load > 0.5s
                    if _data_load_time > 0.5:
                        _exhausted = (_qs == 0 and _pending == 0)
                        print(f"[QUEUE_DEPTH] rank={_rank:2d} step={idx:5d} "
                              f"data_load={_data_load_time:.2f}s qsize={_qs} "
                              f"pending={_pending} EXHAUSTED={_exhausted} "
                              f"nw={_nw} pf={_pf} active={_n_active}/{_nw}", flush=True)

                    # [QUEUE STATE] 每 20 步
                    if idx % 20 == 0:
                        print(f"[QUEUE STATE] rank={_rank:2d} step={idx:5d} "
                              f"rcvd={_rcvd} send={_send} pending={_pending} "
                              f"outstanding={_outstanding} nw={_nw} pf={_pf} "
                              f"active={_n_active}/{_nw}", flush=True)
                        if len(_queue_state_hist) >= 5:
                            _w = _queue_state_hist[-20:]
                            print(f"[QUEUE TREND] rank={_rank:2d} "
                                  f"range=[{idx-20},{idx}] "
                                  f"pending[min={min(_w)} max={max(_w)} "
                                  f"avg={sum(_w)/len(_w):.1f}]", flush=True)
            except Exception:
                pass

            self.run_iter(idx, data_batch)
            _last_step_end = _time.time()

        # [EPOCH QUEUE SUMMARY]
        if _queue_state_hist:
            _min_q = min(_queue_state_hist)
            _max_q = max(_queue_state_hist)
            _avg_q = sum(_queue_state_hist) / len(_queue_state_hist)
            _zero_count = sum(1 for x in _queue_state_hist if x == 0)
            print(f"[EPOCH QUEUE SUMMARY] rank={_rank:2d} epoch={self._epoch} "
                  f"steps={len(_queue_state_hist)} "
                  f"pending[min={_min_q} max={_max_q} avg={_avg_q:.1f}] "
                  f"drain={_zero_count}/{len(_queue_state_hist)} "
                  f"starve={_starve_count}/{len(_queue_state_hist)}", flush=True)

        self.runner.call_hook('after_train_epoch')
        self._epoch += 1

    def _patched_run_iter(self, idx, data_batch):
        """注入 [STEP] [CROSS-RANK SPIKE] 的 run_iter"""
        import time as _time
        import torch
        import torch.distributed as dist
        _rank = _get_rank()
        _sync = _get_sync()

        t0 = _time.time()
        self.runner.call_hook('before_train_iter', batch_idx=idx, data_batch=data_batch)

        _sync()
        _gpu_idle_start = _time.time()
        t1 = _time.time()

        outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper)

        _train_end = _time.time()
        _sync()
        _sync_end = _time.time()
        t2 = _sync_end
        _gpu_idle = t1 - _gpu_idle_start if t1 > _gpu_idle_start else 0.0
        _sync_after = _sync_end - _train_end

        self.runner.call_hook('after_train_iter', batch_idx=idx,
                              data_batch=data_batch, outputs=outputs)
        t3 = _time.time()

        before_time = t1 - t0
        train_time = t2 - t1
        after_time = t3 - t2
        total_time = t3 - t0
        _iter = getattr(self, '_iter', idx)
        _data_load_time = t0 - getattr(self, '_mf_last_step_end', t0)

        # [STEP] 每步都打印
        print(f"[STEP] rank={_rank:2d} step={idx:5d} iter={_iter:5d} "
              f"epoch={getattr(self, '_epoch', -1)} "
              f"before={before_time:.3f}s train={train_time:.2f}s "
              f"after={after_time:.3f}s total={total_time:.2f}s "
              f"data_load={_data_load_time:.3f}s gpu_idle={_gpu_idle:.3f}s "
              f"sync_after={_sync_after:.3f}s", flush=True)

        # [CROSS-RANK SPIKE]
        if dist.is_available() and dist.is_initialized() and _iter > 0:
            try:
                device = 'npu' if hasattr(torch, 'npu') and torch.npu.is_available() else 'cuda'
                world_size = dist.get_world_size()
                spike_flag = torch.tensor([1.0 if total_time > 8.0 else 0.0], device=device)
                dist.all_reduce(spike_flag, op=dist.ReduceOp.MAX)
                if spike_flag.item() > 0:
                    t_tensor = torch.tensor([total_time], device=device)
                    all_times = [torch.zeros_like(t_tensor) for _ in range(world_size)]
                    dist.all_gather(all_times, t_tensor)
                    if _rank == 0:
                        times = [round(t.item(), 2) for t in all_times]
                        max_t, min_t = max(times), min(times)
                        if min_t > 0.1 and max_t / min_t > 1.3:
                            print(f"[CROSS-RANK SPIKE] step={idx} "
                                  f"times={times} max={max_t:.2f}s min={min_t:.2f}s "
                                  f"ratio={max_t/min_t:.2f}x", flush=True)
            except Exception as e:
                print(f"[CROSS-RANK ERROR] {e}", flush=True)

        self._iter += 1
        self._mf_last_step_end = _time.time()

    FvpTrainLoop.run_epoch = _patched_run_epoch
    FvpTrainLoop.run_iter = _patched_run_iter
    FvpTrainLoop._mf_diag_patched = True
    print("[DEBUG HOOKS] L1: FvpTrainLoop patched", flush=True)


# ============================================================================
# L1-5: train_step monkey-patch (CustomDistributedDataParallel)
# ============================================================================
def _patch_train_step():
    try:
        from qcraft.models.model_wrapper.distributed import CustomDistributedDataParallel
    except ImportError:
        print("[DEBUG HOOKS] WARNING: CustomDistributedDataParallel not found", flush=True)
        return

    if getattr(CustomDistributedDataParallel, '_mf_diag_patched', False):
        return

    _orig_train_step = CustomDistributedDataParallel.train_step

    def _profiled_train_step(self, data, optim_wrapper):
        """注入 [TRAIN_STEP_PROFILE] 的 train_step"""
        import torch
        _sync = _get_sync()
        _rank = _get_rank()

        if not hasattr(self, '_mf_step_cnt'):
            self._mf_step_cnt = 0
        self._mf_step_cnt += 1
        _step = self._mf_step_cnt

        # [MOD_DIAG] 首次调用
        if _rank == 0 and not getattr(self, '_mf_mod_diag_done', False):
            self._mf_mod_diag_done = True
            _mt = type(self.module).__name__
            print(f"[MOD_DIAG] module_type={_mt}", flush=True)

        _sync()
        _t0 = _tmod.time()

        try:
            result = _orig_train_step(self, data, optim_wrapper)
        except Exception as e:
            print(f"[TRAIN_STEP ERROR] step={_step} error={e}", flush=True)
            raise

        _sync()
        _t_end = _tmod.time()
        _total_t = _t_end - _t0

        # 采样控制
        if _step % SAMPLE_INTERVAL == 0 or _total_t > SLOW_THRESHOLD:
            print(f"[TRAIN_STEP_PROFILE] rank={_rank:2d} step={_step:5d} "
                  f"total={_total_t:.3f}s", flush=True)

        return result

    CustomDistributedDataParallel.train_step = _profiled_train_step
    CustomDistributedDataParallel._mf_diag_patched = True
    print("[DEBUG HOOKS] L1: CustomDistributedDataParallel.train_step patched", flush=True)


# ============================================================================
# L1-6: SyncBatchNorm hooks
# ============================================================================
def _register_sbn_hooks(model):
    from torch import nn
    hook_handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.SyncBatchNorm):
            def make_pre_hook(mname):
                def pre_hook(module, input):
                    module._sbn_start = _tmod.time()
                return pre_hook
            def make_post_hook(mname):
                def post_hook(module, input, output):
                    t = _tmod.time() - module._sbn_start
                    if t > 0.5:
                        rank = _get_rank()
                        print(f"[SBN SLOW] rank={rank} module={mname} "
                              f"allgather_time={t:.3f}s", flush=True)
                return post_hook
            h1 = module.register_forward_pre_hook(make_pre_hook(name))
            h2 = module.register_forward_hook(make_post_hook(name))
            hook_handles.extend([h1, h2])
    if hook_handles:
        print(f"[DEBUG HOOKS] L1: SBN hooks registered ({len(hook_handles)//2} modules)", flush=True)
    return hook_handles


# ============================================================================
# L2-1: Compose + QCompose monkey-patch
# ============================================================================
def _patch_compose():
    patched_count = 0

    # Patch mmengine Compose
    try:
        from mmengine.dataset import Compose
        if not getattr(Compose, '_mf_diag_patched', False):
            _orig_call = Compose.__call__
            def _patched_compose_call(self, data):
                _t_total_start = _tmod.time()
                _timings = []
                for t in self.transforms:
                    _t0 = _tmod.time()
                    result = t(data)
                    _dt = _tmod.time() - _t0
                    _timings.append((t.__class__.__name__, _dt))
                    if result is not None:
                        data = result
                    if _dt > 1.0:
                        if not hasattr(self, '_mf_slow_count'):
                            self._mf_slow_count = 0
                        if self._mf_slow_count < 30:
                            print(f"[IO DETAIL] pid={os.getpid()} "
                                  f"transform={t.__class__.__name__} time={_dt:.2f}s", flush=True)
                            self._mf_slow_count += 1
                _total = _tmod.time() - _t_total_start
                if _total > 0.5:
                    _top = sorted(_timings, key=lambda x: -x[1])[:5]
                    _parts = [f"{n}={dt:.2f}s" for n, dt in _top if dt >= 0.01]
                    print(f"[COMPOSE_TRANSFORMS] pid={os.getpid()} "
                          f"total={_total:.2f}s breakdown=[{' '.join(_parts)}]", flush=True)
                return data
            Compose.__call__ = _patched_compose_call
            Compose._mf_diag_patched = True
            patched_count += 1
    except ImportError:
        pass

    # Patch QCompose
    try:
        from qcraft.datasets.utils.compose import QCompose
        if not getattr(QCompose, '_mf_diag_patched', False):
            _orig_qcall = QCompose.__call__
            def _patched_qcompose_call(self, data):
                _t_total_start = _tmod.time()
                _timings = []
                for t in self.transforms:
                    _t0 = _tmod.time()
                    result = t(data)
                    _dt = _tmod.time() - _t0
                    _timings.append((t.__class__.__name__, _dt))
                    if result is not None:
                        data = result
                    if _dt > 1.0:
                        if not hasattr(self, '_mf_slow_count'):
                            self._mf_slow_count = 0
                        if self._mf_slow_count < 30:
                            print(f"[IO DETAIL] pid={os.getpid()} "
                                  f"transform={t.__class__.__name__} time={_dt:.2f}s", flush=True)
                            self._mf_slow_count += 1
                _total = _tmod.time() - _t_total_start
                if _total > 0.5:
                    _top = sorted(_timings, key=lambda x: -x[1])[:5]
                    _parts = [f"{n}={dt:.2f}s" for n, dt in _top if dt >= 0.01]
                    print(f"[QCOMPOSE_TRANSFORMS] pid={os.getpid()} "
                          f"total={_total:.2f}s breakdown=[{' '.join(_parts)}]", flush=True)
                return data
            QCompose.__call__ = _patched_qcompose_call
            QCompose._mf_diag_patched = True
            patched_count += 1
    except ImportError:
        pass

    print(f"[DEBUG HOOKS] L2: compose patched ({patched_count} classes)", flush=True)


# ============================================================================
# L2-2: Dataset monkey-patch
# ============================================================================
def _patch_dataset():
    try:
        from qcraft.datasets.perception_onemodel.perception_onemodel_dataset import PerceptionOneModelDataSet
    except ImportError:
        print("[DEBUG HOOKS] WARNING: PerceptionOneModelDataSet not found", flush=True)
        return

    if getattr(PerceptionOneModelDataSet, '_mf_diag_patched', False):
        return

    _orig_getitem = PerceptionOneModelDataSet.__getitem__

    def _patched_getitem(self, idx):
        _t_start = _tmod.time()
        _pid = os.getpid()
        _rank = _get_rank()

        result = _orig_getitem(self, idx)

        _total_time = _tmod.time() - _t_start

        # [WORKER SLOW] total > 3s
        if _total_time > 3.0:
            print(f"[WORKER SLOW] rank={_rank:2d} pid={_pid:6d} idx={idx:5d} "
                  f"total={_total_time:.2f}s", flush=True)

        return result

    PerceptionOneModelDataSet.__getitem__ = _patched_getitem
    PerceptionOneModelDataSet._mf_diag_patched = True
    print("[DEBUG HOOKS] L2: PerceptionOneModelDataSet patched", flush=True)


# ============================================================================
# L3: Head timing hooks
# ============================================================================
def _register_head_hooks(model):
    """自动探测模型中的 head 模块并注册 timing hooks"""
    import torch.nn as nn

    # 自动探测 head 模块
    head_keywords = ['head', 'backbone', 'neck']
    head_modules = {}
    for name, module in model.named_modules():
        if not name or '.' in name:
            continue
        if any(kw in name.lower() for kw in head_keywords):
            head_modules[name] = module

    if not head_modules:
        for attr in dir(model):
            if any(kw in attr.lower() for kw in head_keywords):
                mod = getattr(model, attr, None)
                if isinstance(mod, nn.Module):
                    head_modules[attr] = mod

    if not head_modules:
        print("[DEBUG HOOKS] L3: No head modules found, skipping", flush=True)
        return [], {}

    timings = {}
    hooks = []

    for name, module in head_modules.items():
        def make_pre_hook(_name):
            def pre_hook(m, i):
                timings[f'{_name}_start'] = _tmod.time()
            return pre_hook

        def make_post_hook(_name):
            def post_hook(m, i, o):
                start = timings.pop(f'{_name}_start', None)
                if start is not None:
                    timings[_name] = _tmod.time() - start
            return post_hook

        h1 = module.register_forward_pre_hook(make_pre_hook(name))
        h2 = module.register_forward_hook(make_post_hook(name))
        hooks.extend([h1, h2])

    # 注册打印 hook
    main_model = getattr(model, 'module', model)
    _step_cnt = [0]

    def _print_hook(module, input, output):
        _step_cnt[0] += 1
        active = {k: v for k, v in timings.items()
                  if not k.endswith('_start') and v > 0.01}
        if not active:
            return
        if _step_cnt[0] % SAMPLE_INTERVAL == 0 or sum(active.values()) > SLOW_THRESHOLD:
            rank = _get_rank()
            parts = [f"{k}={v:.3f}s" for k, v in active.items()]
            print(f"[HEAD HOOK] rank={rank} step={_step_cnt[0]} "
                  f"{' '.join(parts)} total={sum(active.values()):.3f}s", flush=True)

    h = main_model.register_forward_hook(_print_hook)
    hooks.append(h)

    print(f"[DEBUG HOOKS] L3: {len(head_modules)} head hooks registered: "
          f"{list(head_modules.keys())}", flush=True)
    return hooks, timings


# ============================================================================
# 主入口
# ============================================================================
def inject_all(level=None, model=None):
    global _injected
    if _injected:
        print("[DEBUG HOOKS] Already injected, skipping", flush=True)
        return

    if level is None:
        level = DEBUG_LOG_LEVEL
    level = level.upper()

    print(f"[DEBUG HOOKS] === Injecting at level {level} ===", flush=True)

    # L1: 框架层
    _patch_queue_monitor()
    _patch_dataloader_iter()
    _patch_fetcher()
    _patch_train_loop()
    _patch_train_step()

    # L2: 业务层
    if level in ("L2", "L3"):
        _patch_compose()
        _patch_dataset()

    # L3: Head 层（需要 model）
    if level == "L3":
        if model is not None:
            _register_head_hooks(model)
        else:
            print("[DEBUG HOOKS] L3: model not provided yet. "
                  "Call inject_head_hooks(model) after model is built.", flush=True)

    _injected = True
    print(f"[DEBUG HOOKS] === Injection complete at level {level} ===", flush=True)


def inject_head_hooks(model):
    """延迟注入 L3 Head hooks"""
    return _register_head_hooks(model)


def inject_sbn_hooks(model):
    """延迟注入 SBN hooks"""
    return _register_sbn_hooks(model)
