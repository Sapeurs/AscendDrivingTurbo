"""
模板：Fetcher & Worker DEBUG 日志注入（monkey-patch 方式）
==========================================================
注入目标: _MapDatasetFetcher.fetch + _worker_loop
注入方式: monkey-patch 方法/函数（零侵入，无需替换文件）
日志标签:
  Fetcher: [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE SLOW]
  Worker:  [WORKER DIAG] [WORKER SUMMARY]

使用方式:
  1. 通过 inject_debug_hooks.py 统一注入（推荐）:
     import inject_debug_hooks
     inject_debug_hooks.inject_all()

  2. 单独使用:
     from fetch_worker_debug import patch_fetcher, patch_worker_loop
     patch_fetcher()
     patch_worker_loop()

适配要点:
  - Fetcher: monkey-patch _MapDatasetFetcher.fetch 方法
  - Worker: monkey-patch torch.utils.data._utils.worker._worker_loop 函数
  - ⚠️ Worker patch 必须在 DataLoader.__iter__() 创建 worker 进程之前调用
  - NPU 环境: 如果有框架文件覆盖（如 npu_plugin），需在覆盖后执行 patch
  - 自动适配 NPU/CUDA/CPU 环境
"""

import os
import time as _time


# ============================================================================
# Part 1: Fetcher monkey-patch → [FETCH BATCH] [FETCH SAMPLE SLOW]
#                                    [FETCH COLLATE SLOW]
# ============================================================================

_fetcher_patched = False


def patch_fetcher():
    """Monkey-patch _MapDatasetFetcher.fetch 方法，添加 batch/sample 级计时。

    注入方式: monkey-patch（保存原始 fetch 方法引用并替换）
    日志标签:
      [FETCH SAMPLE SLOW]  单样本 __getitem__ > 1.5s
      [FETCH BATCH]        每个 batch 的 fetch 分解（batch_size > 1）
      [FETCH COLLATE SLOW] collate_fn > 0.5s
    幂等: 只 patch 一次。
    """
    global _fetcher_patched
    if _fetcher_patched:
        return
    _fetcher_patched = True

    from torch.utils.data._utils.fetch import _MapDatasetFetcher

    _orig_fetch = _MapDatasetFetcher.fetch

    def _patched_fetch(self, possibly_batched_index):
        """增强版 fetch，添加计时诊断"""
        _wid = (int(os.environ.get("LOCAL_RANK", 0))
                if os.environ.get("LOCAL_RANK") else 0)

        if self.auto_collation:
            if (hasattr(self.dataset, "__getitems__")
                    and self.dataset.__getitems__):
                data = self.dataset.__getitems__(possibly_batched_index)
            else:
                data = []
                _per_sample_times = []
                for idx in possibly_batched_index:
                    _t0 = _time.time()
                    item = self.dataset[idx]
                    _dt = _time.time() - _t0
                    _per_sample_times.append(_dt)
                    data.append(item)

                # [FETCH SAMPLE SLOW] 单样本 > 1.5s
                for i, (idx, dt) in enumerate(
                        zip(possibly_batched_index, _per_sample_times)):
                    if dt > 1.5:
                        print(
                            f"[FETCH SAMPLE SLOW] lr={_wid} "
                            f"pid={os.getpid()} "
                            f"dataset_idx={idx} "
                            f"sample_slot={i}/{len(possibly_batched_index)} "
                            f"time={dt:.3f}s"
                        )

                # [FETCH BATCH] batch 级统计
                if _per_sample_times and len(possibly_batched_index) > 1:
                    _total = sum(_per_sample_times)
                    _max_t = max(_per_sample_times)
                    _max_i = _per_sample_times.index(_max_t)
                    print(
                        f"[FETCH BATCH] lr={_wid} pid={os.getpid()} "
                        f"n_samples={len(possibly_batched_index)} "
                        f"total_getitem={_total:.3f}s "
                        f"max_sample={_max_t:.3f}s "
                        f"max_idx={possibly_batched_index[_max_i]} "
                        f"min_sample={min(_per_sample_times):.3f}s "
                        f"per_sample={[round(t, 2) for t in _per_sample_times]}"
                    )
        else:
            data = self.dataset[possibly_batched_index]

        # [FETCH COLLATE SLOW] collate > 0.5s
        _collate_t0 = _time.time()
        result = self.collate_fn(data)
        _collate_time = _time.time() - _collate_t0
        if _collate_time > 0.5:
            print(
                f"[FETCH COLLATE SLOW] lr={_wid} pid={os.getpid()} "
                f"n_samples={len(data) if isinstance(data, list) else 1} "
                f"collate_time={_collate_time:.3f}s"
            )
        return result

    _MapDatasetFetcher.fetch = _patched_fetch
    print("[FETCHER] Patched _MapDatasetFetcher.fetch", flush=True)


# ============================================================================
# Part 2: Worker loop monkey-patch → [WORKER DIAG] [WORKER SUMMARY]
# ============================================================================

_worker_loop_patched = False


def patch_worker_loop():
    """Monkey-patch _worker_loop 函数，添加 Worker 诊断。

    注入方式: monkey-patch（保存原始 _worker_loop 引用并替换）
    日志标签:
      [WORKER DIAG]     每次迭代诊断（触发条件: 前3次/每10次/慢迭代）
      [WORKER SUMMARY]  Worker 退出时汇总

    ⚠️ 关键限制:
      - 必须在 DataLoader.__iter__() 创建 worker 进程之前调用
      - worker 进程是 fork 出来的，patch 只影响 fork 后的子进程
      - 如果 NPU plugin 在启动时 cp 覆盖了 worker.py，
        需要确保 patch 在 cp 之后执行

    幂等: 只 patch 一次。
    """
    global _worker_loop_patched
    if _worker_loop_patched:
        return
    _worker_loop_patched = True

    try:
        from torch.utils.data._utils import worker as _worker_module
    except ImportError:
        print("[WORKER] WARNING: Cannot import torch worker module. "
              "Skipping patch.", flush=True)
        return

    _orig_worker_loop = _worker_module._worker_loop

    def _patched_worker_loop(
        worker_id, dataset, index_queue, data_queue, done_event,
        auto_collation, collate_fn, drop_last, seed, init_fn, watchdog
    ):
        """增强版 _worker_loop，添加诊断计时"""
        import os as _os
        import signal

        _local_rank = int(_os.environ.get("LOCAL_RANK", 0))
        _iter_count = 0
        _last_put_end = _time.time()
        _total_fetch_time = 0.0
        _max_fetch_time = 0.0
        _min_fetch_time = float('inf')
        _total_idx_wait = 0.0
        _total_put_time = 0.0
        _slow_iters = 0
        _pid = _os.getpid()

        # 调用原始 worker loop 的初始化逻辑
        try:
            # PyTorch >= 1.12
            MP_STATUS_CHECK_INTERVAL = _worker_module.MP_STATUS_CHECK_INTERVAL
        except AttributeError:
            MP_STATUS_CHECK_INTERVAL = 5.0

        # 初始化（与原始 _worker_loop 相同）
        try:
            if init_fn is not None:
                init_fn(worker_id)
            fetcher = _worker_module._dataset_kind_map[
                _worker_module._MapDatasetFetcher.__module__
            ] if False else None
        except Exception:
            pass

        # 创建 fetcher（复用 PyTorch 内部逻辑）
        try:
            from torch.utils.data._utils.fetch import _MapDatasetFetcher
            fetcher = _MapDatasetFetcher(dataset, auto_collation,
                                         collate_fn, drop_last)
        except Exception:
            fetcher = None

        if watchdog is not None:
            try:
                signal.signal(signal.SIGUSR1,
                              _worker_module._worker_result_handler)
            except Exception:
                pass

        # 主循环（ monkey-patch 版本，添加计时）
        try:
            while True:
                _iter_t0 = _time.time()
                _idle_from_last_put = _iter_t0 - _last_put_end

                # --- idx_wait: 等待 index_queue 的时间 ---
                _idx_get_t0 = _time.time()
                try:
                    r = index_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)
                except Exception:
                    # 超时，检查 watchdog
                    if watchdog is not None and not watchdog.is_alive():
                        break
                    continue
                _idx_wait = _time.time() - _idx_get_t0
                _total_idx_wait += _idx_wait

                if r is None:
                    break  # 结束信号

                # 处理 index
                if isinstance(r[1], Exception):
                    # 异常处理（保持原始行为）
                    data_queue.put((r[0], r[1]))
                    continue

                idx, index = r

                # --- fetch 计时 ---
                _fetch_t0 = _time.time()
                try:
                    if fetcher is not None:
                        data = fetcher.fetch(index)
                    else:
                        if auto_collation:
                            data = [dataset[i] for i in index]
                            data = collate_fn(data)
                        else:
                            data = dataset[index]
                except Exception as e:
                    if auto_collation:
                        data = e
                    else:
                        data = (idx, e)
                    data_queue.put((idx if auto_collation else r[0], data))
                    continue
                _fetch_time = _time.time() - _fetch_t0
                _total_fetch_time += _fetch_time
                _max_fetch_time = max(_max_fetch_time, _fetch_time)
                _min_fetch_time = min(_min_fetch_time, _fetch_time)

                # --- put 计时 ---
                _put_t0 = _time.time()
                data_queue.put((idx, data))
                _put_time = _time.time() - _put_t0
                _total_put_time += _put_time
                _last_put_end = _time.time()

                _iter_total = _time.time() - _iter_t0
                _iter_count += 1

                # [WORKER DIAG] 触发条件: 前 3 次 / 每 10 次 / 慢迭代
                if (_iter_count <= 3 or _iter_count % 10 == 0
                        or _fetch_time > 3.0 or _iter_total > 5.0
                        or _put_time > 0.3):
                    _pf_idx = len(index) if isinstance(index, list) else 1
                    print(f"[WORKER DIAG] lr={_local_rank} wid={worker_id} "
                          f"pid={_pid} iter={_iter_count:5d} idx={idx:5d} "
                          f"pf_idx={_pf_idx} "
                          f"idx_wait={_idx_wait:.3f}s "
                          f"fetch={_fetch_time:.3f}s "
                          f"put={_put_time:.3f}s "
                          f"total={_iter_total:.3f}s "
                          f"idle={_idle_from_last_put:.3f}s")

                if _fetch_time > 3.0 or _iter_total > 5.0:
                    _slow_iters += 1

        except KeyboardInterrupt:
            pass
        except Exception as e:
            print(f"[WORKER ERROR] wid={worker_id} pid={_pid} error={e}")

        finally:
            # [WORKER SUMMARY]
            _avg_fetch = _total_fetch_time / max(_iter_count, 1)
            _avg_idx_wait = _total_idx_wait / max(_iter_count, 1)
            _avg_put = _total_put_time / max(_iter_count, 1)
            print(f"[WORKER SUMMARY] lr={_local_rank} wid={worker_id} "
                  f"pid={_pid} iters={_iter_count} "
                  f"avg_fetch={_avg_fetch:.3f}s "
                  f"min_fetch={_min_fetch_time:.3f}s "
                  f"max_fetch={_max_fetch_time:.3f}s "
                  f"avg_idx_wait={_avg_idx_wait:.3f}s "
                  f"avg_put={_avg_put:.3f}s "
                  f"slow_iters={_slow_iters}")

    _worker_module._worker_loop = _patched_worker_loop
    print("[WORKER] Patched _worker_loop", flush=True)


# ============================================================================
# NPU 环境特殊处理
# ============================================================================

def check_npu_override():
    """检测是否有 NPU plugin 覆盖了框架文件。

    如果检测到覆盖，输出警告并建议 patch 时机。

    Returns:
        dict: {framework_file: override_file} 覆盖映射
    """
    import subprocess

    overrides = {}

    # 检查常见 NPU plugin 覆盖目录
    npu_dirs = [
        "npu_plugin/bind_core_opt",
        "custom_npu_plugin",
        "npu_plugin/override",
    ]

    for d in npu_dirs:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith('.py'):
                    overrides[f] = os.path.join(d, f)

    if overrides:
        print("[NPU OVERRIDE] Detected framework file overrides:")
        for fw, override in overrides.items():
            print(f"  {fw} <- {override}")
        print("[NPU OVERRIDE] Ensure patch_*() is called AFTER these "
              "files are copied to framework directories.")

    return overrides


# ============================================================================
# 回滚函数
# ============================================================================

def rollback_fetcher():
    """回滚 Fetcher 的 monkey-patch"""
    global _fetcher_patched
    if not _fetcher_patched:
        return

    from torch.utils.data._utils.fetch import _MapDatasetFetcher
    # 注意：由于我们在 patch 时没有保存原始引用到模块级变量，
    # 这里需要重新导入原始模块
    import importlib
    import torch.utils.data._utils.fetch as fetch_module
    importlib.reload(fetch_module)

    _fetcher_patched = False
    print("[FETCHER] Rolled back", flush=True)


def rollback_worker_loop():
    """回滚 Worker loop 的 monkey-patch"""
    global _worker_loop_patched
    if not _worker_loop_patched:
        return

    from torch.utils.data._utils import worker as _worker_module
    import importlib
    importlib.reload(_worker_module)

    _worker_loop_patched = False
    print("[WORKER] Rolled back", flush=True)
