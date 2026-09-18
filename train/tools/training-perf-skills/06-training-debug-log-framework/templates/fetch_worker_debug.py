"""
模板：Fetcher & Worker DEBUG 日志注入
======================================
注入目标: _MapDatasetFetcher.fetch + _worker_loop
注入方式: 替换类 / monkey-patch worker 循环
日志标签:
  Fetcher: [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE SLOW]
  Worker:  [WORKER DIAG] [WORKER SUMMARY]

使用方法:
  1. 替换 _MapDatasetFetcher 类（fetch.py）
  2. 在 _worker_loop 中添加诊断逻辑（worker.py）

适配要点:
  - Fetcher 模板通用，可直接替换 PyTorch 原生 _MapDatasetFetcher
  - Worker 诊断需要修改 _worker_loop 主循环，需定位到用户工程中的 worker 实现
  - 如果是 NPU 环境，worker.py 通常在 qr_npu_plugin/bind_core_opt/ 下
"""

import os
import time as _time


# ============================================================================
# Part 1: Fetcher 替换 → [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE SLOW]
# ============================================================================
class _MapDatasetFetcher:
    """替换 PyTorch 原生 _MapDatasetFetcher，添加 batch/sample 级计时。

    日志:
      [FETCH SAMPLE SLOW]  单样本 __getitem__ > 1.5s
      [FETCH BATCH]        每个 batch 的 fetch 分解（batch_size > 1）
      [FETCH COLLATE SLOW] collate_fn > 0.5s
    """
    def __init__(self, dataset, auto_collation, collate_fn, drop_last):
        self.dataset = dataset
        self.auto_collation = auto_collation
        self.collate_fn = collate_fn
        self.drop_last = drop_last

    def fetch(self, possibly_batched_index):
        _wid = int(os.environ.get("LOCAL_RANK", 0)) if os.environ.get("LOCAL_RANK") else 0
        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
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
                            f"[FETCH SAMPLE SLOW] lr={_wid} pid={os.getpid()} "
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


# ============================================================================
# Part 2: Worker 诊断 → [WORKER DIAG] [WORKER SUMMARY]
# ============================================================================
"""
在 _worker_loop 的主循环中添加以下诊断逻辑。
定位: 找到用户工程中的 _worker_loop 函数（通常在 worker.py 中）。
在 while watchdog.is_alive() 循环的开头和结尾添加计时代码。

在循环开始前添加:
    _local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _iter_count = 0
    _last_put_end = _time.time()
    _total_fetch_time = 0.0
    _max_fetch_time = 0.0
    _min_fetch_time = float('inf')
    _total_idx_wait = 0.0
    _total_put_time = 0.0
    _slow_iters = 0

在 while 循环内（index_queue.get 之后、fetch 前后、data_queue.put 前后）添加:

    _iter_t0 = _time.time()
    _idle_from_last_put = _iter_t0 - _last_put_end

    # --- idx_wait: 等待 index_queue 的时间 ---
    _idx_get_t0 = _time.time()
    r = index_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)
    _idx_wait = _time.time() - _idx_get_t0
    _total_idx_wait += _idx_wait

    # ... 处理 r (原有逻辑) ...

    # --- fetch 计时 ---
    _fetch_t0 = _time.time()
    data = fetcher.fetch(index)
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
    if (_iter_count <= 3 or _iter_count % 10 == 0 or
            _fetch_time > 3.0 or _iter_total > 5.0 or _put_time > 0.3):
        print(f"[WORKER DIAG] lr={_local_rank} wid={worker_id} "
              f"pid={os.getpid()} iter={_iter_count:5d} idx={idx:5d} "
              f"nw={num_workers} pf_idx={len(index) if isinstance(index, list) else 1} "
              f"idx_wait={_idx_wait:.3f}s fetch={_fetch_time:.3f}s "
              f"put={_put_time:.3f}s total={_iter_total:.3f}s "
              f"idle={_idle_from_last_put:.3f}s")

    if _fetch_time > 3.0 or _iter_total > 5.0:
        _slow_iters += 1

在循环结束后（KeyboardInterrupt 或正常退出时）添加:

    # [WORKER SUMMARY]
    _avg_fetch = _total_fetch_time / max(_iter_count, 1)
    _avg_idx_wait = _total_idx_wait / max(_iter_count, 1)
    _avg_put = _total_put_time / max(_iter_count, 1)
    print(f"[WORKER SUMMARY] lr={_local_rank} wid={worker_id} "
          f"pid={os.getpid()} iters={_iter_count} "
          f"avg_fetch={_avg_fetch:.3f}s "
          f"min_fetch={_min_fetch_time:.3f}s "
          f"max_fetch={_max_fetch_time:.3f}s "
          f"avg_idx_wait={_avg_idx_wait:.3f}s "
          f"avg_put={_avg_put:.3f}s "
          f"slow_iters={_slow_iters}")
"""
