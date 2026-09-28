"""
模板：Dataset & Compose DEBUG 日志注入
=======================================
注入目标: Dataset.getitem() + Compose.__call__()
注入方式: 修改用户 Dataset 类 + 替换 Compose 为 TimedCompose
日志标签:
  Dataset: [WORKER SLOW] [WORKER TASK DETAIL] [WORKER DATA INFO]
  Compose: [IO DETAIL] [LD_TRANSFORMS]（或其他 pipeline 名）

使用方法:
  1. 在用户 Dataset 类的 getitem() 方法中注入计时逻辑
  2. 将 mmengine.dataset.Compose 替换为 TimedCompose

适配要点:
  - getitem 计时需要适配用户 Dataset 的具体 pipeline 名称
  - TASK_DATA_PIPELINE_NAMES 需根据实际代码调整
  - _describe_data_complexity 需要适配数据结构
  - TimedCompose 通用，可直接替换 mmengine.dataset.Compose
"""

import os
import time
import torch.distributed as dist
from mmengine.dataset import Compose


# ============================================================================
# Part 1: TimedCompose — 带计时的 Compose 替换
# ============================================================================
class TimedCompose(Compose):
    """替换 mmengine.dataset.Compose，添加每个 transform 的计时。

    日志:
      [IO DETAIL]      单个 transform > 1.0s（最多 30 次）
      [LD_TRANSFORMS]  pipeline 级汇总（total >= 0.5s）
    """
    def __init__(self, transforms):
        super().__init__(transforms=transforms)
        self._slow_log_count = 0
        self._last_timings = []
        self._last_total = 0.0

    def __call__(self, data):
        self._last_timings = []
        _t_total_start = time.time()
        for t in self.transforms:
            _t0 = time.time()
            t(data)
            _dt = time.time() - _t0
            self._last_timings.append((t.__class__.__name__, _dt))
            # [IO DETAIL] 单个 transform > 1s，最多 30 次
            if _dt > 1.0 and self._slow_log_count < 30:
                print(f"[IO DETAIL] pid={os.getpid()} "
                      f"transform={t.__class__.__name__} time={_dt:.2f}s")
                self._slow_log_count += 1
        self._last_total = time.time() - _t_total_start

    def get_timing_summary(self, top_n=10):
        """返回 [(name, time), ...] 按耗时降序排列的 top_n 个 transform。"""
        if not self._last_timings:
            return [], self._last_total
        ranked = sorted(self._last_timings, key=lambda x: -x[1])
        return ranked[:top_n], self._last_total

    def print_timing_summary(self, rank, pid, idx,
                             pipeline_name="pipeline", top_n=8):
        """打印 [LD_TRANSFORMS] 或类似标签的 pipeline 分解日志。"""
        if not self._last_timings:
            return
        summary, total = self.get_timing_summary(top_n)
        if total < 0.5:
            return
        parts = [f"{n}={dt:.2f}s" for n, dt in summary if dt >= 0.01]
        print(f"[{pipeline_name.upper().replace('_DATA_PIPELINE', '')}_TRANSFORMS] "
              f"rank={rank:2d} pid={pid:6d} idx={idx:5d} "
              f"{pipeline_name}_total={total:.2f}s "
              f"breakdown=[{' '.join(parts)}]")


# ============================================================================
# Part 2: Dataset getitem 计时 → [WORKER SLOW] [WORKER TASK DETAIL] [WORKER DATA INFO]
# ============================================================================
"""
在用户 Dataset 类中修改 getitem() 方法（或 __getitem__()）。

以下是需要注入的代码模板。需要根据用户实际的 pipeline 名称调整
TASK_DATA_PIPELINE_NAMES 列表。

===== 注入位置: getitem() 方法 =====

    def getitem(self, idx, queue_gap_time=0.0):
        t_start = time.time()
        pid = os.getpid()
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

        # --- Stage 1: get_data_info ---
        t_getinfo_start = time.time()
        data = self.get_data_info(idx)
        getinfo_time = time.time() - t_getinfo_start

        # --- Stage 2: IO pipeline (图片加载等) ---
        t_pio_start = time.time()
        self.data_pipeline(data)   # 用户实际的 IO pipeline 名称
        pipeline_io_time = time.time() - t_pio_start

        # --- 数据复杂度快照（可选） ---
        try:
            _complexity_snapshot = _describe_data_complexity(data)
        except Exception as _e:
            _complexity_snapshot = f"_snapshot_error={_e}"

        # --- Stage 3: Task pipelines ---
        t_pipeline_start = time.time()
        _per_pipeline_t = {}
        # ↓↓↓ 以下名称需要根据用户实际代码调整 ↓↓↓
        for name in self.TASK_DATA_PIPELINE_NAMES:
            # 例如: ['od_data_pipeline', 'ld_data_pipeline',
            #         'tl_data_pipeline', 'ts_data_pipeline']
            pipeline = getattr(self, name)
            if pipeline is not None:
                _t_p0 = time.time()
                try:
                    pipeline(data)
                except Exception as e:
                    print(f"ERROR Frame {data.get('sample_info', '?')}: {e}")
                _per_pipeline_t[name] = time.time() - _t_p0
        task_time = time.time() - t_pipeline_start

        # --- Stage 4: Pack pipeline ---
        t_pack_start = time.time()
        self.data_package_pipeline(data)  # 用户实际的 pack pipeline 名称
        pack_time = time.time() - t_pack_start

        # --- Deploy pipeline (如有) ---
        if hasattr(self, 'deploy_pipeline') and \\
                len(self.deploy_pipeline.transforms) != 0:
            self.deploy_pipeline(data)

        # --- 总计时 & 日志打印 ---
        total_time = time.time() - t_start

        # [WORKER SLOW] total > 3s
        if total_time > 3.0:
            gap_str = f"qgap={queue_gap_time:.2f}s " if queue_gap_time > 0 else ""
            print(f"[WORKER SLOW] rank={rank:2d} pid={pid:6d} idx={idx:5d} "
                  f"{gap_str}getinfo={getinfo_time:.2f}s "
                  f"pio={pipeline_io_time:.2f}s "
                  f"task={task_time:.2f}s pack={pack_time:.2f}s "
                  f"total={total_time:.2f}s")

            # [WORKER TASK DETAIL] task > 4s
            if task_time > 4.0 and _per_pipeline_t:
                _ppl_str = " ".join(
                    f"{n}={t:.2f}s" for n, t in _per_pipeline_t.items()
                )
                print(f"[WORKER TASK DETAIL] rank={rank:2d} pid={pid:6d} "
                      f"idx={idx:5d} task={task_time:.2f}s "
                      f"breakdown=[{_ppl_str}]")

                # [WORKER DATA INFO] 数据复杂度快照
                print(f"[WORKER DATA INFO] rank={rank:2d} pid={pid:6d} "
                      f"idx={idx:5d} {_complexity_snapshot}")

                # [LD_TRANSFORMS] 等 pipeline 级 transform 分解
                for _name, _dt in _per_pipeline_t.items():
                    _p = getattr(self, _name, None)
                    if _p is not None and hasattr(_p, "print_timing_summary") \\
                            and _dt > 4.0:
                        _p.print_timing_summary(
                            rank=rank, pid=pid, idx=idx,
                            pipeline_name=_name, top_n=8,
                        )

        return data
"""


# ============================================================================
# Part 3: 数据复杂度快照函数（可选，适配数据结构）
# ============================================================================
def _describe_data_complexity(data, max_items=5):
    """生成数据复杂度快照字符串，用于 [WORKER DATA INFO]。

    通用实现: 遍历 data dict，提取 tensor/ndarray/list 的 shape 信息。
    用户可根据实际数据结构定制。
    """
    parts = []
    if not isinstance(data, dict):
        return f"type={type(data).__name__}"

    # 尝试提取定位信息
    for key in ('clip_name', 'frame_info', 'dataset_name'):
        val = data.get(key)
        if val is not None:
            parts.append(f"{key}={val}")

    # 提取 gt_labels 中的 shape 信息
    gt = data.get('gt_labels')
    if isinstance(gt, dict):
        gt_parts = []
        for k, v in gt.items():
            try:
                if hasattr(v, 'shape'):
                    nz = 0
                    try:
                        import numpy as np
                        if isinstance(v, np.ndarray):
                            nz = int(np.count_nonzero(v))
                        elif isinstance(v, torch.Tensor):
                            nz = int(torch.count_nonzero(v).item())
                    except Exception:
                        pass
                    shape_str = ','.join(str(d) for d in v.shape)
                    nz_str = f",nz={nz}" if nz > 0 else ""
                    gt_parts.append(f"{k}({shape_str}{nz_str})")
                elif isinstance(v, (list, tuple)):
                    gt_parts.append(f"{k}(len={len(v)})")
            except Exception:
                gt_parts.append(f"{k}(?)")
        if gt_parts:
            parts.append(f"gt_labels=[{', '.join(gt_parts[:max_items])}]")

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
