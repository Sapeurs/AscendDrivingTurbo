# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""diff_giou_rotation 功能/精度/反向 + 性能 一体化测试（原 test_/bench_ 两文件已合并）。

运行（目标机，需已编好算子包）::

    cd AscendDrivingTurbo/ops/tests/torch

    python test_diff_giou_rotation.py                     # 精度 + 性能（默认）
    python test_diff_giou_rotation.py --no-perf           # 只跑精度
    python test_diff_giou_rotation.py --bench-only        # 只跑性能（打印对比表）
    python test_diff_giou_rotation.py --profile           # 追加 profiler（host 派发 / kernel 耗时）
    python test_diff_giou_rotation.py -k backward -v      # 透传给 unittest

    python -m pytest test_diff_giou_rotation.py -v        # pytest 亦可

可调项（环境变量，CLI 会同步设置）::

    DGR_PERF_WARMUP / DGR_PERF_ITERS / DGR_SPEEDUP_MIN   性能预热、采样次数、加速比门限
    DGR_PROFILE=1                                        启用 profiler 用例
    DGR_PROF_OUT                                          profiler 输出目录（默认 ./dgr_prof_out）
    DGR_GOLDEN_DIR                                        golden 参考实现目录（可选）

口径：精度见 docs/03_精度测试方案.md，性能见 docs/04_性能测试方案.md。
"""

import argparse
import csv
import glob
import importlib
import importlib.util
import math
import os
import statistics
import sys
import time
import unittest
from pathlib import Path

import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops.diff_giou_rotation import diff_giou_rotation, rotated_iou_loss
from ad_driving.ops.diff_giou_rotation_eager import diff_giou_rotation_eager

# ============================================================================
# 精度门限与用例矩阵
# ============================================================================
# FP32 逐元素门限（详见 docs/03_精度测试方案.md §3）
ATOL = 1e-4
RTOL = 1e-4
# 退化用例（面积≈0 / union≈eps）单独门限
DEGENERATE_ATOL = 1e-3
DEGENERATE_RTOL = 1e-3

SHAPE_CASES = [
    (1, 7),
    (17, 7),
    (116, 7),      # profiling 实证 N
    (522, 7),      # profiling 实证 N
    (1024, 7),     # mx_driving 约束上限
    (1153, 7),     # 非 8 对齐尾 tile
]

BATCH_CASES = [
    (1, 116, 7),
    (2, 116, 7),
    (8, 64, 7),
]

# ============================================================================
# 性能口径（docs/04_性能测试方案.md）
# ============================================================================
PERF_M_LIST = (116, 522)                 # profiling 实证的两档 N
PERF_MODE = "3D"
PERF_SEGMENT_CALLS = 8                   # 每段调用次数（profiling 口径）
PERF_WARMUP = int(os.environ.get("DGR_PERF_WARMUP", "5"))
PERF_ITERS = int(os.environ.get("DGR_PERF_ITERS", "20"))
PERF_SPEEDUP_MIN = float(os.environ.get("DGR_SPEEDUP_MIN", "5.0"))
PERF_PROF_DIR = os.environ.get("DGR_PROF_OUT", "./dgr_prof_out")


def _load_golden():
    """向上寻找 golden/diff_giou_rotation_golden.py（找不到则跳过该子测试）。"""
    override = os.environ.get("DGR_GOLDEN_DIR")
    roots = [Path(override)] if override else []
    here = Path(__file__).resolve()
    for parent in here.parents:
        roots.append(parent / "golden")
    for root in roots:
        path = root / "diff_giou_rotation_golden.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("dgr_golden", str(path))
            module = importlib.util.module_from_spec(spec)
            sys.modules["dgr_golden"] = module
            spec.loader.exec_module(module)
            return module
    return None


GOLDEN = _load_golden()


def make_pred_target(n, seed=0, dtype=torch.float32):
    """构造 pred（x,y,z,l,w,h,yaw）与 target（y,x,z,l,w,h,yaw）随机框对。"""
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 10.0
    wh = 0.5 + torch.rand(n, 2, generator=g) * 4.0
    z = torch.rand(n, 1, generator=g) * 2.0
    h = 0.5 + torch.rand(n, 1, generator=g) * 2.0
    yaw = (torch.rand(n, 1, generator=g) - 0.5) * 2.0 * math.pi
    pred = torch.cat([xy, z, wh, h, yaw], dim=-1)
    target = pred.clone()
    target[:, 0] = pred[:, 1]
    target[:, 1] = pred[:, 0]
    target = target + torch.randn(n, 7, generator=g) * 0.3
    return pred.to(dtype), target.to(dtype)


def degenerate_cases():
    """几何退化用例：完全重叠 / 相离 / 包含 / 相切 / 共线 / 零面积 / 角度边界。"""
    def box(x, y, z, l, w, h, yaw):
        return [x, y, z, l, w, h, yaw]

    def gt(yx_box):
        # 输入按 pred 语义给出 (x,y,...)，转成 target 的 (y,x,...) 布局
        b = list(yx_box)
        b[0], b[1] = yx_box[1], yx_box[0]
        return b

    cases = {}
    base = box(0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0)
    cases["identical"] = (torch.tensor([base]), torch.tensor([gt(base)]))
    cases["disjoint"] = (torch.tensor([base]), torch.tensor([gt(box(100.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0))]))
    cases["contained"] = (torch.tensor([box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0)]),
                          torch.tensor([gt(box(0.0, 0.0, 0.0, 4.0, 4.0, 2.0, 0.0))]))
    cases["tangent_edge"] = (torch.tensor([base]), torch.tensor([gt(box(0.0, 4.0, 0.0, 2.0, 4.0, 1.0, 0.0))]))
    cases["tangent_corner"] = (torch.tensor([base]), torch.tensor([gt(box(2.0, 4.0, 0.0, 2.0, 4.0, 1.0, 0.0))]))
    cases["collinear_edge"] = (torch.tensor([base]), torch.tensor([gt(box(0.0, 0.0, 0.0, 4.0, 4.0, 1.0, 0.0))]))
    cases["zero_area"] = (torch.tensor([box(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0)]),
                          torch.tensor([gt(box(0.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0))]))
    cases["yaw_pi"] = (torch.tensor([box(0.0, 0.0, 0.0, 2.0, 4.0, 1.0, math.pi)]),
                       torch.tensor([gt(box(0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0))]))
    cases["yaw_neg_pi"] = (torch.tensor([box(0.0, 0.0, 0.0, 2.0, 4.0, 1.0, -math.pi)]),
                           torch.tensor([gt(box(0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0))]))
    cases["yaw_quarter"] = (torch.tensor([box(0.0, 0.0, 0.0, 2.0, 2.0, 1.0, math.pi / 4)]),
                            torch.tensor([gt(box(0.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0))]))
    cases["z_disjoint"] = (torch.tensor([box(0.0, 0.0, 10.0, 2.0, 4.0, 1.0, 0.0)]),
                           torch.tensor([gt(base)]))
    return cases


# ============================================================================
# 性能工具
# ============================================================================
def bench_call(fn, synchronize=None, warmup=None, iters=None):
    """返回 wall 延迟统计（微秒）；每次采样前后同步，避免异步排队掩盖 host 成本。"""
    synchronize = synchronize or torch.npu.synchronize
    warmup = PERF_WARMUP if warmup is None else warmup
    iters = PERF_ITERS if iters is None else iters

    for _ in range(warmup):
        fn()
    synchronize()
    samples = []
    for _ in range(iters):
        synchronize()
        t0 = time.perf_counter()
        fn()
        synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    return {
        "median_us": statistics.median(samples),
        "min_us": samples[0],
        "p90_us": samples[min(len(samples) - 1, int(0.9 * len(samples)))],
        "samples": len(samples),
    }


def _resolve_profiler_symbols():
    """跨 torch_npu 版本解析 profiler 符号（部分版本只有 `_ExperimentalConfig`）。"""
    try:
        base = importlib.import_module("torch_npu.profiler")
    except Exception:
        return None
    mods = [base]
    for sub in ("_profiler", "profiler", "experimental_config", "profile"):
        try:
            mods.append(importlib.import_module("torch_npu.profiler." + sub))
        except Exception:
            continue

    def pick(name):
        key = name.replace("_", "").lower()
        for mod in mods:
            for attr in dir(mod):
                if attr.replace("_", "").lower() == key:
                    return getattr(mod, attr)
        return None

    return {
        "profile": pick("profile"),
        "schedule": pick("schedule"),
        "tensorboard_trace_handler": pick("tensorboard_trace_handler"),
        "ProfilerActivity": pick("ProfilerActivity"),
        "ExperimentalConfig": pick("ExperimentalConfig"),
        "AiCMetrics": pick("AiCMetrics"),
        "ProfilerLevel": pick("ProfilerLevel"),
    }


def _build_exp_config(symbols):
    """Level1 + PipeUtilization 才能产出 api_statistic.csv；构造失败则退级。"""
    exp = symbols.get("ExperimentalConfig")
    if exp is None:
        return None
    aic = symbols.get("AiCMetrics")
    level = symbols.get("ProfilerLevel")
    combos = []
    if aic is not None and level is not None:
        combos.append(dict(aic_metrics=aic.PipeUtilization, profiler_level=level.Level1, l2_cache=False))
        combos.append(dict(aic_metrics=aic.PipeUtilization, profiler_level=level.Level1))
    if level is not None:
        combos.append(dict(profiler_level=level.Level1))
    combos.append(dict())
    for kwargs in combos:
        try:
            return exp(**kwargs)
        except Exception:
            continue
    return None


def profile_run(fn, out_dir, iters=3):
    """采集 1 warmup + iters active 步，返回 (api_detail, kernel_avg_us, kernel_rows, kernel_names)。"""
    symbols = _resolve_profiler_symbols()
    if not symbols or symbols.get("profile") is None:
        return None, None, None, []

    os.makedirs(out_dir, exist_ok=True)
    for _ in range(5):
        fn()
    torch.npu.synchronize()

    kwargs = {}
    acts = symbols.get("ProfilerActivity")
    if acts is not None:
        activities = [getattr(acts, name) for name in ("CPU", "NPU") if hasattr(acts, name)]
        if activities:
            kwargs["activities"] = activities
    if symbols.get("schedule"):
        kwargs["schedule"] = symbols["schedule"](wait=0, warmup=1, active=iters, repeat=1)
    if symbols.get("tensorboard_trace_handler"):
        kwargs["on_trace_ready"] = symbols["tensorboard_trace_handler"](out_dir)
    exp_cfg = _build_exp_config(symbols)
    if exp_cfg is not None:
        kwargs["experimental_config"] = exp_cfg

    with symbols["profile"](**kwargs) as prof:
        for _ in range(iters + 1):
            fn()
            prof.step()
    torch.npu.synchronize()
    return parse_profile(out_dir)


def _read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig", errors="ignore") as f:
        return list(csv.DictReader(f))


def _pick(row, candidates):
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            return row[key]
    for key, val in row.items():
        low = key.lower()
        if any(c.lower() in low for c in candidates) and val not in (None, ""):
            return val
    return None


def parse_profile(out_dir):
    """汇总 api_statistic.csv（host 调用）与 kernel_details.csv（device kernel）。"""
    api_detail = {}
    for path in glob.glob(os.path.join(out_dir, "**", "api_statistic.csv"), recursive=True):
        for row in _read_csv_rows(path):
            name = _pick(row, ("OP Name", "API Name", "Name"))
            cnt = _pick(row, ("Count", "Total Count"))
            if not name or cnt is None:
                continue
            try:
                api_detail[str(name)] = api_detail.get(str(name), 0) + int(float(cnt))
            except (TypeError, ValueError):
                continue
        if api_detail:
            break

    kernel_avg, kernel_rows, kernel_names = None, None, []
    for path in glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True):
        durations, names = [], set()
        for row in _read_csv_rows(path):
            dur = _pick(row, ("Duration(us)", "Duration", "Task Duration(us)"))
            name = _pick(row, ("Name", "Kernel Name"))
            if name:
                names.add(str(name))
            if dur is None:
                continue
            try:
                durations.append(float(dur))
            except (TypeError, ValueError):
                continue
        if durations:
            kernel_avg = sum(durations) / len(durations)
            kernel_rows = len(durations)
            kernel_names = sorted(names)
            break
    return api_detail, kernel_avg, kernel_rows, kernel_names


def _print_perf_table(rows):
    print(f"\n{'mode':<5}{'N':>6}{'fused_med(us)':>15}{'fused_min(us)':>15}"
          f"{'eager_med(us)':>15}{'speedup':>10}")
    for row in rows:
        print(f"{row['mode']:<5}{row['n']:>6}{row['fused_med']:>15.1f}{row['fused_min']:>15.1f}"
              f"{row['eager_med']:>15.1f}{row['speedup']:>9.2f}x")


def _wall_rows(modes=(PERF_MODE,)):
    """逐 (mode, N) 采集融合算子与等价参考链的 wall 延迟。"""
    rows = []
    for mode in modes:
        for n in PERF_M_LIST:
            pred, target = make_pred_target(n, seed=n)
            p_npu, t_npu = pred.npu(), target.npu()
            fused = bench_call(lambda: diff_giou_rotation(p_npu, t_npu, mode=mode))
            eager = bench_call(lambda: diff_giou_rotation_eager(p_npu, t_npu, mode=mode))
            rows.append({
                "mode": mode, "n": n,
                "fused_med": fused["median_us"], "fused_min": fused["min_us"],
                "eager_med": eager["median_us"],
                "speedup": eager["median_us"] / fused["median_us"] if fused["median_us"] > 0 else float("inf"),
            })
    return rows


def _segment_wall():
    """一段 = 8 次调用（profiling 口径）的合计 wall。"""
    pairs = []
    for i in range(PERF_SEGMENT_CALLS):
        n = PERF_M_LIST[i % len(PERF_M_LIST)]
        pred, target = make_pred_target(n, seed=1000 + i)
        pairs.append((pred.npu(), target.npu()))     # 搬运在计时区外

    def run_segment():
        for pred, target in pairs:
            diff_giou_rotation(pred, target, mode=PERF_MODE)

    return bench_call(run_segment, warmup=2, iters=max(5, PERF_ITERS // 4))


# ============================================================================
# 精度 / 功能 / 反向
# ============================================================================
class TestDiffGiouRotation(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def check_close(actual, expected, atol, rtol, msg):
        actual_f = actual.to(torch.float32)
        expected_f = expected.to(torch.float32)
        tol = atol + rtol * expected_f.abs()
        diff = (actual_f - expected_f).abs()
        bad = diff > tol
        n_bad = int(bad.sum().item())
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        assert n_bad == 0, (
            f"{msg}: {n_bad}/{diff.numel()} elements exceed tol(atol={atol}, rtol={rtol}); "
            f"max_abs_diff={max_diff:.6e}; nan={bool(torch.isnan(actual_f).any())}"
        )

    # ------------------------------------------------------------ 前向/精度主测
    def test_forward_vs_eager_shapes(self):
        for mode in ("3D", "BEV"):
            for swap in (True, False):
                for shape in SHAPE_CASES:
                    pred, target = make_pred_target(shape[0], seed=shape[0] + int(swap))
                    ref = diff_giou_rotation_eager(pred, target, mode=mode, gt_swap_xy=swap)
                    out = diff_giou_rotation(pred.npu(), target.npu(), mode=mode, gt_swap_xy=swap).cpu()
                    self.assertEqual(list(out.shape), list(ref.shape))
                    self.assertEqual(out.dtype, torch.float32)
                    self.check_close(out, ref, ATOL, RTOL, f"forward mode={mode} swap={swap} shape={shape}")

    def test_forward_vs_eager_batch(self):
        for mode in ("3D", "BEV"):
            for shape in BATCH_CASES:
                pred, target = make_pred_target(shape[0] * shape[1], seed=7)
                pred = pred.reshape(shape)
                target = target.reshape(shape)
                ref = diff_giou_rotation_eager(pred, target, mode=mode)
                out = diff_giou_rotation(pred.npu(), target.npu(), mode=mode).cpu()
                self.assertEqual(list(out.shape), list(ref.shape))
                self.check_close(out, ref, ATOL, RTOL, f"batch mode={mode} shape={shape}")

    def test_degenerate_cases(self):
        for name, (pred, target) in degenerate_cases().items():
            for mode in ("3D", "BEV"):
                ref = diff_giou_rotation_eager(pred, target, mode=mode)
                out = diff_giou_rotation(pred.npu(), target.npu(), mode=mode).cpu()
                self.check_close(out, ref, DEGENERATE_ATOL, DEGENERATE_RTOL, f"degenerate={name} mode={mode}")

    def test_vs_mmcv_golden(self):
        if GOLDEN is None:
            self.skipTest("golden/diff_giou_rotation_golden.py not found (set DGR_GOLDEN_DIR)")
        for mode in ("3D", "BEV"):
            for swap in (True, False):
                pred, target = make_pred_target(256, seed=31)
                ref = GOLDEN.diff_giou_rotation_golden(pred.double(), target.double(), mode=mode,
                                                       gt_swap_xy=swap).float()
                out = diff_giou_rotation(pred.npu(), target.npu(), mode=mode, gt_swap_xy=swap).cpu()
                self.check_close(out, ref, ATOL, RTOL, f"golden mode={mode} swap={swap}")

    def test_eager_matches_golden(self):
        if GOLDEN is None:
            self.skipTest("golden not found")
        pred, target = make_pred_target(128, seed=5)
        for mode in ("3D", "BEV"):
            a = diff_giou_rotation_eager(pred, target, mode=mode)
            b = GOLDEN.diff_giou_rotation_golden(pred.double(), target.double(), mode=mode).float()
            self.check_close(a, b, ATOL, RTOL, f"eager-vs-golden mode={mode}")

    def test_eps_attribute(self):
        pred, target = make_pred_target(64, seed=13)
        for eps in (1e-6, 1e-3):
            ref = diff_giou_rotation_eager(pred, target, mode="3D", eps=eps)
            out = diff_giou_rotation(pred.npu(), target.npu(), mode="3D", eps=eps).cpu()
            self.check_close(out, ref, ATOL, RTOL, f"eps={eps}")

    def test_determinism(self):
        pred, target = make_pred_target(522, seed=17)
        a = diff_giou_rotation(pred.npu(), target.npu(), mode="3D")
        b = diff_giou_rotation(pred.npu(), target.npu(), mode="3D")
        self.assertTrue(torch.equal(a.cpu(), b.cpu()), "kernel output is not deterministic")

    def test_sincos_angle_grid(self):
        """角度网格专项（docs/03 §6）：kernel 中唯一走 vector Sin/Cos 的环节。

        M=2048 覆盖 yaw ∈ [-π, π] 全周期，两框同尺寸同中心（仅角度变化），
        任何偏差都只能来自 sin/cos 实现差异。
        """
        m = 2048
        yaw = torch.linspace(-math.pi, math.pi, m)
        zeros = torch.zeros(m, 2)
        ones = torch.ones(m, 3)
        pred = torch.cat([zeros, torch.zeros(m, 1), ones, yaw.unsqueeze(-1)], dim=-1)
        target = torch.cat([zeros, torch.zeros(m, 1), ones, torch.zeros(m, 1)], dim=-1)
        if GOLDEN is not None:
            ref = GOLDEN.diff_giou_rotation_golden(pred.double(), target.double(), mode="3D").float()
        else:
            ref = diff_giou_rotation_eager(pred, target, mode="3D")
        out = diff_giou_rotation(pred.npu(), target.npu(), mode="3D").cpu()
        diff = (out - ref).abs()
        max_diff = float(diff.max().item())
        argmax = int(diff.argmax().item())
        print(f"[sincos] max|Δ|={max_diff:.3e} @ yaw={yaw[argmax].item():.4f} rad")
        if max_diff > 1e-6:
            print("[sincos][WARN] > 1e-6 目标线，评估是否需要 sin/cos 回退（docs/02 §11）")
        # 硬门限略放宽到 1e-5（giou 对角度误差的放大），1e-6 为目标线
        self.check_close(out, ref, 1e-5, 1e-5, "sincos angle grid")

    def test_empty_tensor(self):
        """M==0 空张量：不下发计算，输出形状正确（tiling totalPairs=0 分支）。"""
        for shape, out_shape in (((0, 7), (0,)), ((2, 0, 7), (2, 0))):
            pred = torch.zeros(*shape)
            out = diff_giou_rotation(pred.npu(), pred.npu(), mode="3D")
            self.assertEqual(tuple(out.shape), out_shape)

    def test_forward_non_contiguous_view(self):
        """现场故障回归（2026-11-30 DN IoU 分支）：slice→reshape 非连续视图直接入核。

        复刻 futr3d_dino_pred_head_mo loss_patch 的张量形态：原始框预测
        [L, K, W>7] → ``[:, :, :7]`` 切片 → ``reshape(-1, 7)`` 合并前两维，
        得到行步长仍为 W 的非连续视图（PyTorch reshape 优先返回视图而非拷贝）。
        门面应自动归一后入核，不再抛 "pred/target must be contiguous"。
        """
        layers, boxes, width = 6, 64, 10
        base, _ = make_pred_target(layers * boxes, seed=99)
        g = torch.Generator().manual_seed(7)
        wide = torch.cat([base.reshape(layers, boxes, 7),
                          torch.randn(layers, boxes, width - 7, generator=g)], dim=-1).npu()
        pred_view = wide[:, :, :7].reshape(-1, 7)
        self.assertFalse(pred_view.is_contiguous(), "前置自检：pred 应为非连续视图")

        g2 = torch.Generator().manual_seed(8)
        target_wide = torch.cat([base.reshape(layers, boxes, 7),
                                 torch.randn(layers, boxes, width - 7, generator=g2)], dim=-1).npu()
        target_view = target_wide[:, :, :7].reshape(-1, 7)  # 双侧非连续，覆盖 C++ 两个检查分支
        self.assertFalse(target_view.is_contiguous(), "前置自检：target 应为非连续视图")

        # .cpu() 会归一化布局，eager 按值计算，与视图布局无关
        cpu_pred = pred_view.cpu()
        cpu_target = target_view.cpu()
        for mode in ("3D", "BEV"):
            ref = diff_giou_rotation_eager(cpu_pred, cpu_target, mode=mode)
            out = diff_giou_rotation(pred_view, target_view, mode=mode).cpu()
            self.assertEqual(list(out.shape), list(ref.shape))
            self.check_close(out, ref, ATOL, RTOL, f"non-contiguous view mode={mode}")

    # ------------------------------------------------------------------- 反向
    def test_backward_vs_eager(self):
        pred, target = make_pred_target(64, seed=21)
        for mode in ("3D", "BEV"):
            p_npu = pred.npu().requires_grad_(True)
            giou = diff_giou_rotation(p_npu, target.npu(), mode=mode)
            grad_out = torch.rand_like(giou.cpu()) * 2.0 - 1.0
            giou.backward(grad_out.npu())
            grad_npu = p_npu.grad.detach().cpu()

            p_cpu = pred.clone().requires_grad_(True)
            giou_ref = diff_giou_rotation_eager(p_cpu, target, mode=mode)
            grad_cpu = torch.autograd.grad(giou_ref, p_cpu, grad_out)[0]

            self.check_close(grad_npu, grad_cpu, 1e-4, 1e-4, f"backward mode={mode}")

    def test_backward_non_contiguous_view(self):
        """非连续视图作为带梯度输入：grad 经视图正确回传到原叶子张量。

        现场同类形态的 backward 侧回归：forward 门面保存的是归一副本，
        梯度应沿视图链路无损回传（引擎处理视图布局），宽维度梯度为 0。
        """
        layers, boxes, width = 2, 64, 10
        base, _ = make_pred_target(layers * boxes, seed=77)
        g = torch.Generator().manual_seed(9)
        wide = torch.cat([base.reshape(layers, boxes, 7),
                          torch.randn(layers, boxes, width - 7, generator=g)],
                         dim=-1).npu().requires_grad_(True)
        pred_view = wide[:, :, :7].reshape(-1, 7)            # 非连续、带梯度
        self.assertFalse(pred_view.is_contiguous(), "前置自检：pred 应为非连续视图")
        _, target = make_pred_target(layers * boxes, seed=78)
        t_npu = target.npu()

        giou = diff_giou_rotation(pred_view, t_npu, mode="3D")
        grad_out = (torch.rand(layers * boxes) * 2 - 1).npu()
        giou.backward(grad_out)

        self.assertIsNotNone(wide.grad, "梯度应回传到原叶子张量")
        p_cpu = base.clone().requires_grad_(True)
        giou_ref = diff_giou_rotation_eager(p_cpu, target, mode="3D")
        ref_grad = torch.autograd.grad(giou_ref, p_cpu, grad_out.cpu())[0].reshape(layers, boxes, 7)
        self.check_close(wide.grad[:, :, :7].cpu(), ref_grad, 1e-4, 1e-4, "backward non-contiguous view")
        self.assertTrue(bool((wide.grad[:, :, 7:] == 0).all()), "框编码之外的宽维度梯度应为 0")

    def test_backward_reduction_loss(self):
        pred, target = make_pred_target(32, seed=23)
        weight = torch.rand(32) + 0.5
        loss = rotated_iou_loss(pred.npu(), target.npu(), weight=weight.npu(), reduction="mean", mode="3D")
        giou = diff_giou_rotation_eager(pred, target, mode="3D")
        ref = ((1.0 - giou) * weight).mean()
        self.check_close(loss.cpu(), ref, ATOL, RTOL, "rotated_iou_loss(mean, weight)")

    # -------------------------------------------------------------- 参数校验
    def test_invalid_arguments(self):
        pred, target = make_pred_target(8, seed=29)
        with self.assertRaises(ValueError):
            diff_giou_rotation(pred.npu(), target.npu(), mode="2D")
        with self.assertRaises(ValueError):
            diff_giou_rotation(pred[:, :6].npu(), target[:, :6].npu())
        with self.assertRaises(TypeError):
            diff_giou_rotation(pred.half().npu(), target.half().npu())
        # eps<=0 会引入除零（docs/01 §3.9.1），包装层提前拦截
        with self.assertRaises(ValueError):
            diff_giou_rotation(pred.npu(), target.npu(), eps=0.0)


# ============================================================================
# 性能
# ============================================================================
class TestDiffGiouRotationPerf(TestCase):
    """wall 延迟 / 相对加速比 / 段耗时（gating）；profiler 派发证据（按需开启）。"""

    def test_perf_wall_and_speedup(self):
        rows = _wall_rows()
        _print_perf_table(rows)
        gate = [r for r in rows if r["n"] == PERF_M_LIST[-1]][0]
        self.assertGreater(
            gate["speedup"], PERF_SPEEDUP_MIN,
            f"N={gate['n']}: fused {gate['fused_med']:.1f}us vs eager {gate['eager_med']:.1f}us "
            f"→ {gate['speedup']:.2f}x，低于门限 {PERF_SPEEDUP_MIN}x（所述基线为语义等价的纯 PyTorch 参考链）")

    def test_perf_segment_8calls(self):
        seg = _segment_wall()
        print(f"[perf] segment({PERF_SEGMENT_CALLS} calls, {PERF_MODE}) median={seg['median_us']:.1f}us "
              f"min={seg['min_us']:.1f}us p90={seg['p90_us']:.1f}us")
        self.assertGreater(seg["median_us"], 0.0)

    @unittest.skipUnless(os.environ.get("DGR_PROFILE") == "1", "设置 DGR_PROFILE=1 或使用 --profile 启用")
    def test_perf_host_dispatch(self):
        """P0 直接证据：每次调用本算子 aclnn launch 恰好 1 次（按 device kernel 行数归一化）。"""
        n = PERF_M_LIST[-1]
        pred, target = make_pred_target(n, seed=n)
        p_npu, t_npu = pred.npu(), target.npu()
        iters = 3
        out_dir = os.path.join(PERF_PROF_DIR, "fused")
        api_detail, kernel_avg, kernel_rows, kernel_names = profile_run(
            lambda: diff_giou_rotation(p_npu, t_npu, mode=PERF_MODE), out_dir, iters=iters)
        if not api_detail:
            self.skipTest("当前 torch_npu 的 profiler 未产出 api_statistic.csv，无法统计 host 派发")

        launch = sum(c for name, c in api_detail.items()
                     if "diffgiourotation" in name.lower() and "workspacesize" not in name.lower())
        workspace = sum(c for name, c in api_detail.items()
                        if "diffgiourotation" in name.lower() and "workspacesize" in name.lower())
        window = float(kernel_rows or iters)
        print(f"[perf] profiler({out_dir}): host 调用合计 {sum(api_detail.values())} 次 / {window:.0f} 次记录调用；"
              f"本算子 launch {launch} 次 + GetWorkspaceSize {workspace} 次；"
              f"kernel 平均 {kernel_avg if kernel_avg is None else round(kernel_avg, 2)}us，"
              f"kernel 种类 {kernel_names}")
        self.assertEqual(launch / window, 1.0, f"每次调用本算子 launch 次数应为 1，实际 {launch / window:.2f}")


# ============================================================================
# CLI：默认跑「精度 + 性能」；--bench-only 只跑性能并打印对比表
# ============================================================================
def _parse_cli(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bench-only", action="store_true", help="只跑性能（不跑 unittest 精度用例）")
    parser.add_argument("--no-perf", action="store_true", help="只跑精度（跳过性能用例）")
    parser.add_argument("--profile", action="store_true", help="启用 profiler 用例（同 DGR_PROFILE=1）")
    parser.add_argument("--iters", type=int, default=None, help="性能采样次数")
    parser.add_argument("--warmup", type=int, default=None, help="性能预热次数")
    parser.add_argument("--m", type=int, default=None, help="--bench-only 时的 N（默认跑 116/522 两档）")
    parser.add_argument("--out", default=None, help="profiler 输出目录")
    return parser.parse_known_args(argv)


def main(argv=None):
    args, rest = _parse_cli(sys.argv[1:] if argv is None else argv)

    # CLI → 环境变量（用例在 import 期读取）
    global PERF_ITERS, PERF_WARMUP, PERF_M_LIST, PERF_PROF_DIR
    if args.iters is not None:
        PERF_ITERS = args.iters
    if args.warmup is not None:
        PERF_WARMUP = args.warmup
    if args.m is not None:
        PERF_M_LIST = (args.m,)
    if args.out is not None:
        PERF_PROF_DIR = args.out
    if args.profile:
        os.environ["DGR_PROFILE"] = "1"

    if args.bench_only:
        print(f"device: {torch.npu.get_device_name(0)}")
        _print_perf_table(_wall_rows())
        seg = _segment_wall()
        print(f"[perf] segment({PERF_SEGMENT_CALLS} calls) median={seg['median_us']:.1f}us "
              f"min={seg['min_us']:.1f}us")
        if args.profile:
            case = TestDiffGiouRotationPerf("test_perf_host_dispatch")
            try:
                case.test_perf_host_dispatch()
            except unittest.SkipTest as exc:
                print(f"[perf] profiler 用例跳过：{exc}")
        return 0

    if args.no_perf:
        # 通过 module 过滤掉性能类
        loader = unittest.TestLoader()
        suite = unittest.TestSuite([loader.loadTestsFromTestCase(TestDiffGiouRotation)])
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        return 0 if result.wasSuccessful() else 1

    sys.argv = [sys.argv[0]] + rest
    run_tests()
    return 0


if __name__ == "__main__":
    sys.exit(main())
