# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the BSD 3-Clause License.
"""AdDrivingSteerAccIntegrate 精度测试（NPU vs 高精度 CPU Golden）。

依据 ``ops-precision-standard`` 浮点计算类标准（FP32 混合容差）：
  |actual - golden| <= atol + rtol * |golden|
  rtol = 2^-10, atol = 2^-16, matched_ratio >= 0.99, max_abs_error <= 1e-2.

Golden 为 FP64 CPU 参考实现，逐行等价于 sa_predict_npu 源实现。
"""
import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving

# ---- 精度阈值（ops-precision-standard / float32）----
FP32_RTOL = 2 ** -10       # 9.7656e-4
FP32_ATOL = 2 ** -16       # 1.5259e-5
FP32_MATCHED_RATIO = 0.99
FP32_MAX_ABS_ERROR = 1e-2  # max(1e-2, 32 * 2^-23)

# ---- 源模型常量 ----
_EPS = 1.0e-4
_T_LAST_EPS = 0.1
_L_WHL = 3.1
_SPD_MIN = 0.0
_SPD_MAX = 50.0
_DT = 0.5

# (B, num_step) ; N = num_step * 5
SHAPES = [
    (1, 12),
    (2, 12),
    (4, 12),
    (8, 12),
    (32, 12),
    (4, 8),   # 4s 配置边界
    (4, 16),  # 8s 边界
]


def make_inputs(batch, num_step, dtype, seed=0, init_v_range=(0.0, 20.0)):
    g = torch.Generator(device="cpu").manual_seed(seed)
    seq = num_step * 5
    steer = torch.empty(batch, num_step).uniform_(-0.8, 0.8, generator=g)
    acc = torch.empty(batch, num_step).uniform_(-6.0, 6.0, generator=g)
    steer_acc = torch.stack([steer, acc], dim=-1).to(dtype)

    gt_ts_1d = torch.arange(0.1, num_step * _DT + 0.01, 0.1, dtype=torch.float64)[:seq]
    gt_ts = gt_ts_1d.unsqueeze(0).repeat(batch, 1).to(dtype)

    init_state = torch.zeros(batch, 4, dtype=dtype)
    init_state[:, 3] = torch.empty(batch).uniform_(*init_v_range, generator=g).to(dtype)
    return steer_acc, gt_ts, init_state


def golden_steer_acc_integrate(steer_acc, gt_ts, init_state, gt_loc=None, dtype=torch.float64):
    steer_acc = steer_acc.to(dtype=dtype, device="cpu")
    gt_ts = gt_ts.to(dtype=dtype, device="cpu")
    init_state = init_state.to(dtype=dtype, device="cpu")
    if gt_loc is not None:
        gt_loc = gt_loc.to(dtype=dtype, device="cpu")

    batch, seq = gt_ts.shape
    seg = steer_acc.shape[-2]
    t_list = torch.arange(seg + 1, dtype=dtype) * _DT
    t_list[-1] = t_list[-1] + _T_LAST_EPS

    ts_mask = (gt_ts < t_list[-1]).to(dtype)
    cur_x, cur_y, cur_h, cur_v = init_state[:, 0:1], init_state[:, 1:2], init_state[:, 2:3], init_state[:, 3:4]
    x_batch = torch.zeros([batch, seq], dtype=dtype)
    y_batch = torch.zeros([batch, seq], dtype=dtype)
    v_batch = torch.zeros([batch, seq], dtype=dtype)
    zero_scalar = torch.tensor(0.0, dtype=dtype)

    for seg_id in range(seg):
        now_seg_flag = torch.logical_and(
            torch.gt(gt_ts, t_list[seg_id]), torch.le(gt_ts, t_list[seg_id + 1])).to(dtype)
        seg_ts = (gt_ts - t_list[seg_id]) * now_seg_flag
        a_pair = steer_acc[:, seg_id]
        a_steer, a_accl = a_pair[:, 0:1], a_pair[:, 1:2]
        rau = _EPS + torch.tan(a_steer) / _L_WHL
        abs_rau = torch.abs(rau)
        safe_inv_acc = torch.where(torch.abs(a_accl) < _EPS, zero_scalar, 1.0 / (a_accl + _EPS))

        v_tmp = cur_v + a_accl * seg_ts
        v_new = torch.clip(v_tmp, _SPD_MIN, _SPD_MAX)
        v_loss = v_tmp - v_new
        curve = 0.5 * (v_tmp + cur_v) * seg_ts - 0.5 * (v_loss ** 2) * safe_inv_acc
        d_theta = curve * rau
        s_d = torch.sin(0.5 * d_theta)
        d_dist = torch.where(abs_rau > _EPS, 2.0 / rau * s_d, curve)
        x_n = cur_x + d_dist * torch.cos(0.5 * d_theta + cur_h)
        y_n = cur_y + d_dist * torch.sin(0.5 * d_theta + cur_h)
        x_batch = x_batch + x_n * now_seg_flag
        y_batch = y_batch + y_n * now_seg_flag
        v_batch = v_batch + v_new * now_seg_flag

        v_tmp = cur_v + a_accl * _DT
        v_new = torch.clip(v_tmp, _SPD_MIN, _SPD_MAX)
        v_loss = v_tmp - v_new
        curve = 0.5 * (v_tmp + cur_v) * _DT - 0.5 * (v_loss ** 2) * safe_inv_acc
        d_theta = curve * rau
        s_d = torch.sin(0.5 * d_theta)
        d_dist = torch.where(abs_rau > _EPS, 2.0 / rau * s_d, curve)
        h_old = cur_h
        cur_h = h_old + d_theta
        cur_x = cur_x + d_dist * torch.cos(0.5 * d_theta + h_old)
        cur_y = cur_y + d_dist * torch.sin(0.5 * d_theta + h_old)
        cur_v = v_new

    pred_traj = torch.cat([x_batch.unsqueeze(-1), y_batch.unsqueeze(-1)], dim=-1)
    if gt_loc is not None:
        pred_traj = pred_traj + gt_loc * (1 - ts_mask).reshape([batch, seq, 1])
    return pred_traj, v_batch, ts_mask


class TestSteerAccIntegrate(TestCase):
    seed = 2026

    def setUp(self):
        torch.manual_seed(self.seed)

    def _assert_mixed(self, name, actual, golden):
        a = actual.detach().to(torch.float64).cpu()
        g = golden.detach().to(torch.float64).cpu()
        self.assertEqual(a.shape, g.shape)
        err = (a - g).abs()
        thresh = FP32_ATOL + FP32_RTOL * g.abs()
        matched_ratio = float((err <= thresh).float().mean().item())
        max_abs = float(err.max().item()) if err.numel() > 0 else 0.0
        passed = (matched_ratio >= FP32_MATCHED_RATIO) and (max_abs <= FP32_MAX_ABS_ERROR)
        print(f"[{name}] matched_ratio={matched_ratio:.6f} max_abs_err={max_abs:.3e} "
              f"nan={bool(torch.isnan(a).any())} inf={bool(torch.isinf(a).any())}")
        self.assertTrue(
            passed,
            f"{name}: precision failed. matched_ratio={matched_ratio:.6f} "
            f"(need>={FP32_MATCHED_RATIO}), max_abs_err={max_abs:.3e} (need<={FP32_MAX_ABS_ERROR})")

    def _run_case(self, batch, num_step, dtype=torch.float32, with_gt_loc=False, seed=0):
        steer_acc, gt_ts, init_state = make_inputs(batch, num_step, dtype, seed=seed)
        gt_loc = None
        if with_gt_loc:
            g = torch.Generator(device="cpu").manual_seed(seed + 77)
            gt_loc = torch.empty(batch, num_step * 5, 2).uniform_(-30.0, 30.0, generator=g).to(dtype)

        golden_pred, golden_v, golden_mask = golden_steer_acc_integrate(steer_acc, gt_ts, init_state, gt_loc=gt_loc)

        pred, v, mask = ad_driving.steer_acc_integrate(
            steer_acc.npu(), gt_ts.npu(), init_state.npu(),
            None if gt_loc is None else gt_loc.npu())

        tag = f"B={batch},seg={num_step},dtype={dtype},gt_loc={with_gt_loc}"
        self._assert_mixed("pred_traj " + tag, pred, golden_pred)
        self._assert_mixed("v_batch " + tag, v, golden_v)
        self._assert_mixed("ts_mask " + tag, mask, golden_mask)

    def test_fp32_mainline(self):
        for i, (batch, num_step) in enumerate(SHAPES):
            self._run_case(batch, num_step, torch.float32, with_gt_loc=False, seed=i)

    def test_fp32_with_gt_loc(self):
        self._run_case(4, 12, torch.float32, with_gt_loc=True, seed=100)

    def test_fp64_entry_cast(self):
        # 源模型 gt_value / anchor clusters 为 FP64：算子入口应统一 cast FP32（R6）
        self._run_case(4, 12, torch.float64, with_gt_loc=False, seed=200)

    def test_boundary_values(self):
        # 覆盖 where 分支 / 裁剪饱和 / 段边界
        batch, num_step = 6, 12
        steer_acc, gt_ts, init_state = make_inputs(batch, num_step, torch.float32, seed=300)
        # 行 0：steer=0 -> rau≈eps，走 curve 分支
        steer_acc[0, :, 0] = 0.0
        # 行 1：steer=±0.8 边界
        steer_acc[1, 0::2, 0] = 0.8
        steer_acc[1, 1::2, 0] = -0.8
        # 行 2：acc ≈ 0 -> safe_inv_acc=0 分支
        steer_acc[2, :, 1] = 0.0
        # 行 3：acc 大值 -> 速度裁剪
        steer_acc[3, :, 1] = 6.0
        # 行 4：init 速度 0
        init_state[4, 3] = 0.0
        # 行 5：init 速度上界附近
        init_state[5, 3] = 49.0

        golden = golden_steer_acc_integrate(steer_acc, gt_ts, init_state)
        pred, v, mask = ad_driving.steer_acc_integrate(
            steer_acc.npu(), gt_ts.npu(), init_state.npu())
        self._assert_mixed("pred_traj boundary", pred, golden[0])
        self._assert_mixed("v_batch boundary", v, golden[1])
        self._assert_mixed("ts_mask boundary", mask, golden[2])

    def test_fp64_vs_fp32_expected_delta(self):
        # 登记「旧输入 FP64 vs 新输入 FP32」的预期精度变更（信息性，不强制通过）
        steer_acc64, gt_ts64, init64 = make_inputs(4, 12, torch.float64, seed=400)
        gold64 = golden_steer_acc_integrate(steer_acc64, gt_ts64, init64, dtype=torch.float64)
        gold32 = golden_steer_acc_integrate(steer_acc64.float(), gt_ts64.float(), init64.float(), dtype=torch.float64)
        delta = (gold64[0] - gold32[0]).abs().max().item()
        print(f"[info] FP64-input vs FP32-input golden max delta (pred_traj) = {delta:.3e}")


if __name__ == "__main__":
    run_tests()
