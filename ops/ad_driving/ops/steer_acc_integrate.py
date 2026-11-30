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
"""AdDrivingSteerAccIntegrate：sa_predict_npu 前向融合算子（AscendC 单 kernel）。

该算子把「(steer, acc) 序列 -> 12 段自行车运动学积分 -> waypoints」折叠为一次 NPU 调用，
用于消除原 ``sa_predict_npu`` 每次调用约 400~480 次 aten 派发（host-bound 优化，R2）。

约束
----
* **前向-only**：默认路径输入来自 ``index_select(常量池, argmax(pred))``，对 logits 不可微；
  ``use_gumbel_softmax=True`` 分支仍需梯度，请保留其走 eager，不要用本算子替换。
* **FP32 主线**：算子入口统一 ``to(torch.float32)``，用于消除源模型 ``gt_value`` /
  anchor clusters 带来的 FP64（DOUBLE）输入（R6 红线）。
"""
from typing import Optional, Tuple

import torch

import ad_driving._C


def _as_fp32_contiguous(t: torch.Tensor) -> torch.Tensor:
    """入口统一转 FP32 并保证 contiguous（消除 DOUBLE 输入）。已在 FP32+contiguous 时零拷贝。"""
    if t.dtype != torch.float32:
        t = t.to(torch.float32)
    if not t.is_contiguous():
        t = t.contiguous()
    return t


class SteerAccIntegrateFunction(torch.autograd.Function):
    """前向-only autograd.Function 包装（反向未实现，调用即报错）。"""

    @staticmethod
    def forward(
        ctx,
        steer_acc: torch.Tensor,
        gt_ts: torch.Tensor,
        init_state: torch.Tensor,
        gt_loc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        steer_acc = _as_fp32_contiguous(steer_acc)
        gt_ts = _as_fp32_contiguous(gt_ts)
        init_state = _as_fp32_contiguous(init_state)
        if gt_loc is not None:
            gt_loc = _as_fp32_contiguous(gt_loc)
        return ad_driving._C.npu_steer_acc_integrate(steer_acc, gt_ts, init_state, gt_loc)

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise RuntimeError(
            "SteerAccIntegrate is a forward-only fusion operator. "
            "The differentiable (use_gumbel_softmax=True) branch must stay in eager PyTorch."
        )


def steer_acc_integrate(
    steer_acc: torch.Tensor,
    gt_ts: torch.Tensor,
    init_state: torch.Tensor,
    gt_loc: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合算子主入口（combinded 布局）。

    Args:
        steer_acc: ``[B, seg, 2]``，通道 0 为 steer、通道 1 为 acc。
        gt_ts: ``[B, N]``，时间采样点（源模型为 ``arange(0.1, N*0.1+0.01, 0.1)``）。
        init_state: ``[B, 4]``，``[x, y, heading, v]``。
        gt_loc: 可选 ``[B, N, 2]``；非空时对 ``ts_mask==0`` 的外点做覆盖。

    Returns:
        ``(pred_traj[B, N, 2], v_batch[B, N], ts_mask[B, N])``
    """
    return SteerAccIntegrateFunction.apply(steer_acc, gt_ts, init_state, gt_loc)


def sa_predict(
    steer_pred: torch.Tensor,
    acc_pred: torch.Tensor,
    gt_ts: torch.Tensor,
    init_state: torch.Tensor,
    gt_loc: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """兼容原 ``sa_predict`` 入参形态的便捷封装。

    原调用点分别传入 ``steer_pred [B, seg, 1]`` 与 ``acc_pred [B, seg, 1]``；此处拼接为
    ``[B, seg, 2]`` 后调用融合算子。若调用方本就有合并布局（如 A-2 的 ``clusters_np[:, :, :2]``），
    应直接调用 :func:`steer_acc_integrate` 以避免额外一次 cat 派发。
    """
    steer_acc = torch.cat([steer_pred, acc_pred], dim=-1)
    return steer_acc_integrate(steer_acc, gt_ts, init_state, gt_loc)


__all__ = ["SteerAccIntegrateFunction", "steer_acc_integrate", "sa_predict"]
