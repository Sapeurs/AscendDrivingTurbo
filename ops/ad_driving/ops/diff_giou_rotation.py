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
"""diff_giou_rotation 融合算子 Python 接口。

语义（与 ``models/losses/rotate_iou_loss.py`` 完全一致）::

    giou = diff_giou_rotation(pred, target, mode)   # [N] / [B, N]
    loss = 1 - giou                                 # 由 rotated_iou_loss 负责

- ``pred``  : ``(..., 7)`` FP32，布局 ``x, y, z, l, w, h, yaw``
- ``target``: ``(..., 7)`` FP32，布局 ``y, x, z, l, w, h, yaw``（``gt_swap_xy=False`` 时视为 ``x, y, ...``）
- ``mode``  : ``'3D'``（默认）/ ``'BEV'``
- 连续性    ：非连续输入（slice/reshape 产生的视图）在门面自动 ``.contiguous()``
  归一后入核；已连续输入零拷贝直通。C++ 门面保留连续性契约作为直调防线。


融合策略：前向走 AscendC 融合核（1 次 aclnn 调用），反向复用 eager 实现重算梯度
（``docs/01_需求分析.md`` §6 的"前向融合 + 反向保 eager"双轨）。
"""

import torch

import ad_driving._C
from .diff_giou_rotation_eager import diff_giou_rotation_eager

_MODE_TO_INT = {"3D": 0, "BEV": 1, 0: 0, 1: 1}


class DiffGiouRotationFunction(torch.autograd.Function):
    """旋转框 GIoU（前向融合核 + 反向 eager 重算）。"""

    @staticmethod
    def forward(ctx, pred, target, mode, eps, gt_swap_xy):
        # 门面兜底（2026-11-30 现场故障回归）：模型侧 slice/reshape 常产生非连续视图
        # （如 DN IoU 分支 denormalize_bbox(...)[:, :, :7].reshape(-1, 7) 合并前两维
        # 后行步长仍为原始框宽），而 C++ 门面按契约要求连续输入。此处统一归一后再
        # 入核；已连续时 .contiguous() 为 no-op，不引入额外拷贝。backward 保存归一
        # 副本，eager 重算与梯度回传语义不变。
        #
        # 注意：autograd.Function.forward 在 no_grad 下执行，.contiguous() 对非连续
        # 视图会新建副本，副本的 requires_grad 恒为 False；而对已连续张量它返回 self，
        # requires_grad 得以保留。因此在归一之后再判断 requires_grad 会漏掉非连续
        # 视图输入，导致未执行 save_for_backward，backward 中 ctx.saved_tensors 为空
        # （ValueError: not enough values to unpack）。必须在归一之前用原始入参捕获。
        pred_requires_grad = pred.requires_grad
        target_requires_grad = target.requires_grad

        pred = pred.contiguous()
        target = target.contiguous()
        giou = ad_driving._C.npu_diff_giou_rotation(pred, target, mode, eps, gt_swap_xy)
        if pred_requires_grad or target_requires_grad:
            ctx.save_for_backward(pred, target)
            ctx.mode_int = mode
            ctx.eps = eps
            ctx.gt_swap_xy = gt_swap_xy
            ctx.pred_requires_grad = pred_requires_grad
            ctx.target_requires_grad = target_requires_grad
        return giou

    @staticmethod
    def backward(ctx, grad_out):
        pred, target = ctx.saved_tensors
        mode = "3D" if ctx.mode_int == 0 else "BEV"
        with torch.enable_grad():
            p = pred.detach().requires_grad_(True)
            t = target.detach().requires_grad_(True)
            giou = diff_giou_rotation_eager(p, t, mode=mode, eps=ctx.eps, gt_swap_xy=bool(ctx.gt_swap_xy))
            grads = torch.autograd.grad(giou, (p, t), grad_outputs=grad_out, allow_unused=True)
        grad_pred = grads[0] if ctx.pred_requires_grad else None
        grad_target = grads[1] if ctx.target_requires_grad else None
        return grad_pred, grad_target, None, None, None


def diff_giou_rotation(pred: torch.Tensor, target: torch.Tensor, mode: str = "3D", eps: float = 1e-6,
                       gt_swap_xy: bool = True) -> torch.Tensor:
    """旋转框 GIoU，返回 ``(...,)``（去掉最后一维）。"""
    if pred.shape != target.shape:
        raise ValueError(f"pred/target shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if pred.shape[-1] != 7:
        raise ValueError(f"last dim must be 7, got {pred.shape[-1]}")
    if pred.dtype != torch.float32 or target.dtype != torch.float32:
        raise TypeError(f"only float32 is supported, got {pred.dtype} / {target.dtype}")
    if not float(eps) > 0.0:
        raise ValueError(f"eps must be > 0 to avoid divide-by-zero, got {eps}")
    try:
        mode_int = _MODE_TO_INT[mode]
    except KeyError as exc:
        raise ValueError(f"mode must be '3D' or 'BEV', got {mode}") from exc
    return DiffGiouRotationFunction.apply(pred, target, mode_int, float(eps), int(bool(gt_swap_xy)))


def rotated_iou_loss(pred: torch.Tensor, target: torch.Tensor, weight=None, reduction: str = "none",
                     avg_factor=None, mode: str = "3D", eps: float = 1e-6, gt_swap_xy: bool = True,
                     loss_weight: float = 1.0) -> torch.Tensor:
    """``RotatedIoULoss`` 的等价包装：``loss = 1 - giou``，weight/reduction 语义与 mmcv 一致。"""
    if pred.shape[-1] != 7 or target.shape[-1] != 7:
        raise ValueError("pred/target last dim must be 7")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unsupported reduction: {reduction}")

    loss = 1.0 - diff_giou_rotation(pred, target, mode=mode, eps=eps, gt_swap_xy=gt_swap_xy)
    loss = loss * loss_weight

    if weight is not None:
        if weight.dim() > 1:
            if weight.shape != pred.shape:
                raise ValueError(f"weight shape {tuple(weight.shape)} must equal pred shape {tuple(pred.shape)}")
            weight = weight.mean(-1)
        loss = loss * weight

    if avg_factor is None:
        if reduction == "none":
            return loss
        if reduction == "mean":
            return loss.mean()
        return loss.sum()
    if reduction == "mean":
        return loss.sum() / (avg_factor + torch.finfo(torch.float32).eps)
    if reduction == "none":
        return loss
    raise ValueError('avg_factor can not be used with reduction="sum"')
