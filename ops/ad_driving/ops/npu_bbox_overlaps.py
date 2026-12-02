# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch
from torch.autograd import Function

import mx_driving._C
import ad_driving._C

# Same materialization limit as the forward C++ op (BBoxOverlaps.cpp) to guard
# the non-aligned backward path against OOM when expanding (B, M, N, 4).
_MAX_EXPAND_ELEMENTS = 1 << 30


def _boxes_to_4k(bboxes1_3d, bboxes2_3d, is_aligned):
    """Convert (B, M, 4) / (B, N, 4) boxes to the (4, K) layout expected by the
    NPU backward op (K = B*M for aligned, B*M*N for non-aligned).

    Mirrors the C++ forward op's internal permute/reshape so that grad_out's
    row-major (B, M[, N]) flattening matches the (4, K) column ordering.
    """
    b = bboxes1_3d.size(0)
    m = bboxes1_3d.size(1)
    n = bboxes2_3d.size(1)

    if is_aligned:
        boxes_a_4k = bboxes1_3d.permute(2, 0, 1).contiguous().reshape(4, -1)
        boxes_b_4k = bboxes2_3d.permute(2, 0, 1).contiguous().reshape(4, -1)
    else:
        expand_elements = b * m * n * 4
        if expand_elements > _MAX_EXPAND_ELEMENTS:
            raise RuntimeError(
                f"npu_bbox_overlaps backward non-aligned path would materialize "
                f"B*M*N*4 = {expand_elements} elements (limit {_MAX_EXPAND_ELEMENTS}), "
                f"which risks OOM. Consider reducing M/N or using aligned mode."
            )
        boxes_a_expand = bboxes1_3d.unsqueeze(2).expand(b, m, n, 4).contiguous()
        boxes_b_expand = bboxes2_3d.unsqueeze(1).expand(b, m, n, 4).contiguous()
        boxes_a_4k = boxes_a_expand.permute(3, 0, 1, 2).contiguous().reshape(4, -1)
        boxes_b_4k = boxes_b_expand.permute(3, 0, 1, 2).contiguous().reshape(4, -1)

    return boxes_a_4k, boxes_b_4k


def _grad_4k_to_boxes(grad_a_4k, grad_b_4k, bboxes1_3d, bboxes2_3d, is_aligned,
                      bboxes1_shape, bboxes2_shape):
    """Inverse of _boxes_to_4k: map (4, K) grads back to the original box shapes."""
    b = bboxes1_3d.size(0)
    m = bboxes1_3d.size(1)
    n = bboxes2_3d.size(1)

    if is_aligned:
        grad_b1 = grad_a_4k.permute(1, 0).reshape(b, m, 4).reshape(bboxes1_shape)
        grad_b2 = grad_b_4k.permute(1, 0).reshape(b, n, 4).reshape(bboxes2_shape)
    else:
        grad_b1_full = grad_a_4k.permute(1, 0).reshape(b, m, n, 4)
        grad_b2_full = grad_b_4k.permute(1, 0).reshape(b, m, n, 4)
        grad_b1 = grad_b1_full.sum(dim=2).reshape(bboxes1_shape)
        grad_b2 = grad_b2_full.sum(dim=1).reshape(bboxes2_shape)

    return grad_b1, grad_b2


def _bbox_overlaps_differentiable(bboxes1, bboxes2, mode_flag, is_aligned, eps):
    """Pure-PyTorch differentiable implementation of bbox_overlaps for backward pass.

    mode_flag: 0=iou, 1=iof, 2=giou
    """
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])

    if is_aligned:
        lt = torch.max(bboxes1[..., :2], bboxes2[..., :2])
        rb = torch.min(bboxes1[..., 2:], bboxes2[..., 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[..., 0] * wh[..., 1]

        if mode_flag == 1:
            union = area1
        else:
            union = area1 + area2 - overlap
    else:
        lt = torch.max(bboxes1[..., :, None, :2], bboxes2[..., None, :, :2])
        rb = torch.min(bboxes1[..., :, None, 2:], bboxes2[..., None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[..., 0] * wh[..., 1]

        if mode_flag == 1:
            union = area1[..., None]
        else:
            union = area1[..., None] + area2[..., None, :] - overlap

    eps_t = union.new_tensor([eps])
    union = torch.max(union, eps_t)
    ious = overlap / union

    if mode_flag != 2:
        return ious

    if is_aligned:
        enclosed_lt = torch.min(bboxes1[..., :2], bboxes2[..., :2])
        enclosed_rb = torch.max(bboxes1[..., 2:], bboxes2[..., 2:])
    else:
        enclosed_lt = torch.min(bboxes1[..., :, None, :2], bboxes2[..., None, :, :2])
        enclosed_rb = torch.max(bboxes1[..., :, None, 2:], bboxes2[..., None, :, 2:])

    enclose_wh = (enclosed_rb - enclosed_lt).clamp(min=0)
    enclose_area = enclose_wh[..., 0] * enclose_wh[..., 1]
    enclose_area = torch.max(enclose_area, eps_t)
    gious = ious - (enclose_area - union) / enclose_area
    return gious


class BboxOverlapsFunction(Function):
    @staticmethod
    def forward(ctx, bboxes1, bboxes2, mode, is_aligned, eps):
        if bboxes1.ndim < 2 or bboxes2.ndim < 2:
            raise ValueError(
                f"Input boxes must be at least 2-D (e.g., (N, 4) or (B, N, 4)), "
                f"but got bboxes1: {bboxes1.ndim}-D, bboxes2: {bboxes2.ndim}-D."
            )
        if bboxes1.size(-1) != 4 and bboxes1.size(0) != 0:
            raise ValueError(f"The last dimension of bboxes1 must be 4, but got {bboxes1.size(-1)}")
        if bboxes2.size(-1) != 4 and bboxes2.size(0) != 0:
            raise ValueError(f"The last dimension of bboxes2 must be 4, but got {bboxes2.size(-1)}")
        if bboxes1.shape[:-2] != bboxes2.shape[:-2]:
            raise ValueError(
                f"Batch dimensions must match! bboxes1: {bboxes1.shape[:-2]}, bboxes2: {bboxes2.shape[:-2]}"
            )

        batch_shape = bboxes1.shape[:-2]
        m = bboxes1.size(-2)
        n = bboxes2.size(-2)

        if is_aligned and (m != n):
            raise ValueError(f"Error! M ({m}) must equal to N ({n}) when is_aligned is True.")

        if m * n == 0:
            if is_aligned:
                return bboxes1.new_empty(batch_shape + (m,))
            return bboxes1.new_empty(batch_shape + (m, n))

        mode_dict = {"iou": 0, "iof": 1, "giou": 2}
        mode_flag = mode_dict.get(mode, 0)

        bboxes1_reshaped = bboxes1.reshape(-1, m, 4)
        bboxes2_reshaped = bboxes2.reshape(-1, n, 4)
        res = mx_driving._C.npu_bbox_overlaps(bboxes1_reshaped, bboxes2_reshaped, mode_flag, is_aligned, eps)

        if is_aligned:
            target_shape = list(batch_shape) + [m]
        else:
            target_shape = list(batch_shape) + [m, n]
        res = res.view(target_shape)

        ctx.save_for_backward(bboxes1, bboxes2)
        ctx.mode_flag = mode_flag
        ctx.is_aligned = is_aligned
        ctx.eps = eps

        return res

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.saved_tensors:
            return None, None, None, None, None

        bboxes1, bboxes2 = ctx.saved_tensors
        mode_flag = ctx.mode_flag
        is_aligned = ctx.is_aligned
        eps = ctx.eps

        need_grad1 = ctx.needs_input_grad[0]
        need_grad2 = ctx.needs_input_grad[1]

        if not (need_grad1 or need_grad2):
            return None, None, None, None, None

        # Flatten arbitrary batch dims to (B, M, 4) / (B, N, 4); the C++ backward op
        # works on the (4, K) layout produced by _boxes_to_4k, and grad_output is
        # flattened the same way the forward op flattens its output.
        batch_shape = bboxes1.shape[:-2]
        m = bboxes1.size(-2)
        n = bboxes2.size(-2)
        b = batch_shape.numel()

        bboxes1_3d = bboxes1.reshape(b, m, 4)
        bboxes2_3d = bboxes2.reshape(b, n, 4)

        boxes_a_4k, boxes_b_4k = _boxes_to_4k(bboxes1_3d, bboxes2_3d, is_aligned)
        grad_out_flat = grad_output.reshape(-1).contiguous()

        grad_a_4k, grad_b_4k = ad_driving._C.npu_bbox_overlaps_backward(
            boxes_a_4k, boxes_b_4k, grad_out_flat, mode_flag, is_aligned, eps
        )

        grad_b1, grad_b2 = _grad_4k_to_boxes(
            grad_a_4k, grad_b_4k, bboxes1_3d, bboxes2_3d, is_aligned,
            bboxes1.shape, bboxes2.shape
        )

        return grad_b1, grad_b2, None, None, None


def npu_bbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False, eps=1e-6):
    return BboxOverlapsFunction.apply(bboxes1, bboxes2, mode, is_aligned, eps)
