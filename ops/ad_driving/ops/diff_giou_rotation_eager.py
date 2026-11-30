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
"""diff_giou_rotation 的 eager（纯 PyTorch）参考实现。

用途：
1. ``DiffGiouRotationFunction.backward`` 的反向重算（前向融合 + 反向保 eager 双轨）；
2. 与融合 kernel 的逐元素对拍（CPU/NPU 均可）。

与 ``golden/diff_giou_rotation_golden.py`` 语义一致（后者额外含独立的凸多边形裁剪参考）；
改动公式时必须同步两处，并由 ``tests/torch/test_diff_giou_rotation.py`` 的
``test_eager_matches_golden`` 兜底。
"""

import math

import torch

EPSILON = 1e-8
DEFAULT_EPS = 1e-6


def box2corners(box):
    """(B, N, 5) with x, y, w, h, alpha -> (B, N, 4, 2)."""
    x, y, w, h, alpha = box.split([1, 1, 1, 1, 1], dim=-1)
    x4 = box.new_tensor([0.5, -0.5, -0.5, 0.5]) * w
    y4 = box.new_tensor([0.5, 0.5, -0.5, -0.5]) * h
    corners = torch.stack([x4, y4], dim=-1)
    sin = torch.sin(alpha)
    cos = torch.cos(alpha)
    row1 = torch.cat([cos, sin], dim=-1)
    row2 = torch.cat([-sin, cos], dim=-1)
    rot_t = torch.stack([row1, row2], dim=-2)
    b, n = corners.shape[0], corners.shape[1]
    rotated = torch.bmm(corners.reshape(-1, 4, 2), rot_t.reshape(-1, 2, 2)).reshape(b, n, 4, 2)
    return rotated + torch.cat([x, y], dim=-1).unsqueeze(2)


def box_intersection(corners1, corners2):
    line1 = torch.cat([corners1, corners1[:, :, [1, 2, 3, 0], :]], dim=3)
    line2 = torch.cat([corners2, corners2[:, :, [1, 2, 3, 0], :]], dim=3)
    line1_ext = line1.unsqueeze(3)
    line2_ext = line2.unsqueeze(2)
    x1, y1, x2, y2 = line1_ext.split([1, 1, 1, 1], dim=-1)
    x3, y3, x4, y4 = line2_ext.split([1, 1, 1, 1], dim=-1)

    numerator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    num_is_zero = numerator == 0.0
    safe_num = torch.where(num_is_zero, torch.ones_like(numerator), numerator)

    den_t = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    t = torch.where(num_is_zero, torch.full_like(den_t / safe_num, -1.0), den_t / safe_num)
    mask_t = (t > 0) & (t < 1)

    den_u = (x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)
    u = torch.where(num_is_zero, torch.full_like(-den_u / safe_num, -1.0), -den_u / safe_num)
    mask_u = (u > 0) & (u < 1)
    mask = mask_t & mask_u

    t_eps = den_t / (numerator + EPSILON)
    intersections = torch.cat([x1 + t_eps * (x2 - x1), y1 + t_eps * (y2 - y1)], dim=-1) * mask.to(x1.dtype)
    return intersections, mask


def box1_in_box2(corners1, corners2):
    a = corners2[:, :, 0:1, :]
    b = corners2[:, :, 1:2, :]
    d = corners2[:, :, 3:4, :]
    ab = b - a
    am = corners1 - a
    ad = d - a
    ab_ratio = torch.sum(ab * am, dim=-1) / torch.sum(ab * ab, dim=-1)
    ad_ratio = torch.sum(ad * am, dim=-1) / torch.sum(ad * ad, dim=-1)
    return (ab_ratio > -1e-6) & (ab_ratio < 1 + 1e-6) & (ad_ratio > -1e-6) & (ad_ratio < 1 + 1e-6)


def oriented_box_intersection_2d(corners1, corners2):
    """返回 (B, N) 交集面积（等价 mmcv，索引排序不可微、面积路径可微）。"""
    b, n = corners1.shape[0], corners1.shape[1]
    intersections, valid_mask = box_intersection(corners1, corners2)
    c1_in_2 = box1_in_box2(corners1, corners2)
    c2_in_1 = box1_in_box2(corners2, corners1)
    vertices = torch.cat([corners1, corners2, intersections.reshape(b, n, -1, 2)], dim=2)
    mask = torch.cat([c1_in_2, c2_in_1, valid_mask.reshape(b, n, -1)], dim=2)

    num_valid = torch.sum(mask.to(torch.int32), dim=2)
    mask_f = mask.to(vertices.dtype)
    denom = torch.clamp(num_valid, min=1).to(vertices.dtype)
    mean = torch.sum(vertices * mask_f.unsqueeze(-1), dim=2, keepdim=True) / denom.unsqueeze(-1).unsqueeze(-1)
    vn = vertices - mean
    angle = torch.atan2(vn[..., 1], vn[..., 0])
    angle = torch.where(mask, angle, torch.full_like(angle, math.pi * 4.0))
    order = torch.argsort(angle, dim=-1, stable=True)

    zero_slot = torch.zeros_like(vertices[:, :, :1, :])
    vpad = torch.cat([vertices, zero_slot], dim=2)
    k_max = 25  # 24 个排序位 + 1 个闭合位（与 golden / kernel 一致）
    idx = torch.full((b, n, k_max), 24, dtype=torch.long, device=vertices.device)
    for k in range(24):
        idx[:, :, k] = torch.where(num_valid > k, order[:, :, k], idx[:, :, k])
    close_pos = torch.clamp(num_valid, max=24).unsqueeze(-1)
    idx = idx.scatter(-1, close_pos, order[:, :, 0:1])

    idx_ext = idx.unsqueeze(-1).repeat(1, 1, 1, 2)
    selected = torch.gather(vpad, 2, idx_ext)
    total = selected[:, :, 0:-1, 0] * selected[:, :, 1:, 1] - selected[:, :, 0:-1, 1] * selected[:, :, 1:, 0]
    area = torch.abs(torch.sum(total, dim=2)) / 2
    return torch.where(num_valid > 0, area, torch.zeros_like(area))


def _select_2d(box, gt_swap_xy, is_target):
    if is_target and gt_swap_xy:
        return box[..., [1, 0, 3, 4, 6]]
    return box[..., [0, 1, 3, 4, 6]]


def diff_giou_rotation_eager(pred, target, mode="3D", eps=DEFAULT_EPS, gt_swap_xy=True):
    squeeze = pred.dim() == 2
    p = pred.unsqueeze(0) if squeeze else pred
    t = target.unsqueeze(0) if squeeze else target

    p2d = _select_2d(p, gt_swap_xy, is_target=False)
    t2d = _select_2d(t, gt_swap_xy, is_target=True)
    c1 = box2corners(p2d)
    c2 = box2corners(t2d)
    inter = oriented_box_intersection_2d(c1, c2)

    all_x = torch.cat([c1[..., 0], c2[..., 0]], dim=-1)
    all_y = torch.cat([c1[..., 1], c2[..., 1]], dim=-1)
    max_x, min_x = torch.max(all_x, dim=-1).values, torch.min(all_x, dim=-1).values
    max_y, min_y = torch.max(all_y, dim=-1).values, torch.min(all_y, dim=-1).values

    if mode == "BEV":
        union = torch.abs(p2d[..., 2] * p2d[..., 3]) + torch.abs(t2d[..., 2] * t2d[..., 3]) - inter + eps
        iou = inter / union
        closure = (max_x - min_x) * (max_y - min_y) + eps
    elif mode == "3D":
        zmax1 = p[..., 2] + torch.abs(p[..., 5]) * 0.5
        zmin1 = p[..., 2] - torch.abs(p[..., 5]) * 0.5
        zmax2 = t[..., 2] + torch.abs(t[..., 5]) * 0.5
        zmin2 = t[..., 2] - torch.abs(t[..., 5]) * 0.5
        z_overlap = (torch.min(zmax1, zmax2) - torch.max(zmin1, zmin2)).clamp(min=0.0)
        inter3d = inter * z_overlap
        vol1 = torch.abs(p[..., 3] * p[..., 4] * p[..., 5])
        vol2 = torch.abs(t[..., 3] * t[..., 4] * t[..., 5])
        union = vol1 + vol2 - inter3d + eps
        iou = inter3d / union
        closure = (max_x - min_x) * (max_y - min_y) * (torch.max(zmax1, zmax2) - torch.min(zmin1, zmin2)) + eps
    else:
        raise ValueError(f"mode must be '3D' or 'BEV', got {mode}")

    giou = iou - (closure - union) / closure
    return giou.squeeze(0) if squeeze else giou
