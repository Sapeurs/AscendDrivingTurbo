"""几何计算工具：点-线段距离、点-有向包围盒距离。

全部用广播实现，无 Python 循环，保证在 NPU 上是一次图执行。
"""

import torch


def point_to_segment_dist(pts, seg_a, seg_b):
    """点到线段的最短距离。

    Args:
        pts:   [..., 2]
        seg_a: [..., 2] 与 pts 可广播
        seg_b: [..., 2]
    Returns:
        [...,] 距离
    """
    ab = seg_b - seg_a
    ap = pts - seg_a
    denom = (ab * ab).sum(dim=-1).clamp_min(1e-6)
    t = (ap * ab).sum(dim=-1) / denom
    t = t.clamp(0.0, 1.0).unsqueeze(-1)
    proj = seg_a + t * ab
    return (pts - proj).norm(dim=-1)


BIG = 1e4


def point_to_polyline_dist(pts, poly, line_mask=None):
    """点到折线的最短距离（多折线取最小）。

    Args:
        pts:  [B, M, T, 2]
        poly: [B, L, P, 2]
        line_mask: [B, L] bool，False 的折线不参与取最小
                  （真实系统里 padding 的折线是全零，必须排除，否则
                   会给出一条穿过原点的假车道）
    Returns:
        [B, M, T]
    """
    a = poly[:, None, None, :, :-1, :]      # [B,1,1,L,P-1,2]
    b = poly[:, None, None, :, 1:, :]       # [B,1,1,L,P-1,2]
    p = pts[:, :, :, None, None, :]         # [B,M,T,1,1,2]
    dist = point_to_segment_dist(p, a, b)   # [B,M,T,L,P-1]
    dist = dist.amin(dim=-1)                # [B,M,T,L]
    if line_mask is not None:
        dist = torch.where(line_mask[:, None, None, :], dist, torch.full_like(dist, BIG))
    return dist.amin(dim=-1)


def point_to_obb_dist(pts, boxes):
    """点到有向矩形（鸟瞰）的最短距离。

    Args:
        pts:   [B, M, T, 2]
        boxes: [B, N, 5]  (x, y, length, width, yaw)
    Returns:
        [B, M, N, T]
    """
    rel = pts.unsqueeze(2) - boxes[:, None, :, None, :2]   # [B,M,N,T,2]
    cos = torch.cos(boxes[..., 4])[:, None, :, None]       # [B,1,N,1]
    sin = torch.sin(boxes[..., 4])[:, None, :, None]

    rx = rel[..., 0]
    ry = rel[..., 1]
    lx = rx * cos + ry * sin                                # 转到 box 坐标系
    ly = -rx * sin + ry * cos

    hl = (boxes[..., 2] * 0.5)[:, None, :, None]
    hw = (boxes[..., 3] * 0.5)[:, None, :, None]

    dx = (lx.abs() - hl).clamp_min(0.0)
    dy = (ly.abs() - hw).clamp_min(0.0)
    return (dx * dx + dy * dy).sqrt()


def obb_pair_overlap(ca, ya, la, wa, cb, yb, lb, wb):
    """两组有向矩形的重叠深度（分离轴定理），逐帧、两两组合。

    为什么不能再用「点到框距离 < 某个半径」近似自车：
        GT 轨迹（人开）在密集车流里也会被 1.2 m 半径判成碰撞（实测 1%），
        而 GT 只加 1 m 噪声就有 24.5% 被硬否决 —— 惩罚对扰动过敏，
        RL 的组内优势会被硬否决淹没。真正的判据是两个矩形是否相交。

    Args:
        ca: [B,M,T,2] 自车中心；ya: [B,M,T] 航向；la,wa: [B,M,T] 长宽
        cb: [B,N,T,2] 障碍物中心；yb,lb,wb 同形
    Returns:
        [B,M,N,T] 最小重叠长度（>0 表示相交，<0 表示分离，绝对值≈间距）
    """
    ca = ca.unsqueeze(2)                       # [B,M,1,T,2]
    ya = ya.unsqueeze(2)
    la, wa = la.unsqueeze(2), wa.unsqueeze(2)

    cb = cb.unsqueeze(1)                       # [B,1,N,T,2]
    yb = yb.unsqueeze(1)
    lb, wb = lb.unsqueeze(1), wb.unsqueeze(1)

    d = cb - ca                                # [B,M,N,T,2]

    ca_c, ca_s = torch.cos(ya), torch.sin(ya)
    cb_c, cb_s = torch.cos(yb), torch.sin(yb)

    # 两套坐标系各自的横/纵轴
    axes = [
        (ca_c, ca_s), (-ca_s, ca_c),
        (cb_c, cb_s), (-cb_s, cb_c),
    ]
    hal_a_l, hal_a_w = la * 0.5, wa * 0.5
    hal_b_l, hal_b_w = lb * 0.5, wb * 0.5

    overlap = None
    for ax, ay in axes:
        sep = (d[..., 0] * ax + d[..., 1] * ay).abs()
        # 自车在该轴上的投影半径
        ra = (hal_a_l * (ca_c * ax + ca_s * ay).abs()
              + hal_a_w * (-ca_s * ax + ca_c * ay).abs())
        rb = (hal_b_l * (cb_c * ax + cb_s * ay).abs()
              + hal_b_w * (-cb_s * ax + cb_c * ay).abs())
        o = ra + rb - sep                      # [B,M,N,T]
        overlap = o if overlap is None else torch.minimum(overlap, o)
    return overlap


def point_to_obb_seq_dist(pts, boxes):
    """点到逐帧有向矩形的最短距离（障碍物随时间移动）。

    Args:
        pts:   [B, M, T, 2]
        boxes: [B, N, T, 5]  (x, y, length, width, yaw)，每帧一个框
    Returns:
        [B, M, N, T]

    与 point_to_obb_dist 的区别：框的位置逐帧不同。用 t=0 的框铺满 8 秒
    会把「停在路边的车」当成永久障碍，导致真实数据上碰撞惩罚恒为满值。
    """
    rel = pts[:, :, None, :, :] - boxes[:, None, :, :, :2]   # [B,M,N,T,2]
    cos = torch.cos(boxes[..., 4])[:, None, :, :]            # [B,1,N,T]
    sin = torch.sin(boxes[..., 4])[:, None, :, :]

    rx = rel[..., 0]
    ry = rel[..., 1]
    lx = rx * cos + ry * sin
    ly = -rx * sin + ry * cos

    hl = (boxes[..., 2] * 0.5)[:, None, :, :]
    hw = (boxes[..., 3] * 0.5)[:, None, :, :]

    dx = (lx.abs() - hl).clamp_min(0.0)
    dy = (ly.abs() - hw).clamp_min(0.0)
    return (dx * dx + dy * dy).sqrt()
