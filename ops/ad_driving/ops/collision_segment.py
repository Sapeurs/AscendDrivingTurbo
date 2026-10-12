import math
 
import torch
import torch.nn.functional as F
 
import ad_driving._C
 
 
def _with_cos_sin(ego_traj):
    """ego_traj [BM,1,T,5] (x/y/yaw/l/w) → [BM,1,T,7] 追加预计算 cos/sin。
 
    把 kernel 内每 task 的 Sin/Cos Vector+V_S 同步提到 plugin 一次性向量化完成
    （scalar.md「减少标量-向量转换」），kernel 直接 GetValue 读 cos/sin。"""
    yaw = ego_traj[..., 2:3]
    cos_t = torch.cos(yaw)
    sin_t = torch.sin(yaw)
    return torch.cat([ego_traj, cos_t, sin_t], dim=-1).contiguous()
 
 
def _to_soa_segment_pack(polyline):
    """polyline [B,L,N,3](x,y,valid) → segPack [B,L,5,N-1](ax,ay,bx,by,valid_and)
 
    SoA（Structure of Arrays）布局：每个字段跨段连续存放，使 kernel 可一次
    DataCopy 载入全段向量，配合 Vector 算子并行处理 N-1 段。
 
    valid_and = valid[s] * valid[s+1]：乘法实现 float AND（1·1=1, 1·0=0），
    kernel 内一次标量比较即可跳过无效段，无需两次 GetValue + AND。
    """
    ax = polyline[..., :-1, 0]                                     # [B,L,N-1]
    ay = polyline[..., :-1, 1]                                     # [B,L,N-1]
    bx = polyline[..., 1:, 0]                                      # [B,L,N-1]
    by = polyline[..., 1:, 1]                                      # [B,L,N-1]
    valid = polyline[..., :-1, 2] * polyline[..., 1:, 2]          # [B,L,N-1] float AND
    seg_count = ax.shape[-1]
    aligned = ((seg_count + 63) // 64) * 64
    if aligned > seg_count:
        pad = aligned - seg_count
        ax = F.pad(ax, (0, pad))
        ay = F.pad(ay, (0, pad))
        bx = F.pad(bx, (0, pad))
        by = F.pad(by, (0, pad))
        valid = F.pad(valid, (0, pad))
    return torch.stack([ax, ay, bx, by, valid], dim=-2).contiguous()  # [B,L,5,aligned]
 
 
class CollisionSegment(torch.autograd.Function):
    @staticmethod
    # pylint: disable=too-many-arguments,huawei-too-many-arguments
    def forward(ctx, ego_traj, polyline, mask, zero_compat_m, default_value, latch_after_zero):
        ego7 = _with_cos_sin(ego_traj)
        seg_pack = _to_soa_segment_pack(polyline)
        return ad_driving._C.npu_collision_segment(
            ego7, seg_pack, mask,
            float(zero_compat_m), float(default_value), bool(latch_after_zero),
        )
 
 
def collision_segment(ego_traj, polyline, mask, zero_compat_m=0.0, default_value=float("inf"),
                      latch_after_zero=False):
    r"""ego box 到 polyline 各段的最小 SAT 距离。
 
    Args:
        ego_traj: [BM, 1, T, 5] float，字段 x/y/yaw/length/width
        polyline: [B, L, N, 3] float，字段 x/y/valid
        mask: [B, M, L, T] bool，False 位置输出 inf
        zero_compat_m: 距离零点偏移（>0 时 best = max(best - zero_compat_m, 0)）
        default_value: 无段命中时的初始距离
        latch_after_zero: True 时碰撞后沿 T 维 latch 为 0
    Returns:
        distance: [B, M, L, T] float
    """
    return CollisionSegment.apply(
        ego_traj, polyline, mask, zero_compat_m, default_value, latch_after_zero,
    )
 
 
def collision_segment_lane(ego_traj, polyline, mask, zero_compat_m=0.0):
    r"""静态车道线碰撞距离（对齐 reward.cal_ego2_segment_dist）：
    default_value=inf, latch_after_zero=True。"""
    return CollisionSegment.apply(
        ego_traj, polyline, mask, float(zero_compat_m), float("inf"), True,
    )
 
 
def collision_segment_occ(ego_traj, polyline, mask):
    r"""OCC 障碍物碰撞距离（对齐 reward.cal_ego2_occsegment_dist）：
    default_value=10.0, latch_after_zero=False, zero_compat_m=0。"""
    return CollisionSegment.apply(
        ego_traj, polyline, mask, 0.0, 10.0, False,
    )