"""collision_segment 多用例精度 + 性能测试。
 
golden = reward/collision_reward.py 的 Python 回退路径（tests/collision_segment_golden.py 忠实复刻）。
覆盖：随机多 shape/seed、mask 密度、N=2 极小、M=1 GT 路径、无碰撞（prefilter）、全碰撞（latch 全程）。
COLLISION_BIG=1 时额外跑 算子.md 真实 shape（B=2,M=33,T=25,L=50,N=200 等）。
"""
 
import os
import sys
import time
 
import torch
import torch_npu
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ad_driving import collision_segment, collision_segment_lane, collision_segment_occ
 
def deterministic_cumsum(mask, dim):
    # reward.utils.determinism.deterministic_cumsum 的单进程等价：沿 dim 累积，
    # 用于 collision_mask 的 latch（一旦碰撞，其后所有帧 blocked）。
    return torch.cumsum(mask.long(), dim=dim)
 
 
def _point_to_aabb_dist2(px, py, x_min, x_max, y_min, y_max):
    dx = torch.clamp(x_min - px, min=0.0) + torch.clamp(px - x_max, min=0.0)
    dy = torch.clamp(y_min - py, min=0.0) + torch.clamp(py - y_max, min=0.0)
    return dx * dx + dy * dy
 
 
def _segment_intersects_aabb_local_frame(ax_l, ay_l, bx_l, by_l, x_min, x_max, y_min, y_max):
    inside_a = (ax_l >= x_min) & (ax_l <= x_max) & (ay_l >= y_min) & (ay_l <= y_max)
    inside_b = (bx_l >= x_min) & (bx_l <= x_max) & (by_l >= y_min) & (by_l <= y_max)
 
    dx = bx_l - ax_l
    dy = by_l - ay_l
    eps = 1e-12
 
    t_enter = torch.zeros_like(ax_l)
    t_exit = torch.ones_like(ax_l)
 
    non_parallel_x = torch.abs(dx) > eps
    safe_dx = torch.where(non_parallel_x, dx, torch.ones_like(dx))
    tx1 = (x_min - ax_l) / safe_dx
    tx2 = (x_max - ax_l) / safe_dx
    tx_min = torch.minimum(tx1, tx2)
    tx_max = torch.maximum(tx1, tx2)
    t_enter = torch.where(non_parallel_x, torch.maximum(t_enter, tx_min), t_enter)
    t_exit = torch.where(non_parallel_x, torch.minimum(t_exit, tx_max), t_exit)
    x_slab_ok = torch.where(non_parallel_x, torch.ones_like(inside_a), (ax_l >= x_min) & (ax_l <= x_max))
 
    non_parallel_y = torch.abs(dy) > eps
    safe_dy = torch.where(non_parallel_y, dy, torch.ones_like(dy))
    ty1 = (y_min - ay_l) / safe_dy
    ty2 = (y_max - ay_l) / safe_dy
    ty_min = torch.minimum(ty1, ty2)
    ty_max = torch.maximum(ty1, ty2)
    t_enter = torch.where(non_parallel_y, torch.maximum(t_enter, ty_min), t_enter)
    t_exit = torch.where(non_parallel_y, torch.minimum(t_exit, ty_max), t_exit)
    y_slab_ok = torch.where(non_parallel_y, torch.ones_like(inside_a), (ay_l >= y_min) & (ay_l <= y_max))
 
    clipped_hit = x_slab_ok & y_slab_ok & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter <= 1.0)
    return inside_a | inside_b | clipped_hit
 
 
def _box_segment_distance_local_frame(traj, la, lb, hw, static):
    ego_x, ego_y, ego_yaw = traj[:, 0], traj[:, 1], traj[:, 2]
    cos_t = torch.cos(ego_yaw)
    sin_t = torch.sin(ego_yaw)
 
    ax_w, ay_w = static[:, 0], static[:, 1]
    bx_w, by_w = static[:, 2], static[:, 3]
 
    dax, day = ax_w - ego_x, ay_w - ego_y
    dbx, dby = bx_w - ego_x, by_w - ego_y
    ax_l = dax * cos_t + day * sin_t
    ay_l = -dax * sin_t + day * cos_t
    bx_l = dbx * cos_t + dby * sin_t
    by_l = -dbx * sin_t + dby * cos_t
 
    x_min = -lb
    x_max = la
    y_min = -hw
    y_max = hw
 
    seg_dx = bx_l - ax_l
    seg_dy = by_l - ay_l
    intersect = _segment_intersects_aabb_local_frame(ax_l, ay_l, bx_l, by_l, x_min, x_max, y_min, y_max)
 
    d_a2 = _point_to_aabb_dist2(ax_l, ay_l, x_min, x_max, y_min, y_max)
    d_b2 = _point_to_aabb_dist2(bx_l, by_l, x_min, x_max, y_min, y_max)
 
    len2 = seg_dx * seg_dx + seg_dy * seg_dy
    corner_x = torch.stack([x_min, x_min, x_max, x_max], dim=1)
    corner_y = torch.stack([y_min, y_max, y_min, y_max], dim=1)
    ax_l_exp = ax_l.unsqueeze(1)
    ay_l_exp = ay_l.unsqueeze(1)
    seg_dx_exp = seg_dx.unsqueeze(1)
    seg_dy_exp = seg_dy.unsqueeze(1)
    t = ((corner_x - ax_l_exp) * seg_dx_exp + (corner_y - ay_l_exp) * seg_dy_exp) / (len2.unsqueeze(1) + 1e-12)
    t = torch.clamp(t, 0.0, 1.0)
    proj_x = ax_l_exp + t * seg_dx_exp
    proj_y = ay_l_exp + t * seg_dy_exp
    corner_dist2 = (corner_x - proj_x) ** 2 + (corner_y - proj_y) ** 2
 
    min_dist2 = torch.minimum(d_a2, d_b2)
    min_dist2 = torch.minimum(min_dist2, corner_dist2.min(dim=1).values)
    min_dist = torch.sqrt(torch.clamp(min_dist2, min=0.0))
 
    return torch.where(intersect, torch.zeros_like(min_dist), min_dist)
 
 
def cal_ego2_segment_dist(ego_traj_tensor, polyline, mask, zero_compat_m=0.0, chunk_size=262144):
    B = polyline.shape[0]
    L = polyline.shape[1]
    N = polyline.shape[2]
    BM = ego_traj_tensor.shape[0]
    M = BM // B
    T = ego_traj_tensor.shape[2]
    N_minus_1 = N - 1
    INF = float("inf")
    device = ego_traj_tensor.device
    dtype = ego_traj_tensor.dtype
 
    ego_reshaped = ego_traj_tensor.reshape(B, M, 1, T, 5)[:, :, 0]
    ego_traj = ego_reshaped[:, :, :, :3]
    ego_l = ego_reshaped[:, :, :, 3] / 2
    ego_w = ego_reshaped[:, :, :, 4] / 2
 
    v1 = polyline[:, :, :-1, :2]
    v2 = polyline[:, :, 1:, :2]
    segments = torch.cat([v1, v2], dim=-1)
    polyline_valid = polyline[:, :, :-1, 2].bool() & polyline[:, :, 1:, 2].bool()
 
    static_dist = torch.full((B, M, L, T), INF, device=device, dtype=dtype)
    valid_positions = torch.nonzero(mask, as_tuple=True)
 
    if valid_positions[0].shape[0] > 0:
        b_indices, m_indices, l_indices, t_indices = valid_positions
        num_valid = b_indices.shape[0]
        max_per_chunk = num_valid if chunk_size <= 0 or chunk_size >= num_valid else chunk_size
        for chunk_start in range(0, num_valid, max_per_chunk):
            chunk_end = min(chunk_start + max_per_chunk, num_valid)
            c_b = b_indices[chunk_start:chunk_end]
            c_m = m_indices[chunk_start:chunk_end]
            c_l = l_indices[chunk_start:chunk_end]
            c_t = t_indices[chunk_start:chunk_end]
            valid_ego_traj = ego_traj[c_b, c_m, c_t]
            valid_ego_l = ego_l[c_b, c_m, c_t]
            valid_ego_w = ego_w[c_b, c_m, c_t]
            valid_segments = segments[c_b, c_l]
            valid_polyline_valid = polyline_valid[c_b, c_l]
            valid_ego_traj_exp = valid_ego_traj.unsqueeze(1).expand(-1, N_minus_1, -1).reshape(-1, 3)
            valid_ego_l_exp = valid_ego_l.unsqueeze(1).expand(-1, N_minus_1).reshape(-1)
            valid_ego_w_exp = valid_ego_w.unsqueeze(1).expand(-1, N_minus_1).reshape(-1)
            valid_segments_flat = valid_segments.reshape(-1, 4)
            valid_polyline_flat = valid_polyline_valid.reshape(-1)
            ego_x, ego_y = valid_ego_traj_exp[:, 0], valid_ego_traj_exp[:, 1]
            seg_cx = (valid_segments_flat[:, 0] + valid_segments_flat[:, 2]) * 0.5
            seg_cy = (valid_segments_flat[:, 1] + valid_segments_flat[:, 3]) * 0.5
            center_dist = torch.sqrt((ego_x - seg_cx) ** 2 + (ego_y - seg_cy) ** 2)
            seg_lengths = torch.norm(valid_segments_flat[:, 2:4] - valid_segments_flat[:, :2], dim=1)
            need_compute = (center_dist < 10.0) & (seg_lengths >= 0.001) & valid_polyline_flat
            compute_indices = torch.nonzero(need_compute, as_tuple=True)[0]
            distances = torch.full((valid_ego_traj_exp.shape[0],), INF, device=device, dtype=dtype)
            if compute_indices.shape[0] > 0:
                distances[compute_indices] = _box_segment_distance_local_frame(
                    valid_ego_traj_exp[compute_indices],
                    valid_ego_l_exp[compute_indices],
                    valid_ego_l_exp[compute_indices],
                    valid_ego_w_exp[compute_indices],
                    valid_segments_flat[compute_indices],
                )
            distances = distances.reshape(c_b.shape[0], N_minus_1)
            min_distances = distances.min(dim=1).values
            static_dist[c_b, c_m, c_l, c_t] = min_distances
 
    static_dist = static_dist.masked_fill(mask == 0, INF)
    static_dist = torch.clamp(static_dist, min=0.0)
    if zero_compat_m > 0:
        static_dist = torch.clamp(static_dist - float(zero_compat_m), min=0.0)
    collision_mask = static_dist <= 0
    blocked_mask = deterministic_cumsum(collision_mask, dim=-1) > 0
    static_dist = static_dist.masked_fill(blocked_mask, 0.0)
    return static_dist
 
 
def cal_ego2_occsegment_dist(ego_traj_tensor, polyline, mask, chunk_size=262144):
    B = polyline.shape[0]
    L = polyline.shape[1]
    N = polyline.shape[2]
    BM = ego_traj_tensor.shape[0]
    M = BM // B
    T = ego_traj_tensor.shape[2]
    N_minus_1 = N - 1
    INF = float("inf")
    device = ego_traj_tensor.device
    dtype = ego_traj_tensor.dtype
 
    ego_reshaped = ego_traj_tensor.reshape(B, M, 1, T, 5)[:, :, 0]
    ego_traj = ego_reshaped[:, :, :, :3]
    ego_l = ego_reshaped[:, :, :, 3] / 2
    ego_w = ego_reshaped[:, :, :, 4] / 2
 
    v1 = polyline[:, :, :-1, :2]
    v2 = polyline[:, :, 1:, :2]
    segments = torch.cat([v1, v2], dim=-1)
    polyline_valid = polyline[:, :, :-1, 2].bool() & polyline[:, :, 1:, 2].bool()
 
    static_dist = torch.full((B, M, L, T), INF, device=device, dtype=dtype)
    valid_positions = torch.nonzero(mask, as_tuple=True)
 
    if valid_positions[0].shape[0] > 0:
        b_indices, m_indices, l_indices, t_indices = valid_positions
        num_valid = b_indices.shape[0]
        max_per_chunk = num_valid if chunk_size <= 0 or chunk_size >= num_valid else chunk_size
        for chunk_start in range(0, num_valid, max_per_chunk):
            chunk_end = min(chunk_start + max_per_chunk, num_valid)
            c_b = b_indices[chunk_start:chunk_end]
            c_m = m_indices[chunk_start:chunk_end]
            c_l = l_indices[chunk_start:chunk_end]
            c_t = t_indices[chunk_start:chunk_end]
            valid_ego_traj = ego_traj[c_b, c_m, c_t]
            valid_ego_l = ego_l[c_b, c_m, c_t]
            valid_ego_w = ego_w[c_b, c_m, c_t]
            valid_segments = segments[c_b, c_l]
            valid_polyline_valid = polyline_valid[c_b, c_l]
            valid_ego_traj_exp = valid_ego_traj.unsqueeze(1).expand(-1, N_minus_1, -1).reshape(-1, 3)
            valid_ego_l_exp = valid_ego_l.unsqueeze(1).expand(-1, N_minus_1).reshape(-1)
            valid_ego_w_exp = valid_ego_w.unsqueeze(1).expand(-1, N_minus_1).reshape(-1)
            valid_segments_flat = valid_segments.reshape(-1, 4)
            valid_polyline_flat = valid_polyline_valid.reshape(-1)
            ego_x, ego_y = valid_ego_traj_exp[:, 0], valid_ego_traj_exp[:, 1]
            seg_cx = (valid_segments_flat[:, 0] + valid_segments_flat[:, 2]) * 0.5
            seg_cy = (valid_segments_flat[:, 1] + valid_segments_flat[:, 3]) * 0.5
            center_dist = torch.sqrt((ego_x - seg_cx) ** 2 + (ego_y - seg_cy) ** 2)
            seg_lengths = torch.norm(valid_segments_flat[:, 2:4] - valid_segments_flat[:, :2], dim=1)
            need_compute = (center_dist < 10.0) & (seg_lengths >= 0.001) & valid_polyline_flat
            compute_indices = torch.nonzero(need_compute, as_tuple=True)[0]
            distances = torch.full((valid_ego_traj_exp.shape[0],), 10, device=device, dtype=dtype)
            if compute_indices.shape[0] > 0:
                distances[compute_indices] = _box_segment_distance_local_frame(
                    valid_ego_traj_exp[compute_indices],
                    valid_ego_l_exp[compute_indices],
                    valid_ego_l_exp[compute_indices],
                    valid_ego_w_exp[compute_indices],
                    valid_segments_flat[compute_indices],
                )
            distances = distances.reshape(c_b.shape[0], N_minus_1)
            min_distances = distances.min(dim=1).values
            static_dist[c_b, c_m, c_l, c_t] = min_distances
 
    static_dist = static_dist.masked_fill(mask == 0, INF)
    return static_dist
 
# ---------------- 输入构造 ----------------
 
def _rand_inputs(B, M, T, L, N, seed, mask_drop=0.1, ego_near=True, poly_near=True):
    torch.manual_seed(seed)
    BM = B * M
    ego = torch.zeros(BM, 1, T, 5)
    ego[..., 0] = torch.randn(BM, 1, T) * (2.0 if ego_near else 50.0)
    ego[..., 1] = torch.randn(BM, 1, T) * (2.0 if ego_near else 50.0)
    ego[..., 2] = torch.randn(BM, 1, T) * 0.3
    ego[..., 3] = 4.0 + torch.rand(BM, 1, T)
    ego[..., 4] = 2.0 + torch.rand(BM, 1, T)
    poly = torch.zeros(B, L, N, 3)
    poly[..., 0] = torch.randn(B, L, N) * (4.0 if poly_near else 50.0)
    poly[..., 1] = torch.randn(B, L, N) * (4.0 if poly_near else 50.0)
    poly[..., 2] = (torch.rand(B, L, N) > 0.1).float()
    mask = torch.ones(B, M, L, T, dtype=torch.bool)
    if mask_drop > 0:
        mask &= torch.rand(B, M, L, T) >= mask_drop
    return ego.contiguous(), poly.contiguous(), mask.contiguous()
 
 
def _no_collision_inputs(B, M, T, L, N):
    # ego 在原点附近，polyline 远在 x=50 → 全部 center_dist>=10 被 prefilter，best=default
    BM = B * M
    ego = torch.zeros(BM, 1, T, 5)
    ego[..., 0] = torch.randn(BM, 1, T) * 2.0
    ego[..., 1] = torch.randn(BM, 1, T) * 2.0
    ego[..., 2] = 0.0
    ego[..., 3] = 4.0
    ego[..., 4] = 2.0
    poly = torch.zeros(B, L, N, 3)
    poly[..., 0] = 50.0 + torch.randn(B, L, N) * 2.0
    poly[..., 1] = 50.0 + torch.randn(B, L, N) * 2.0
    poly[..., 2] = 1.0
    mask = torch.ones(B, M, L, T, dtype=torch.bool)
    return ego.contiguous(), poly.contiguous(), mask.contiguous()
 
 
def _all_collision_inputs(B, M, T):
    # polyline 穿过 ego 中心(y=0)，每帧碰撞 → 距离 0，lane 全程 latch=0
    N = 6
    L = 1
    BM = B * M
    ego = torch.zeros(BM, 1, T, 5)
    ego[..., 0] = 0.0
    ego[..., 1] = 0.0
    ego[..., 2] = 0.0
    ego[..., 3] = 4.0
    ego[..., 4] = 2.0
    poly = torch.zeros(B, L, N, 3)
    pts = torch.tensor([[-5.0, 0.0, 1.0], [-2.0, 0.0, 1.0], [0.0, 0.0, 1.0],
                        [2.0, 0.0, 1.0], [4.0, 0.0, 1.0], [6.0, 0.0, 1.0]])
    poly[0, 0] = pts
    mask = torch.ones(B, M, L, T, dtype=torch.bool)
    return ego.contiguous(), poly.contiguous(), mask.contiguous()
 
 
# ---------------- 用例表 ----------------
 
def _build_cases():
    cases = [
        # (name, kind, B, M, T, L, N, seed, mask_drop, near)
        ("tiny", "rand", 1, 2, 5, 2, 10, 0, 0.1, True),
        ("tiny-s1", "rand", 1, 2, 5, 2, 10, 1, 0.1, True),
        ("medium", "rand", 2, 8, 10, 5, 30, 0, 0.1, True),
        ("medium-s1", "rand", 2, 8, 10, 5, 30, 1, 0.1, True),
        ("medium-s2", "rand", 2, 8, 10, 5, 30, 2, 0.1, True),
        ("dense-mask", "rand", 2, 8, 10, 5, 30, 0, 0.0, True),    # mask 全 True
        ("sparse-mask", "rand", 2, 8, 10, 5, 30, 0, 0.5, True),   # 50% masked
        ("n2-min", "rand", 1, 1, 3, 1, 2, 0, 0.0, True),          # 单段最小
        ("m1-gtlike", "rand", 2, 1, 10, 5, 20, 0, 0.1, True),     # M=1 类 GT 路径
        ("biggert", "rand", 2, 16, 20, 8, 50, 0, 0.1, True),     # 中大
        ("no-collision", "noc", 1, 2, 5, 2, 10, 0, 0.0, True),   # prefilter→default
        ("all-collision", "all", 2, 3, 5, 1, 6, 0, 0.0, True),   # 全碰撞→latch 全程 0
    ]
    if os.environ.get("COLLISION_BIG", "0").strip().lower() in ("1", "true", "yes", "on"):
        cases += [
            ("REAL-lane", "rand", 2, 33, 25, 50, 200, 0, 0.1, True),
            ("REAL-occ", "rand", 2, 33, 25, 80, 100, 0, 0.1, True),
            ("REAL-gt", "rand", 2, 1, 75, 50, 200, 0, 0.1, True),
        ]
    return cases
 
 
def _make(name, kind, B, M, T, L, N, seed, mask_drop, near):
    if kind == "noc":
        return _no_collision_inputs(B, M, T, L, N)
    if kind == "all":
        return _all_collision_inputs(B, M, T)
    return _rand_inputs(B, M, T, L, N, seed, mask_drop, near, near)
 
 
# ---------------- 比对/计时工具 ----------------
 
def _allclose(a, b):
    return torch.allclose(a, b, rtol=1e-3, atol=1e-3, equal_nan=True)
 
 
def _fdiff(a, b):
    fin = torch.isfinite(b)
    return (a[fin] - b[fin]).abs().max().item() if fin.any() else 0.0
 
 
def _time_npu(fn, warmup=3, rep=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        out = fn()
    torch.npu.synchronize()
    t1 = time.perf_counter()
    return out, (t1 - t0) / rep * 1000.0
 
 
def _time_golden(fn, rep=1):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        out = fn()
    torch.npu.synchronize()
    t1 = time.perf_counter()
    return out, (t1 - t0) / rep * 1000.0
 
 
# ---------------- 主流程 ----------------
 
def main():
    all_ok = True
    n_pass = 0
    n_total = 0
    for case in _build_cases():
        name = case[0]
        B, M, T, L, N = case[2], case[3], case[4], case[5], case[6]
        ego, poly, mask = _make(*case)
        en, pn, mn = ego.npu(), poly.npu(), mask.npu()
        is_big = name.startswith("REAL")
        # 精度
        zc = 0.0
        g_lane = cal_ego2_segment_dist(en, pn, mn, zc).cpu()
        o_lane = collision_segment_lane(en, pn, mn, zc).cpu()
        ok_l = _allclose(o_lane, g_lane)
        g_occ = cal_ego2_occsegment_dist(en, pn, mn).cpu()
        o_occ = collision_segment_occ(en, pn, mn).cpu()
        ok_o = _allclose(o_occ, g_occ)
        ok = ok_l and ok_o
        n_total += 1
        if ok:
            n_pass += 1
        else:
            all_ok = False
        # 性能（小用例跑 perf，大用例只跑 1 次 golden）
        rep = 3 if is_big else 10
        _, np_ms = _time_npu(lambda: collision_segment_lane(en, pn, mn, zc), warmup=2, rep=rep)
        _, g_ms = _time_golden(lambda: cal_ego2_segment_dist(en, pn, mn, zc), rep=1)
        sp = g_ms / np_ms if np_ms > 0 else 0
        tag = "OK " if ok else "FAIL"
        print(f"[{tag}] {name:14s} B={B} M={M} T={T} L={L} N={N} tasks={B*M*L*T:>7d} | "
              f"lane {'PASS' if ok_l else 'FAIL'}(d={_fdiff(o_lane,g_lane):.2e}) "
              f"occ {'PASS' if ok_o else 'FAIL'}(d={_fdiff(o_occ,g_occ):.2e}) | "
              f"golden={g_ms:.1f}ms npu={np_ms:.2f}ms {sp:.1f}x")
    print(f"\n{n_pass}/{n_total} cases passed" + ("  ALL PASS" if all_ok else "  SOME FAILED"))
    return 0 if all_ok else 1
 
 
if __name__ == "__main__":
    raise SystemExit(main())
