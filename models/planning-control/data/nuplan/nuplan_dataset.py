# -*- coding: utf-8 -*-
"""nuPlan mini → 规划控制模型的契约样本（含他车未来真值）。

数据来源（都在 db + gpkg 里，不需要传感器数据）：
    db   ego_pose    10 Hz 自车位姿（x,y,yaw,vx,vy,acc,angular_rate）
         lidar_pc    10 Hz 帧表（按 timestamp 去重，一台车挂 2 条 lidar）
         lidar_box   每帧他车框（x,y,yaw,长宽,vx,vy,confidence）
         track       实例 id → category（vehicle/pedestrian/bicycle）
    gpkg baseline_paths  车道中心线（真正的车道几何）
         lanes_polygons  车道属性（speed_limit_mps）

与 mock / NGSIM 完全同构，额外多一个 agent_future：
    agents       [32,4,10] 他车历史（2s，0.5s 步长）
    agent_future [32,16,2] 他车未来（8s，0.5s 步长）← 碰撞/TTC 逐帧所需
    gt_traj      [16,4]    自车未来 (x,y,sinψ,cosψ)，自车系
    map_lines    [20,8,6]  [x,y,dir,valid,type,speed_limit]
    lane_pts     [20,8,2]
    navi         [8,3]     [x,y,剩余距离]

用法：
    python data/nuplan/nuplan_dataset.py --num_samples 200 --out data/nuplan_samples
    python data/nuplan/nuplan_dataset.py --limit_db 5 --num_samples 20 --out data/_nuplan_probe.pt
"""

import argparse
import glob
import os
import sqlite3
import struct
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))     # models/planning-control
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import get_config  # noqa: E402

DB_DIR = os.path.join(HERE, "raw", "data", "cache", "mini")
MAP_ROOT = os.path.join(HERE, "raw", "maps")
STEP = 5                # 兜底步长（旧代码兼容）；实际按 db 实测帧率推导
HORIZON_M = 90.0        # 与 mock / NGSIM 一致：地图覆盖 x=-10..90
X_MIN, X_MAX = -10.0, 120.0   # nuPlan 城区 8s 内常跑到 100m+，90m 会切掉 1/4 样本
Y_HALF = 30.0           # 他车横向保留范围
AHEAD_M, BEHIND_M = 70.0, 25.0


# --------------------------------------------------------------------------- #
# GeoPackage / WKB
# --------------------------------------------------------------------------- #
def _parse_wkb_linestrings(blob):
    """解析 gpkg 的 geometry blob，返回 LineString 列表（Nx2）。"""
    if not blob or len(blob) < 8 or blob[:2] != b"GP":
        return []
    flags = blob[3]
    env = (flags >> 1) & 0x07
    off = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(env, 0)
    out = []
    try:
        while off + 5 <= len(blob):
            order = blob[off]
            e = "<" if order == 1 else ">"
            gtype = struct.unpack(e + "I", blob[off + 1:off + 5])[0]
            off += 5
            base = gtype % 1000
            if base == 2:                       # LineString
                n = struct.unpack(e + "I", blob[off:off + 4])[0]
                off += 4
                arr = np.frombuffer(blob, dtype=e + "f8", count=2 * n,
                                    offset=off).reshape(n, 2)
                off += 16 * n
                out.append(np.asarray(arr, np.float32))
            elif base == 5:                     # MultiLineString
                nparts = struct.unpack(e + "I", blob[off:off + 4])[0]
                off += 4
                for _ in range(nparts):
                    order2 = blob[off]
                    e2 = "<" if order2 == 1 else ">"
                    off += 5
                    n = struct.unpack(e2 + "I", blob[off:off + 4])[0]
                    off += 4
                    arr = np.frombuffer(blob, dtype=e2 + "f8", count=2 * n,
                                        offset=off).reshape(n, 2)
                    off += 16 * n
                    out.append(np.asarray(arr, np.float32))
            else:
                break
    except (struct.error, ValueError):
        pass
    return out


_MAP_CACHE = {}


def _utm_params(epsg):
    """EPSG:326xx → (zone, north)；327xx 为南半球。"""
    if 32601 <= epsg <= 32660:
        return epsg - 32600, True
    if 32701 <= epsg <= 32760:
        return epsg - 32700, False
    raise ValueError(f"不是 UTM EPSG: {epsg}")


def lonlat_to_utm(lon, lat, zone, northern=True):
    """WGS84 经纬度 → UTM 米（标准前向投影，与 nuPlan 的 projectedCoordSystem 一致）。

    地图几何存的是 4326（经纬度），而 ego_pose 存的是 32611（UTM 米），
    不投影过来两者永远对不上——这是「地图 0 条车道」的根因。
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    lon = np.radians(np.asarray(lon, np.float64))
    lat = np.radians(np.asarray(lat, np.float64))
    lon0 = np.radians((zone - 1) * 6.0 - 180.0 + 3.0)

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    tan_lat = np.tan(lat)
    n = a / np.sqrt(1.0 - e2 * sin_lat ** 2)
    t = tan_lat ** 2
    c = ep2 * cos_lat ** 2
    aa = (lon - lon0) * cos_lat

    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * lat)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * lat)
             - (35 * e2 ** 3 / 3072) * np.sin(6 * lat))

    x = k0 * n * (aa + (1 - t + c) * aa ** 3 / 6
                  + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * aa ** 5 / 120) + 500000.0
    y = k0 * (m + n * tan_lat * (aa ** 2 / 2
                                 + (5 - t + 9 * c + 4 * c ** 2) * aa ** 4 / 24
                                 + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * aa ** 6 / 720))
    if not northern:
        y += 10000000.0
    return x, y


def load_map(area):
    """读某个地图区域的车道中心线 + 限速，进程内缓存（统一到 UTM 米）。"""
    if area in _MAP_CACHE:
        return _MAP_CACHE[area]
    gpkg = None
    base = os.path.join(MAP_ROOT, area)
    for dp, _dn, fn in os.walk(base):
        if "map.gpkg" in fn:
            gpkg = os.path.join(dp, "map.gpkg")
            break
    if gpkg is None:
        print(f"[nuplan] 警告：{area} 找不到 map.gpkg，地图字段置零")
        _MAP_CACHE[area] = ([], {})
        return _MAP_CACHE[area]

    con = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    try:
        # 地图几何是 4326 经纬度，要投影到 map.gpkg meta 里声明的 projectedCoordSystem
        epsg = None
        try:
            for row in con.execute("SELECT * FROM meta"):   # (id, key, value)
                k, v = row[1], row[2]
                if k and "projectedCoordSystem" in str(k):
                    epsg = int(str(v).split(":")[-1])
        except sqlite3.Error:
            pass
        if epsg is None:
            print(f"[nuplan] 警告：{area} 读不到 projectedCoordSystem，跳过地图")
            _MAP_CACHE[area] = ([], {})
            return _MAP_CACHE[area]
        zone, north = _utm_params(epsg)

        speed = {}
        try:
            for lane_fid, sl in con.execute(
                    "SELECT lane_fid, speed_limit_mps FROM lanes_polygons"):
                if sl is not None:
                    speed[int(lane_fid)] = float(sl)
        except sqlite3.Error:
            pass
        lines = []
        for fid, lane_fid, geom in con.execute(
                "SELECT fid, lane_fid, geom FROM baseline_paths").fetchall():
            for arr in _parse_wkb_linestrings(geom):
                if len(arr) >= 2:
                    ex, ny = lonlat_to_utm(arr[:, 0], arr[:, 1], zone, north)
                    lines.append((np.stack([ex, ny], 1).astype(np.float32),
                                  speed.get(int(lane_fid or -1), 15.0)))
    finally:
        con.close()
    print(f"[nuplan] 地图 {area}: 车道中心线 {len(lines)} 条，限速 {len(speed)} 个，"
          f"投影 EPSG:{epsg}（UTM {zone}{'N' if north else 'S'}）")
    _MAP_CACHE[area] = (lines, speed)
    return _MAP_CACHE[area]


# --------------------------------------------------------------------------- #
# db 读取
# --------------------------------------------------------------------------- #
def _yaw_from_quat(qw, qx, qy, qz):
    return float(np.arctan2(2.0 * (qw * qz + qx * qy),
                            1.0 - 2.0 * (qy * qy + qz * qz)))


def load_log(db_path):
    """把一整个 log 读成内存结构：帧序列、自车位姿、他车框。"""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT location, map_version FROM log").fetchone()
        # 地图目录名是 map_version（如 us-nv-las-vegas-strip），
        # location 是简称（如 las_vegas），两者对不上会找不到 gpkg
        area = row[1] if row and row[1] else (row[0] if row else None)

        pose = {}
        for (tok, ts, x, y, qw, qx, qy, qz, vx, vy, ax, wz) in con.execute(
                "SELECT token, timestamp, x, y, qw, qx, qy, qz, vx, vy,"
                " acceleration_x, angular_rate_z FROM ego_pose"):
            pose[tok] = (int(ts), float(x), float(y), _yaw_from_quat(qw, qx, qy, qz),
                         float(vx), float(vy), float(ax), float(wz))

        # lidar_pc 每帧挂 2 条 lidar，按 timestamp 去重
        frames, seen = [], set()
        for tok, ts, ep in con.execute(
                "SELECT token, timestamp, ego_pose_token FROM lidar_pc"
                " ORDER BY timestamp"):
            ts = int(ts)
            if ts in seen or ep not in pose:
                continue
            seen.add(ts)
            frames.append((tok, ts, ep))

        boxes = {}
        for (pc, trk, x, y, l, w, yaw, vx, vy, conf) in con.execute(
                "SELECT lidar_pc_token, track_token, x, y, length, width, yaw,"
                " vx, vy, confidence FROM lidar_box"):
            d = boxes.get(pc)
            if d is None:
                boxes[pc] = d = {}
            d[trk] = (float(x), float(y), float(yaw), float(l or 4.5),
                      float(w or 1.9), float(vx), float(vy), float(conf or 1.0))
    finally:
        con.close()

    ts2idx = {f[1]: i for i, f in enumerate(frames)}
    # 实测帧率：nuPlan lidar_pc 是 20 Hz（Δdt=50 ms）。写死步长会把 8s 窗口
    # 缩成 4s，且 GT 首点只有 v*dt 的一半 —— 这个 bug 曾让所有时域指标失真。
    ts_arr = np.array([f[1] for f in frames], np.int64)
    d = np.diff(ts_arr) * 1e-6
    d = d[(d > 1e-3) & (d < 1.0)]
    dt_frame = float(np.median(d)) if len(d) else 0.05
    return {"area": area, "frames": frames, "pose": pose, "boxes": boxes,
            "ts2idx": ts2idx, "dt_frame": dt_frame}


def _to_local(px, py, x0, y0, yaw0):
    dx, dy = px - x0, py - y0
    c, s = np.cos(yaw0), np.sin(yaw0)
    return dx * c + dy * s, -dx * s + dy * c


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_window(log, idx, cfg):
    """以第 idx 帧为锚点，切 8s 窗口。返回契约 dict 或 None。

    步长按 db 实测帧率推导（nuPlan 的 lidar_pc 是 20 Hz，不是 10 Hz；
    写死 STEP=5 会让 8s 窗口实际只有 4s，GT 首点只有 v*dt 的一半）。
    """
    mc = cfg.model
    frames, pose = log["frames"], log["pose"]
    step = max(1, int(round(mc.traj_dt / log["dt_frame"])))
    need = mc.agent_hist * step + mc.traj_len * step
    if idx - need < 0 or idx + mc.traj_len * step >= len(frames):
        return None

    pc0, ts0, ep0 = frames[idx]
    _ts, x0, y0, yaw0, vx0, vy0, ax0, wz0 = pose[ep0]

    # ---- GT：自车未来 16 帧，转到锚点自车系 ----
    gt = np.zeros((mc.traj_len, 4), np.float32)
    for k in range(1, mc.traj_len + 1):
        ep = frames[idx + k * step][2]
        _, xk, yk, yawk, *_ = pose[ep]
        bx, by = _to_local(xk, yk, x0, y0, yaw0)
        dyaw = _wrap(yawk - yaw0)
        gt[k - 1] = [bx, by, np.sin(dyaw), np.cos(dyaw)]
    # GT 超出地图窗口的样本直接丢弃，避免「地图覆盖不到远端」导致的假性偏移
    if gt[-1, 0] > X_MAX or abs(gt[-1, 1]) > Y_HALF:
        return None

    # ---- ego 状态 ----
    # 实测结论（见 data/nuplan/_dbg_vel.py）：
    #   ego_pose.vx 就是车体前向速度（与位移模长相关 0.9996），vy≈0，不要再去投影；
    #   acceleration_x 与 d(vx)/dt 相关 0.955 → 车体前向加速度；
    #   angular_rate_z 即横摆角速度。
    ego = np.zeros((mc.ego_dim,), np.float32)
    ego[0] = vx0          # 前向速度（车体系，已是标量）
    ego[1] = ax0          # 前向加速度
    ego[2] = wz0          # 横摆角速度
    # ego[3] = steer：db 里没有方向盘角，保持 0

    # ---- 他车：选当前帧在范围内、按距离排序的前 N 个 track ----
    cur = log["boxes"].get(pc0, {})
    cand = []
    for trk, (bx_, by_, yaw_, l, w, vx_, vy_, conf) in cur.items():
        lx, ly = _to_local(bx_, by_, x0, y0, yaw0)
        if not (X_MIN - 10.0 <= lx <= AHEAD_M) or abs(ly) > Y_HALF:
            continue
        cand.append((lx * lx + ly * ly, trk, lx, ly, yaw_, l, w, vx_, vy_, conf))
    cand.sort(key=lambda t: t[0])
    cand = cand[: mc.max_agents]

    agents = np.zeros((mc.max_agents, mc.agent_hist, mc.agent_feat_dim), np.float32)
    boxes = np.zeros((mc.max_agents, 5), np.float32)
    future = np.zeros((mc.max_agents, mc.traj_len, 2), np.float32)
    c, s = np.cos(yaw0), np.sin(yaw0)
    dt = mc.traj_dt

    for i, (_d, trk, lx, ly, yaw_, l, w, vx_, vy_, conf) in enumerate(cand):
        # 历史 4 帧位置（真实框；缺失留 NaN，后面用相邻帧外推补）
        hist = np.full((mc.agent_hist, 2), np.nan, np.float32)
        yaw_hist = np.full(mc.agent_hist, np.nan, np.float32)
        for t in range(mc.agent_hist):
            j = idx - (mc.agent_hist - 1 - t) * step
            b = log["boxes"].get(frames[j][0], {}).get(trk)
            if b is not None:
                hist[t] = _to_local(b[0], b[1], x0, y0, yaw0)
                yaw_hist[t] = _wrap(b[2] - yaw0)

        # 速度：优先用相邻两帧位移（lidar_box 的 vx,vy 实测不可靠，见 _dbg_vel2.py）
        vx_a, vy_a = None, None
        valid = np.where(~np.isnan(hist[:, 0]))[0]
        if len(valid) >= 2 and valid[-1] - valid[-2] > 0:
            gap = (valid[-1] - valid[-2]) * dt
            vx_a = float((hist[valid[-1], 0] - hist[valid[-2], 0]) / gap)
            vy_a = float((hist[valid[-1], 1] - hist[valid[-2], 1]) / gap)
        if vx_a is None:      # 兜底：db 速度按全局系转到自车系
            vx_a = vx_ * c + vy_ * s
            vy_a = -vx_ * s + vy_ * c
        if len(valid) == 0:
            hist[:] = [lx, ly]

        for t in range(mc.agent_hist):
            if np.isnan(hist[t, 0]):      # 用最近的有效帧 + 测得速度外推
                k = int(np.searchsorted(valid, t))
                near = [v for v in ((valid[k - 1] if k > 0 else None),
                                    (valid[k] if k < len(valid) else None))
                        if v is not None]
                src = min(near, key=lambda v: abs(int(v) - t))
                hist[t] = hist[src] + np.array([vx_a, vy_a], np.float32) * (t - src) * dt
            if np.isnan(yaw_hist[t]):
                yaw_hist[t] = _wrap(yaw_ - yaw0)
            agents[i, t] = [hist[t, 0], hist[t, 1], vx_a, vy_a,
                            yaw_hist[t], l, w, 1.0, 0.0, conf]
        boxes[i] = [lx, ly, l, w, _wrap(yaw_ - yaw0)]

        # 未来 16 帧（真值；缺失时按上面测得的速度匀速外推）
        lastx, lasty = lx, ly
        for k in range(1, mc.traj_len + 1):
            j = idx + k * step
            b = log["boxes"].get(frames[j][0], {}).get(trk) if j < len(frames) else None
            if b is not None:
                fx, fy = _to_local(b[0], b[1], x0, y0, yaw0)
                lastx, lasty = fx, fy
            else:
                fx = lastx + vx_a * dt
                fy = lasty + vy_a * dt
                lastx, lasty = fx, fy
            future[i, k - 1] = [fx, fy]

    agent_mask = np.zeros(mc.max_agents, np.bool_)
    agent_mask[: len(cand)] = True

    # ---- 地图：把锚点附近的 baseline_paths 转到自车系并重采样 ----
    lines = [] if log["area"] is None else load_map(log["area"])[0]
    map_lines = np.zeros((mc.max_map_lines, mc.map_points, mc.map_point_dim), np.float32)
    lane_pts = np.zeros((mc.max_map_lines, mc.map_points, 2), np.float32)
    picked = []
    for arr, speed in lines:
        lx, ly = _to_local(arr[:, 0], arr[:, 1], x0, y0, yaw0)
        pts = np.stack([lx, ly], 1)
        # 先按原始顺序切断大间隙，再裁到窗口内（不排序，避免破坏几何）
        pieces = []
        for p in _split_on_gap(pts):
            q = _orient_forward(p)
            keep = (q[:, 0] > X_MIN) & (q[:, 0] < X_MAX) & (np.abs(q[:, 1]) < Y_HALF)
            if keep.sum() >= 2:
                pieces.append(q[keep])
        if not pieces:
            continue
        seg = max(pieces, key=len)          # 取窗口内最长的一段
        d = np.abs(seg[:, 1]).min()
        if d > 12.0:
            continue
        picked.append((d, seg, speed))
    # 选车道：路由车道必须取「自车实际行进的那条」，否则 route/center 会
    # 系统性偏离（实测按最近 |y| 选，GT 到路由平均 1.9 m）。
    # nuPlan 自己的 route 也是用专家轨迹建的，所以用 GT 选车道是标准做法。
    if picked:
        gt_xy = gt[:, :2]
        closest = min(
            picked, key=lambda t: float(_polyline_dist_np(gt_xy, t[1]).mean())
        )
    else:
        closest = None
    rest = [t for t in picked if t is not closest]

    def _corridor_bins(seg):
        m = (seg[:, 0] >= 0.0) & (seg[:, 0] <= X_MAX) & (np.abs(seg[:, 1]) <= 12.0)
        return set((seg[m, 0] // 10.0).astype(int).tolist())

    covered = _corridor_bins(closest[1]) if closest is not None else set()
    sel_idx = set()
    cap = mc.max_map_lines - (1 if closest is not None else 0)
    order = sorted(range(len(rest)), key=lambda i: -len(_corridor_bins(rest[i][1])))
    for i in order:                          # 第一轮：能补新走廊段的
        if len(sel_idx) >= cap:
            break
        b = _corridor_bins(rest[i][1])
        if b - covered:
            sel_idx.add(i)
            covered |= b
    for i in order:                          # 第二轮：还有空位按覆盖长度补满
        if len(sel_idx) >= cap:
            break
        sel_idx.add(i)
    picked = ([closest] if closest is not None else []) + \
             [rest[i] for i in sorted(sel_idx)]
    picked = picked[: mc.max_map_lines]

    for i, (_d, seg, speed) in enumerate(picked):
        rr = _resample_polyline(seg, mc.map_points)
        if rr is None:
            continue
        for p in range(mc.map_points):
            map_lines[i, p] = [rr[p, 0], rr[p, 1], 0.0, 1.0, 0.0, speed]
            lane_pts[i, p] = [rr[p, 0], rr[p, 1]]
    map_mask = np.zeros(mc.max_map_lines, np.bool_)
    map_mask[: len(picked)] = True

    # ---- navi：沿自车所在车道取 8 个点（弧长等距 + 末端切线延伸）----
    navi = np.zeros((mc.navi_points, mc.navi_dim), np.float32)
    if closest is not None:
        seg = _orient_forward(closest[1])
        ahead = seg[seg[:, 0] > 0.0]
        if len(ahead) < 2:
            ahead = seg
        rr = _resample_polyline(_extrapolate_forward(ahead, X_MAX), mc.navi_points)
        if rr is not None:
            for k in range(mc.navi_points):
                navi[k] = [rr[k, 0], rr[k, 1], float(max(0.0, X_MAX - rr[k, 0]))]
    if not navi.any():
        xs_n = np.linspace(5.0, X_MAX, mc.navi_points)
        for k in range(mc.navi_points):
            navi[k] = [xs_n[k], 0.0, float(X_MAX - xs_n[k])]

    speed_limit = float(closest[2]) if closest is not None else 15.0

    return {
        "agents": torch.from_numpy(agents),
        "agent_mask": torch.from_numpy(agent_mask),
        "agent_future": torch.from_numpy(future),
        "map_lines": torch.from_numpy(map_lines),
        "map_mask": torch.from_numpy(map_mask),
        "navi": torch.from_numpy(navi),
        "ego": torch.from_numpy(ego),
        "gt_traj": torch.from_numpy(gt),
        "agent_boxes": torch.from_numpy(boxes),
        "lane_pts": torch.from_numpy(lane_pts),
        "speed_limit": torch.tensor(speed_limit, dtype=torch.float32),
    }


def _split_on_gap(pts, max_gap=5.0):
    """按间距切断折线：真实地图里同一 lane 的连接点不会突然跳 5 m 以上，
    出现大跳说明是不同几何片段被拼在一起（WKB 里的子路径）。"""
    if len(pts) < 2:
        return []
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cut = np.where(d > max_gap)[0]
    if len(cut) == 0:
        return [pts]
    pieces, start = [], 0
    for c in cut:
        if c + 1 - start >= 2:
            pieces.append(pts[start:c + 1])
        start = c + 1
    if len(pts) - start >= 2:
        pieces.append(pts[start:])
    return pieces


def _resample_polyline(pts, n):
    """按弧长等距重采样，保持原始几何形状。

    这是关键修正：旧实现 `np.argsort(seg[:,0])` + `np.interp` 假设车道沿 x 单调，
    但弯道/路口连接线的 x 不单调，排序后插值会在缺口处拉出穿越空间的假直线
    （实测样本里出现过 y 在 19 m 内跳 13 m），并让 17.7% 的车道退化成水平线。
    弧长重采样直接在真实折线上取点，不依赖单调性。
    """
    if len(pts) < 2:
        return None
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-3:
        return None
    st = np.linspace(0.0, total, n)
    return np.stack([np.interp(st, s, pts[:, 0]),
                     np.interp(st, s, pts[:, 1])], axis=1)


def _orient_forward(pts):
    """让折线朝自车前进方向（+x）。反向车道折线若原样使用，
    navi 会指引到反方向去。"""
    if pts[-1, 0] < pts[0, 0]:
        return pts[::-1]
    return pts


def _extrapolate_forward(pts, x_max):
    """沿末端切线把折线延长到 x_max。

    只用于 navi/route：地图里一条车道被 baseline_paths 拆成 20~40 m 的片段，
    8 s 轨迹常跑到 50~110 m，路由若止步于片段末端，route/center 会惩罚正常前进。
    这里沿真实末端方向直线延伸（不是旧实现那种跨缺口插值）。
    """
    if len(pts) < 2:
        return pts
    d = pts[-1] - pts[-2]
    n_d = np.linalg.norm(d)
    if n_d < 1e-3:
        return pts
    d = d / n_d
    if d[0] <= 0.2:                      # 主方向不是 +x 就不延长（转弯/横向路）
        return pts
    L = float(x_max - pts[-1, 0])
    if L <= 1.0:
        return pts
    n = max(2, int(L / 5.0) + 1)
    ext = pts[-1] + np.outer(np.linspace(0.0, L, n), d)
    return np.vstack([pts, ext[1:]])


def _polyline_dist_np(pts, poly):
    """点到折线的最小距离（numpy 版，用于选车道）。pts [T,2] poly [P,2] -> [T]"""
    a, b = poly[:-1], poly[1:]
    ap = pts[:, None, :] - a[None, :, :]
    ab = (b - a)[None, :, :]
    denom = np.clip((ab * ab).sum(-1), 1e-6, None)
    t = np.clip((ap * ab).sum(-1) / denom, 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab
    return np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(axis=1)


def _n_moving_agents(sample, thresh=5.0):
    """8s 内位移超过 thresh 米的他车数量（判断场景是否真的在动）。"""
    fut = sample["agent_future"]                     # [32,16,2]
    mask = sample["agent_mask"].numpy()
    if mask.sum() == 0:
        return 0
    d = (fut[:, -1, :] - fut[:, 0, :]).norm(dim=-1).numpy()
    return int((d[mask] > thresh).sum())



def prepare_nuplan_samples(db_paths, num_samples=200, per_db=5, seed=0, use_map=True,
                           min_ego_speed=3.0, min_moving_agents=2, stride=0):
    """从若干 db 切窗口。每个 db 取 per_db 个，均摊到不同场景。

    min_ego_speed：只要自车在行驶的帧。nuPlan 的 log 常常头尾都在停车，
    不筛的话切出来的窗口全是静止场景（他车 8s 位移 < 1m），训练没有信息量。

    stride：相邻两个窗口锚点至少隔多少帧。0 = 自动（按 per_db 均摊，
    使候选数为 per_db 的 2 倍）。不给 stride 时早期实现是"随机抽 400 个候选"，
    per_db > 13 就吃不满；现在按网格均匀铺满整条 log，per_db 可以开到上百。
    注意：stride 太小会切出高度重叠的窗口（相邻锚点只差 0.5 s），
    既浪费容量又会让 train/val 几乎一样，建议 >= 20 帧（1 s）。
    """
    cfg = get_config()
    rng = np.random.RandomState(seed)
    samples, used, skipped_static, skipped_near = [], 0, 0, 0
    t0 = time.time()
    for db in db_paths:
        if len(samples) >= num_samples:
            break
        try:
            log = load_log(db)
        except sqlite3.Error as e:
            print(f"[nuplan] 跳过 {os.path.basename(db)}：{e}")
            continue
        frames, pose = log["frames"], log["pose"]
        step = max(1, int(round(cfg.model.traj_dt / log["dt_frame"])))
        need = (cfg.model.agent_hist + cfg.model.traj_len) * step
        lo, hi = need, len(frames) - cfg.model.traj_len * step - 1
        if hi <= lo:
            continue
        if not use_map:
            log["area"] = None

        # 锚点按网格均匀铺满整条 log（随机相位，避免每个 db 都从同一位置开始）
        span = hi - lo
        eff_stride = int(stride) if stride and stride > 0 else max(step, span // max(1, per_db * 2))
        if eff_stride <= 0:
            eff_stride = step
        start = lo + int(rng.randint(0, eff_stride))
        grid = np.arange(start, hi, eff_stride)

        # 再按自车速度筛掉静止帧
        cand_idx = []
        for idx in grid:
            ts, x, y, yaw, vx, vy, _ax, _wz = pose[frames[int(idx)][2]]
            v_body = vx * np.cos(yaw) + vy * np.sin(yaw)
            if abs(v_body) >= min_ego_speed:
                cand_idx.append(int(idx))
        skipped_static += len(grid) - len(cand_idx)

        got = 0
        for idx in cand_idx:
            s = make_window(log, idx, cfg)
            if s is None:
                continue
            if min_moving_agents > 0:
                mv = _n_moving_agents(s, thresh=5.0)
                if mv < min_moving_agents:
                    skipped_near += 1
                    continue
            samples.append(s)
            got += 1
            if got >= per_db or len(samples) >= num_samples:
                break
        used += 1
        print(f"[nuplan] {os.path.basename(db)[:44]:<46} +{got} "
              f"-> {len(samples)}（{time.time() - t0:.0f}s，stride {eff_stride} 帧）")
    print(f"[nuplan] 共 {len(samples)} 样本，来自 {used} 个 db，{time.time() - t0:.0f}s"
          f"（静止跳过 {skipped_static} 个锚点，他车不足跳过 {skipped_near} 个）")
    return samples


def load_cache(cache_path):
    """读缓存：既支持单个 .pt，也支持分片目录（<dir>/part-00.pt …）。

    --shard 写出来的就是目录，早期这里直接 torch.load(path)，
    传目录会抛 PermissionError（Windows）或 IsADirectoryError。
    """
    if os.path.isdir(cache_path):
        parts = sorted(glob.glob(os.path.join(cache_path, "*.pt")))
        if not parts:
            raise FileNotFoundError(f"{cache_path} 下没有 part-*.pt 分片")
        samples = []
        for p in parts:
            samples.extend(torch.load(p, map_location="cpu", weights_only=False))
        return samples
    return torch.load(cache_path, map_location="cpu", weights_only=False)


class NuPlanDataset(Dataset):
    def __init__(self, cache_path):
        self.samples = load_cache(cache_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def get_nuplan_dataloader(cache_path, batch_size=4, shuffle=True, num_workers=0):
    return DataLoader(NuPlanDataset(cache_path), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, drop_last=False)


def print_stats(samples):
    """打印缓存样本的统计，用来判断真实数据是否可用（不是只看 shape 对）。"""
    if not samples:
        print("[stats] 空")
        return
    def np_of(k):
        return torch.stack([s[k] for s in samples]).numpy()

    ag = np_of("agents")
    am = np_of("agent_mask")
    af = np_of("agent_future")
    gt = np_of("gt_traj")
    ml = np_of("map_lines")
    mm = np_of("map_mask")
    ego = np_of("ego")

    n = len(samples)
    print(f"\n[stats] 样本 {n}")
    print(f"  agents       {ag.shape}  mask 均值 {am.mean():.2f} "
          f"(min {am.sum(1).min()} / max {am.sum(1).max()} 个他车)")
    print(f"  agent_future {af.shape}  零值占比 {float((af == 0).mean()):.2%}")
    print(f"  gt_traj      {gt.shape}  终点距离 p50 "
          f"{np.percentile(np.linalg.norm(gt[:, -1, :2], axis=1), 50):.1f} m / "
          f"max {np.linalg.norm(gt[:, -1, :2], axis=1).max():.1f} m")
    print(f"  map_mask     有效车道 均值 {mm.sum(1).mean():.1f} / {mm.shape[1]}"
          f"（0 车道的样本 {int((mm.sum(1) == 0).sum())} 个）")
    print(f"  ego 非零比例 v={float((ego[:, 0] != 0).mean()):.0%} "
          f"a={float((ego[:, 1] != 0).mean()):.0%} "
          f"yaw_rate={float((ego[:, 2] != 0).mean()):.0%}")
    print(f"  speed_limit  p50 {np.percentile(np_of('speed_limit'), 50):.1f} m/s")
    # 关键：GT 是否超出地图范围（x -10..X_MAX）
    over = (gt[:, :, 0] > X_MAX).any(1).mean()
    print(f"  GT 超出地图前界({X_MAX:.0f}m) 的样本占比 {over:.0%}")
    # 他车未来是否真有运动
    move = np.linalg.norm(af[:, :, -1, :] - af[:, :, 0, :], axis=-1)
    n_mv = np.array([(move[i][am[i]] > 5.0).sum() for i in range(n)])
    print(f"  他车 8s 位移 p50 {np.percentile(move[am], 50):.1f} m"
          f"（>1m 的占比 {float((move[am] > 1.0).mean()):.0%}）")
    print(f"  每样本运动他车(>5m) 均值 {n_mv.mean():.1f}，中位数 {np.median(n_mv):.0f}"
          f"，最少 {n_mv.min()}")
    print(f"  ego 速度 p50 {np.percentile(ego[:, 0], 50):.1f} m/s"
          f"（静止样本 {int((np.abs(ego[:, 0]) < 1).sum())} 个）")
    # 时间对齐自检：GT 首点应约等于 v*dt；≈0.5 说明窗口被压缩了一半
    r = (gt[:, 0, 0] / np.maximum(np.abs(ego[:, 0]) * 0.5, 1e-3))
    print(f"  GT 首点/(v*dt) 中位数 {np.median(r):.2f}  ← 应接近 1.0"
          f"（≈0.5 表示步长按错帧率算，窗口被压成一半）")
    print(f"  GT 6s 位移中位数 "
          f"{np.median(gt[:, 11, 0]):.1f} m（8s 末点 {np.median(gt[:, -1, 0]):.1f} m）")


def main():
    ap = argparse.ArgumentParser(description="nuPlan mini -> 契约样本缓存")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "nuplan_samples"),
                    help="输出路径；配合 --shard 时当成目录名（写成 part-XX.pt）")
    ap.add_argument("--num_samples", type=int, default=200)
    ap.add_argument("--per_db", type=int, default=5)
    ap.add_argument("--limit_db", type=int, default=0, help="只用前 N 个 db（调试）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_map", action="store_true")
    ap.add_argument("--min_ego_speed", type=float, default=3.0)
    ap.add_argument("--min_moving_agents", type=int, default=2)
    ap.add_argument("--stride", type=int, default=0,
                    help="相邻窗口锚点的最小帧间隔；0=按 per_db 自动均摊。"
                         "建议 >=20 帧（1s），太小会切出高度重叠的窗口")
    ap.add_argument("--stats", action="store_true", help="只打印已有缓存的统计")
    ap.add_argument("--shard", type=int, default=500,
                    help="每个分片的窗口数；>0 时写成 <out 去掉 .pt>/part-XX.pt，"
                         "用于绕开托管平台的单文件体积限制")
    args = ap.parse_args()

    if args.stats:
        samples = load_cache(args.out)
        if os.path.isdir(args.out):
            print(f"[stats] {args.out}：{len(glob.glob(os.path.join(args.out, '*.pt')))} 个分片")
        print_stats(samples)
        return 0

    dbs = sorted(glob.glob(os.path.join(DB_DIR, "*.db")))
    if args.limit_db:
        dbs = dbs[: args.limit_db]
    if not dbs:
        print(f"[ERR] {DB_DIR} 下没有 db")
        return 1
    print(f"[nuplan] db {len(dbs)} 个")

    samples = prepare_nuplan_samples(dbs, args.num_samples, args.per_db,
                                     args.seed, use_map=not args.no_map,
                                     min_ego_speed=args.min_ego_speed,
                                     min_moving_agents=args.min_moving_agents,
                                     stride=args.stride)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.shard > 0:
        # 分片：目的是过托管平台的单文件体积限制（本仓库远端 10 MiB/文件）。
        # 落成 <out>/part-00.pt …，dataset 侧 load_cache() 认目录。
        out_dir = args.out if not args.out.endswith(".pt") else args.out[:-3]
        os.makedirs(out_dir, exist_ok=True)
        for old in glob.glob(os.path.join(out_dir, "part-*.pt")):
            os.remove(old)
        for i in range(0, len(samples), args.shard):
            part = samples[i:i + args.shard]
            p = os.path.join(out_dir, f"part-{i // args.shard:02d}.pt")
            torch.save(part, p)
            print(f"[nuplan] shard {p}  {len(part)} 窗口  "
                  f"{os.path.getsize(p) / 2 ** 20:.2f} MiB")
        print(f"[nuplan] saved {len(samples)} -> {out_dir}/ （{args.shard} 窗口/片）")
    else:
        torch.save(samples, args.out)
        print(f"[nuplan] saved {len(samples)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
