"""NGSIM US-101 真实轨迹 -> 规控模型契约数据集。

来源：NGSIM (Next Generation Simulation) US-101 研究段轨迹（10 Hz，2005-06-15，
洛杉矶好莱坞高速，研究段约 640 m，5 主线 + 1 辅助道）。

注意：本仓库使用 Kaggle 镜像 nigelwilliams/ngsim-vehicle-trajectory-data-us-101，
其列序与经典 NGSIM 文档不同，实测按值域推断为：
    0 Vehicle_ID | 1 Frame_ID | 2 Total_Frames | 3 Global_Time(ms)
    4 Local_Y(横向,ft) | 5 Local_X(纵向,ft) | 6 Global_X | 7 Global_Y
    8 v_Vel(ft/s) | 9-11 其他 | 12 v_Acc(ft/s^2) | 13 Lane_ID(1..8)
    14-17 车间距/前车等
若换用官方列序文件，请核对 make_window 使用的索引。

关键取舍（与 mock_dataset.py 契约对齐）：
- 坐标系：自车系。US-101 是直线高速段，直接用 Local_X(沿道路)/Local_Y(横向)
  做相对坐标（x_rel = lx_veh - lx_ego，y_rel = ly_veh - ly_ego），
  不需要 Global(UTM) 航向旋转，物理自洽。
- 单位：英尺/英尺每秒 -> 米/米每秒（x 0.3048）。
- 时域：10 Hz -> 2 Hz（帧间隔 5），历史 4 帧 @0.5s，GT 未来 16 帧 @0.5s = 8s。
- 车辆尺寸：NGSIM 无车辆长度/宽度字段，用常值 4.5m x 1.9m（轿车均值）。
- 航向：由该车最近 0.5s 的 (dx, dy) 差分反算。
- 车道中心线：按 Lane_ID 统计各车道车辆 Local_Y 的均值作为车道中心（US-101 直线段）。

生成流程：
    python data/prepare_ngsim.py --raw <trajectories-0750am-0805am.txt> \
        --out <ngsim_samples.pt> --num_samples 200
输出为一个 list[dict]（每 dict 与 mock_dataset 的 __getitem__ 同构），供
`get_ngsim_dataloader` 加载后喂给 train_mmengine.py / smoke / inference。
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.config import get_config

FT2M = 0.3048
HIST_DT_STEPS = 5          # 0.5 s @ 10 Hz
TRAJ_DT_STEPS = 5          # 0.5 s @ 10 Hz
VEH_LEN, VEH_WID = 4.5, 1.9
SPEED_LIMIT_MPS = 29.0     # US-101 限速 65 mph
HORIZON_M = 90.0           # 地图/navi 覆盖长度（x: -10 .. +90）


def load_ngsim_txt(path: str):
    """流式读 txt，返回 frames: dict[frame_id] -> dict[veh_id] ->
    np.array([local_x, local_y, v_mps, lane_id, acc_mps2])（相对路段起点，单位已转米）。

    列序（实测 18 列，Kaggle 镜像与官方文档的顺序不同，必须按实测写）：
        4=Local_Y(横向)  5=Local_X(纵向)  8=v_length  9=v_Width  10=v_Class
        11=v_Vel(ft/s)  12=v_Acc(ft/s²)  13=Lane_ID  14/15=前/后车  16/17=车头时距
    历史上这里把 8 当成了 v_Vel，导致「车速」实际是车长（同一辆车恒定），
    加速度恒为 0、中速筛选筛成了长车。
    """
    frames = {}
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 11:
                continue
            try:
                veh = int(parts[0])
                frame = int(parts[1])
                ly = float(parts[4]) * FT2M   # Local_Y（横向）
                lx = float(parts[5]) * FT2M   # Local_X（纵向）
                v = float(parts[11]) * FT2M   # v_Vel（ft/s -> m/s）
                lane = int(float(parts[13]))  # Lane_ID
                acc = float(parts[12]) * FT2M  # v_Acc（ft/s² -> m/s²）
            except (ValueError, IndexError):
                continue
            if lane < 1:
                continue
            frame_map = frames.get(frame)
            if frame_map is None:
                frames[frame] = {veh: np.array([lx, ly, v, lane, acc], np.float32)}
            else:
                frame_map[veh] = np.array([lx, ly, v, lane, acc], np.float32)
    return frames


def lane_centers(frames) -> np.ndarray:
    """按 Lane_ID 统计各车道横向均值（车道中心线 y，米）。"""
    ys = {}
    for fm in frames.values():
        for arr in fm.values():
            lane = int(arr[3])
            ys.setdefault(lane, []).append(float(arr[1]))
    if not ys:
        raise ValueError("no lane data")
    ids = sorted(ys)
    centers = np.array([np.mean(ys[i]) for i in ids], np.float32)   # [n_lanes]
    return centers, np.array(ids, np.int32)


def make_window(frames, f0: int, veh: int, cfg, lane_cache=None) -> dict:
    """以 (frame f0, 车辆 veh) 为自车锚点，切一个 8s 窗口 -> 契约 batch dict。

    f0 是 10Hz 帧号；历史/G T 都按 2Hz（±5 帧步）取。
    """
    mc = cfg.model
    fm = frames[f0]
    ego = fm[veh]

    # 自车参考系原点（ego 当前 Local 坐标）
    ex0, ey0 = float(ego[0]), float(ego[1])
    lane_id = int(ego[3])

    # ---- ego 状态 [11]：v, a, yaw_rate, steer, 历史点(预留) ----
    v0 = float(ego[2])
    a0 = float(ego[4])                     # v_Acc 直接可用，不再用速度差（差分会因量化恒 0）
    prev = frames.get(f0 - HIST_DT_STEPS, {}).get(veh)
    # 航向角速度：相邻两个 0.5s 位移方向之差 / 0.5（NGSIM 无方向盘角，只能这样反算）
    yaw_rate0 = 0.0
    prev2 = frames.get(f0 - 2 * HIST_DT_STEPS, {}).get(veh)
    if prev is not None and prev2 is not None:
        h1 = float(np.arctan2(ey0 - prev[1], ex0 - prev[0]))
        h0 = float(np.arctan2(prev[1] - prev2[1], prev[0] - prev2[0]))
        d = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi     # 归一化到 (-pi, pi]
        yaw_rate0 = d / 0.5
    ego = np.zeros((mc.ego_dim,), np.float32)
    ego[0] = v0
    ego[1] = a0
    ego[2] = yaw_rate0
    # ego[3] = 方向盘转角：NGSIM 无该字段，保持 0（真实系统由底盘给）

    # ---- 车道几何（从全段统计，直线段：y 常数，dir=(1,0)）----
    # lane_cache 由 prepare 传入：lane_centers 要扫全段所有帧，逐窗口重算会让
    # 生成耗时从 1 分钟涨到小时级（加 --max_gt_dist 过滤后试错次数暴涨时必现）。
    centers, lane_ids = lane_cache if lane_cache is not None else lane_centers(frames)
    # 车道编号 -> 中心 y
    lane2y = {int(l): float(c) for l, c in zip(lane_ids, centers)}
    # 当前车道中心 y（navi 基准线）
    lane_center_y = lane2y.get(lane_id, 0.0)

    n_line = len(lane_ids)
    map_lines = np.zeros((mc.max_map_lines, mc.map_points, mc.map_point_dim), np.float32)
    lane_pts = np.zeros((mc.max_map_lines, mc.map_points, 2), np.float32)
    x_pts = np.linspace(-10.0, HORIZON_M, mc.map_points)
    for i, lid in enumerate(lane_ids):
        cy = lane2y[int(lid)]
        for p in range(mc.map_points):
            map_lines[i, p] = [x_pts[p], cy, 0.0, 1.0, 0.0, SPEED_LIMIT_MPS]
            lane_pts[i, p] = [x_pts[p], cy]
    map_mask = np.zeros(mc.max_map_lines, np.bool_)
    map_mask[:n_line] = True

    # ---- 导航路由 [8,3]：沿当前车道中心 ----
    navi = np.zeros((mc.navi_points, mc.navi_dim), np.float32)
    navi_x = np.linspace(5.0, HORIZON_M, mc.navi_points)
    for k in range(mc.navi_points):
        navi[k] = [navi_x[k], lane_center_y, HORIZON_M - navi_x[k]]

    # ---- 动态障碍物 [32,4,10] + boxes ----
    agents = np.zeros((mc.max_agents, mc.agent_hist, mc.agent_feat_dim), np.float32)
    boxes = np.zeros((mc.max_agents, 5), np.float32)
    n_agent = 0
    other = [(vid, arr) for vid, arr in fm.items() if vid != veh]
    for vid, arr in other:
        if n_agent >= mc.max_agents:
            break
        # 忽略远车（>60m 前 / >25m 后），节约 token 且对规划无关
        if float(arr[0]) - ex0 > 60.0 or float(arr[0]) - ex0 < -25.0:
            continue
        # 历史 4 帧（0.5s 间隔）
        hist_ok = True
        hist = []
        for t in range(mc.agent_hist):
            back = (mc.agent_hist - 1 - t) * HIST_DT_STEPS
            target = f0 - back
            fmh = frames.get(target)
            ah = fmh.get(vid) if fmh is not None else None
            if ah is None:
                hist_ok = False
                break
            hist.append(ah)
        if not hist_ok:
            continue
        hist = np.stack(hist)                                  # [4, 4]
        # 相对 ego（Local 系平移）
        rx = hist[:, 0] - ex0
        ry = hist[:, 1] - ey0
        vv = hist[:, 2]
        # 方向：最后一帧 0.5s 位移
        d = hist[-1] - hist[-2]
        dnorm = np.hypot(d[0], d[1]) + 1e-6
        yaw = float(np.arctan2(d[1], d[0]))
        vx = vv * (d[0] / dnorm)                                # [4]
        vy = vv * (d[1] / dnorm)                                # [4]
        feat = np.zeros((mc.agent_hist, mc.agent_feat_dim), np.float32)
        feat[:, 0] = rx
        feat[:, 1] = ry
        feat[:, 2] = vx
        feat[:, 3] = vy
        feat[:, 4] = yaw
        feat[:, 5] = VEH_LEN
        feat[:, 6] = VEH_WID
        feat[:, 7] = 1.0
        feat[:, 8] = 0.0
        feat[:, 9] = 0.9
        agents[n_agent] = feat
        boxes[n_agent] = [rx[-1], ry[-1], VEH_LEN, VEH_WID, yaw]
        n_agent += 1

    agent_mask = np.zeros(mc.max_agents, np.bool_)
    agent_mask[:n_agent] = True

    # ---- GT 轨迹 [16,4]：ego 未来 8s @2Hz ----
    traj_len = mc.traj_len
    dt = mc.traj_dt
    gt = np.zeros((traj_len, 4), np.float32)
    xp, yp = 0.0, 0.0
    for t in range(traj_len):
        target = f0 + (t + 1) * TRAJ_DT_STEPS
        fmh = frames.get(target)
        a = fmh.get(veh) if fmh is not None else None
        if a is None:
            return None                                        # 未来缺帧，窗口无效
        xt, yt = float(a[0]) - ex0, float(a[1]) - ey0
        yaw = 0.0 if t == 0 else float(np.arctan2(yt - yp, xt - xp))
        gt[t] = [xt, yt, np.sin(yaw), np.cos(yaw)]
        xp, yp = xt, yt

    return {
        "agents": torch.from_numpy(agents),
        "agent_mask": torch.from_numpy(agent_mask),
        "map_lines": torch.from_numpy(map_lines),
        "map_mask": torch.from_numpy(map_mask),
        "navi": torch.from_numpy(navi),
        "ego": torch.from_numpy(ego),
        "gt_traj": torch.from_numpy(gt),
        "agent_boxes": torch.from_numpy(boxes),
        "lane_pts": torch.from_numpy(lane_pts),
        "speed_limit": torch.tensor(SPEED_LIMIT_MPS, dtype=torch.float32),
    }


def prepare_ngsim_samples(txt_path: str, num_samples: int = 200, seed: int = 0,
                          stride_frames: int = 10, max_gt_dist: float = 0.0) -> list:
    """切窗口：起帧每 stride（1s）一个候选，ego 随机取段内中速车。

    max_gt_dist > 0 时只保留「GT 末点距离 <= 该值」的窗口。默认关闭（0）。
    用途：当前地图/navi 只覆盖 x=-10..90 m（HORIZON_M=90），而 NGSIM 的
    8s GT 最远到 158 m，远端 waypoint 会落在地图外，导致 drivable/center/route
    三项失真。传 90 可让窗口与地图自洽（代价是筛掉快车场景）。
    """
    cfg = get_config()
    print(f"[ngsim] loading {txt_path} ...")
    frames = load_ngsim_txt(txt_path)
    fids = sorted(frames.keys())
    print(f"[ngsim] frames = {len(fids)} ({(fids[-1] - fids[0]) / 10.0:.0f}s), "
          f"vehicles/frame ~ {np.mean([len(f) for f in frames.values()]):.0f}")

    rng = np.random.RandomState(seed)
    starts = fids[::stride_frames]
    lane_cache = lane_centers(frames)          # 只算一次，逐窗口复用
    samples, tried = [], 0
    while len(samples) < num_samples and tried < num_samples * 40:
        tried += 1
        f0 = int(starts[int(rng.randint(0, len(starts)))])
        fm = frames[f0]
        # ego：中速车（10~32 m/s），避免低速/停车起步车做基准
        cand = [vid for vid, arr in fm.items()
                if 10.0 <= float(arr[2]) <= 32.0 and int(arr[3]) >= 1]
        if not cand:
            continue
        veh = cand[int(rng.randint(0, len(cand)))]
        s = make_window(frames, f0, veh, cfg, lane_cache)
        if s is None:
            continue
        if max_gt_dist > 0:
            end = float((s["gt_traj"][-1, :2] ** 2).sum().sqrt())
            if end > max_gt_dist:
                continue
        samples.append(s)
    print(f"[ngsim] prepared {len(samples)} windows (tried {tried})")
    return samples


def main():
    ap = argparse.ArgumentParser(description="NGSIM US-101 -> 契约样本缓存")
    ap.add_argument("--raw", required=True, help="trajectories-0750am-0805am.txt 路径")
    ap.add_argument("--out", required=True, help="输出 .pt（list[dict]）")
    ap.add_argument("--num_samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_gt_dist", type=float, default=0.0,
                    help="只保留 GT 末点距离 <= 该值的窗口（0=不过滤）；"
                         "地图覆盖 90 m 时建议传 90 保证自洽")
    args = ap.parse_args()

    samples = prepare_ngsim_samples(args.raw, args.num_samples, args.seed,
                                    max_gt_dist=args.max_gt_dist)
    torch.save(samples, args.out)
    print(f"[ngsim] saved {len(samples)} samples -> {args.out}")


class NGSIMDataset(Dataset):
    """包装 prepare_ngsim_samples 的缓存样本。"""

    def __init__(self, cache_path: str):
        self.samples = torch.load(cache_path, map_location="cpu", weights_only=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_ngsim_dataloader(cache_path: str, batch_size: int = 4, shuffle: bool = True,
                         num_workers: int = 0):
    ds = NGSIMDataset(cache_path)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=False)


if __name__ == "__main__":
    main()
