"""Mock dataset for the planning & control model.

不依赖任何真实数据：直接按「感知模块输出契约」合成结构化特征，
用于 smoke test 与流水线联调。
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.config import get_config


class MockPlanningDataset(Dataset):
    def __init__(self, num_samples: int = 64, cfg=None, seed: int = 0):
        self.cfg = cfg or get_config()
        self.num_samples = num_samples
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        mc = self.cfg.model
        rng = np.random.RandomState(self.rng.randint(0, 2**31 - 1))

        # ---------------- 动态障碍物 ----------------
        # 按车道摆放（自车走廊 y≈0 留空），否则直行锚点必然全撞，
        # reward 选优会退化成「所有候选同分」。
        n_agent = 12
        agents = np.zeros((mc.max_agents, mc.agent_hist, mc.agent_feat_dim), np.float32)
        boxes = np.zeros((mc.max_agents, 5), np.float32)
        lane_y = np.array([-7.0, -3.5, 3.5, 7.0], np.float32)
        horizon_m = mc.traj_len * mc.traj_dt * 10.0     # 8s * 10m/s ≈ 80m
        for i in range(n_agent):
            x = rng.uniform(-10.0, horizon_m + 10.0)
            y = float(lane_y[i % len(lane_y)] + rng.uniform(-0.4, 0.4))
            vx = rng.uniform(0.0, 12.0)
            vy = rng.uniform(-0.3, 0.3)
            yaw = rng.uniform(-0.1, 0.1)
            length = rng.uniform(4.0, 5.0)
            width = rng.uniform(1.8, 2.0)
            for t in range(mc.agent_hist):
                back = (mc.agent_hist - 1 - t) * mc.traj_dt
                agents[i, t] = [
                    x - vx * back, y - vy * back, vx, vy, yaw,
                    length, width, 1.0, 0.0, rng.uniform(0.85, 1.0),
                ]
            boxes[i] = [x, y, length, width, yaw]

        agent_mask = np.zeros(mc.max_agents, np.bool_)
        agent_mask[:n_agent] = True

        # ---------------- 高精地图 ----------------
        # 8s 时域要覆盖到 ~90m，否则远端轨迹点到车道线的距离会假性变大
        n_line = 8
        horizon_m = mc.traj_len * mc.traj_dt * 10.0
        map_lines = np.zeros((mc.max_map_lines, mc.map_points, mc.map_point_dim), np.float32)
        lane_pts = np.zeros((mc.max_map_lines, mc.map_points, 2), np.float32)
        step = (horizon_m + 20.0) / (mc.map_points - 1) if mc.map_points > 1 else 0.0
        for l in range(n_line):
            base_y = -7.0 + 2.0 * l
            for p in range(mc.map_points):
                x = -10.0 + p * step
                y = base_y + 0.02 * x          # 轻微弯曲
                map_lines[l, p] = [x, y, 0.0, 1.0, 0.0, 15.0]
                lane_pts[l, p] = [x, y]

        map_mask = np.zeros(mc.max_map_lines, np.bool_)
        map_mask[:n_line] = True

        # ---------------- 导航路由 ----------------
        navi = np.zeros((mc.navi_points, mc.navi_dim), np.float32)
        navi_step = horizon_m / (mc.navi_points - 1) if mc.navi_points > 1 else 0.0
        for k in range(mc.navi_points):
            navi[k] = [5.0 + k * navi_step, 0.0, horizon_m + 5.0 - k * navi_step]

        # ---------------- 自车状态 ----------------
        v0 = rng.uniform(6.0, 12.0)
        ego = np.zeros((mc.ego_dim,), np.float32)
        ego[0] = v0
        ego[1] = 0.0
        ego[2] = 0.0
        ego[3] = 0.0

        # ---------------- GT 轨迹 ----------------
        traj_len = mc.traj_len
        dt = mc.traj_dt
        acc = rng.uniform(-1.0, 0.5)
        yaw_rate = rng.uniform(-0.05, 0.05)
        gt = np.zeros((traj_len, 4), np.float32)
        x, y, yaw, v = 0.0, 0.0, 0.0, v0
        for t in range(traj_len):
            x += v * np.cos(yaw) * dt
            y += v * np.sin(yaw) * dt
            gt[t] = [x, y, np.sin(yaw), np.cos(yaw)]
            yaw += yaw_rate * dt
            v = max(0.0, v + acc * dt)

        return {
            "agents": torch.from_numpy(agents),
            "agent_mask": torch.from_numpy(agent_mask),
            "map_lines": torch.from_numpy(map_lines),
            "map_mask": torch.from_numpy(map_mask),
            "navi": torch.from_numpy(navi),
            "ego": torch.from_numpy(ego),
            "gt_traj": torch.from_numpy(gt),
            # ---- reward 需要的场景几何（真实系统里由感知/地图模块直接给）----
            "agent_boxes": torch.from_numpy(boxes),
            "lane_pts": torch.from_numpy(lane_pts),
            "speed_limit": torch.tensor(15.0, dtype=torch.float32),
        }


def get_mock_dataloader(
    num_samples: int = 64,
    batch_size: int = 4,
    cfg=None,
    num_workers: int = 0,
    shuffle: bool = True,
):
    cfg = cfg or get_config()
    dataset = MockPlanningDataset(num_samples=num_samples, cfg=cfg)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )
