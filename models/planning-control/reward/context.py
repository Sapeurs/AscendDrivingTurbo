"""场景上下文：把各 term 都要用到的运动学量算一次，避免重复计算。

坐标系：自车坐标系，x 向前、y 向左，单位米；轨迹最后一维为 (x, y, sinψ, cosψ)。
"""

import torch


class SceneContext:
    """轨迹 + 场景的共享特征容器。"""

    def __init__(self, traj, batch, dt=0.5):
        self.traj = traj
        self.batch = batch
        self.dt = dt

        self.b, self.m, self.t, _ = traj.shape
        self.pos = traj[..., :2]
        self.sin = traj[..., 2]
        self.cos = traj[..., 3]
        self.yaw = torch.atan2(self.sin, self.cos)

        # 一阶 / 二阶差分
        self.vel = (self.pos[:, :, 1:] - self.pos[:, :, :-1]) / dt        # [B,M,T-1,2]
        self.speed = self.vel.norm(dim=-1)                                # [B,M,T-1]
        self.acc = (self.vel[:, :, 1:] - self.vel[:, :, :-1]) / dt        # [B,M,T-2,2]
        self.acc_mag = self.acc.norm(dim=-1)
        if self.acc.shape[2] >= 2:
            self.jerk = ((self.acc[:, :, 1:] - self.acc[:, :, :-1]) / dt).norm(dim=-1)
        else:
            self.jerk = self.speed.new_zeros(self.b, self.m, 0)

        # 横摆角速度用叉积算，避免 atan2 在 ±π 处跳变
        if self.t >= 2:
            cross = self.sin[:, :, 1:] * self.cos[:, :, :-1] - \
                    self.cos[:, :, 1:] * self.sin[:, :, :-1]
            self.yaw_rate = cross / dt                                    # [B,M,T-1]
        else:
            self.yaw_rate = self.speed.new_zeros(self.b, self.m, 0)

        # 横向加速度 ≈ v * ψ̇；曲率 ≈ ψ̇ / v
        v_mid = self.speed[:, :, 1:]                                      # [B,M,T-2]
        yr_mid = self.yaw_rate[:, :, 1:]
        self.lat_acc = (v_mid * yr_mid).abs()
        self.curvature = (yr_mid / v_mid.clamp_min(0.5)).abs()

        # 障碍物当前速度（从历史轨迹差分得到，缺失时为 None）
        self.agent_vel = None
        agents = batch.get("agents")
        if agents is not None and agents.shape[2] >= 2:
            self.agent_vel = (agents[:, :, -1, :2] - agents[:, :, -2, :2]) / dt

        # 障碍物逐帧速度 [B,N,T,2]：有 agent_future 时用真值差分（TTC 要用相对速度），
        # 没有时退化为 0（等于「按静止障碍物」算，与旧行为一致）。
        self.agent_vel_seq = None
        fut = batch.get("agent_future")
        if fut is not None and fut.shape[2] == self.t:
            prev = torch.cat([fut[:, :, :1, :], fut[:, :, :-1, :]], dim=2)
            self.agent_vel_seq = (fut - prev) / dt

        # 自车当前车速（progress 的参照尺度）
        self.v_ego = None
        ego = batch.get("ego")
        if ego is not None and ego.dim() == 2 and ego.shape[1] >= 1:
            self.v_ego = ego[:, 0].abs()

    # ---- 便捷取数 ----
    def lane_pts(self):
        return self.batch.get("lane_pts")

    def lane_mask(self):
        return self.batch.get("map_mask")

    def route(self):
        navi = self.batch.get("navi")
        return None if navi is None else navi[..., :2]

    def boxes(self):
        return self.batch.get("agent_boxes")

    def boxes_seq(self):
        """逐帧 OBB [B,N,T,5]。

        有 agent_future（nuPlan 真实数据自带他车未来真值）时用它逐帧摆放；
        没有时退回 t=0 的框复制 T 份（mock/NGSIM 的行为，结果与原来一致）。
        朝向用运动方向，静止障碍物保留 t=0 的朝向。
        """
        base = self.batch.get("agent_boxes")
        if base is None:
            return None
        fut = self.batch.get("agent_future")
        if fut is None or fut.shape[2] != self.t:
            return base[:, :, None, :].expand(-1, -1, self.t, -1)

        xy = fut                                              # [B,N,T,2]
        prev = torch.cat([base[:, :, None, :2], xy[:, :, :-1, :]], dim=2)
        d = xy - prev
        yaw_move = torch.atan2(d[..., 1], d[..., 0])
        moving = d.norm(dim=-1) > 0.15
        yaw = torch.where(moving, yaw_move,
                          base[:, :, None, 4].expand_as(yaw_move))
        lw = base[:, :, None, 2:4].expand(-1, -1, self.t, -1)
        return torch.cat([xy, lw, yaw.unsqueeze(-1)], dim=-1)

    def agent_mask(self):
        return self.batch.get("agent_mask")
