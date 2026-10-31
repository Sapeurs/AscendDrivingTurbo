"""Reward 打分配置的默认值（唯一事实来源）。

所有项都可以在这里改，也可以在运行时用 `--reward-config xxx.toml` 覆盖：
配置文件只需要写要改的部分，会与下面的默认值做深合并。

字段说明：
    enabled   是否启用
    weight    权重（打分时 penalty 项做减法、reward 项做加法）
    norm      归一化除数：把该项拉回 O(1) 量级，避免量纲主导总分
    clamp     可选，单项贡献的上限（防止极端场景一票否决）
    其余键    由各 term 自己解释，见 reward/terms.py
"""

REWARD_SPEC = {
    "scoring": {
        # 触发硬否决（碰撞、闯红灯、冲出边界）时给出的分数
        "hard_violation_score": -100.0,
        # 全部分项求和后的统一裁剪，None 表示不裁剪
        "clip": None,
    },
    "terms": {
        # ---------------- 安全（可硬否决）----------------
        "collision": {
            "enabled": True,
            "weight": 5.0,
            # 自车真实尺寸（轿车量级），碰撞判据改为 OBB-OBB 相交
            "ego_length": 4.6,
            "ego_width": 1.9,
            "safety_margin": 0.2,    # 只有间距 < 0.2 m 才开始罚（密集车流里
                                     # 相邻车道的车不算风险，否则该项恒饱和）
            "soft_cap": 0.6,         # 软惩罚上限（米）
            "norm": 1.0,
        },
        "boundary": {
            "enabled": True,
            "weight": 3.0,
            # soft 从 6 m 起罚；硬否决要到 8 m（≈两条车道外）且连续 3 帧，
            # 否则地图缺口会把「人开出来的 GT」也判成冲边界（实测 4%）。
            "hard_offset": 8.0,
            "soft_offset": 6.0,
            "min_frames": 3,
            "norm": 6.0,
        },
        "ttc": {
            "enabled": True,
            "weight": 2.0,
            "safe_ttc": 1.5,         # 秒
            "corridor_half_width": 2.0,  # 只看这个横向范围内的障碍物
            "hard": False,           # True 时 ttc<h hard_ttc 直接否决
            "hard_ttc": 0.3,
            "norm": 1.5,
        },
        # ---------------- 合规 ----------------
        "drivable": {
            "enabled": True,
            "weight": 3.0,
            "max_offset": 2.5,
            "norm": 5.0,
        },
        "speed": {
            "enabled": True,
            "weight": 1.0,
            "default_limit": 15.0,   # 米/秒，batch 里没给 speed_limit 时用
            "norm": 5.0,
        },
        "traffic_rule": {
            # 当前 nuPlan 解析没有把 traffic_light_status / 停止线写进 batch，
            # 该项恒返回 0（等于「永远合规」）。与其假装合规，不如显式关闭：
            # 打开它需要先补 stop_line_x + traffic_light 两个字段。
            "enabled": False,
            "weight": 5.0,
            "hard": True,            # 闯红灯/越停止线是否硬否决
        },
        # ---------------- 舒适度 ----------------
        "accel": {
            "enabled": True,
            "weight": 0.5,
            "max_acc": 2.5,
            "norm": 2.0,
        },
        "jerk": {
            "enabled": True,
            "weight": 0.5,
            "max_jerk": 5.0,
            "norm": 5.0,
        },
        "lat_acc": {
            "enabled": True,
            "weight": 0.5,
            "max_lat_acc": 2.5,
            "norm": 2.0,
        },
        "curvature": {
            "enabled": True,
            "weight": 0.5,
            "max_kappa": 0.15,       # 1/m，约对应 R=6.7m
            "norm": 0.2,
        },
        "reverse": {
            "enabled": True,
            "weight": 2.0,
            "min_forward_speed": -0.2,
            "norm": 2.0,
        },
        # ---------------- 贴合 / 进度 ----------------
        "center": {
            "enabled": True,
            "weight": 1.0,
            "norm": 10.0,
        },
        "heading": {
            "enabled": True,
            "weight": 0.5,
            "norm": 1.0,
            "use_route": True,       # True 用路由方向；False 用自车 x 轴
        },
        "route": {
            "enabled": True,
            "weight": 1.0,
            "tol": 1.75,             # 半个车道宽内不算偏离
            "norm": 10.0,
        },
        "goal": {
            # 默认关闭：长路由下「离终点还差多少」对 8s 轨迹几乎是常数，
            # 与 progress 重复；泊车 / 短程路由时打开更有意义。
            "enabled": False,
            "weight": 1.0,
            "norm": 10.0,
        },
        "progress": {
            "enabled": True,
            "weight": 1.0,
            # 已改为「相对 v_ego·T 的完成率」，取值 [0,1]（见 terms.ProgressTerm）。
            # norm 仅保留兼容，实际不再按米归一。
            "norm": 1.0,
            "min_ref_dist": 20.0,    # 车速很低时的最小参照距离，避免除零放大
            "max_ratio": 1.0,        # 超过当前车速可达距离不再加分（防「踩到底」）
        },
    },
}
