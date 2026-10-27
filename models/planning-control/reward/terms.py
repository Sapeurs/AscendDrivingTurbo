"""Reward 分项（term）实现与注册表。

每个 term：
    - 有唯一 name，对应配置文件里的 [terms.<name>]
    - kind = "penalty"（越大越差，打分时做减法）或 "reward"（越大越好，做加法）
    - compute(ctx) 返回 (value [B,M], hard [B,M] or None, info dict)
    - 自身不关心权重和归一化，这两件事由 RewardScorer 处理

新增一项只需要：写一个类 + @register，再在 reward/defaults.py 加默认配置。
"""

import torch

from .geometry import (BIG, obb_pair_overlap, point_to_obb_dist,
                       point_to_obb_seq_dist, point_to_polyline_dist)

TERM_REGISTRY = {}


def register(cls):
    TERM_REGISTRY[cls.name] = cls
    return cls


class RewardTerm:
    name = ""
    kind = "penalty"

    def __init__(self, params=None):
        self.p = params or {}

    def get(self, key, default):
        return self.p.get(key, default)

    def compute(self, ctx):  # pragma: no cover
        raise NotImplementedError


def _agent_dist(ctx):
    """轨迹点到各 agent OBB 的最小距离，padding agent 置为 BIG。

    用 boxes_seq()：有 agent_future 时障碍物逐帧移动，没有时与旧的静态框等价。
    """
    boxes = ctx.boxes_seq()
    if boxes is None:
        return None
    d = point_to_obb_seq_dist(ctx.pos, boxes)             # [B,M,N,T]
    mask = ctx.agent_mask()
    if mask is not None:
        d = torch.where(mask[:, None, :, None], d, torch.full_like(d, BIG))
    return d


def _zero(ctx):
    return ctx.pos.new_zeros(ctx.b, ctx.m)


# --------------------------------------------------------------------------- #
# 安全
# --------------------------------------------------------------------------- #
@register
class CollisionTerm(RewardTerm):
    """自车 OBB 与障碍物 OBB 的重叠。

    旧实现用「轨迹点到障碍物框的距离 < ego_radius(1.2 m)」近似，把自车当成
    半径 1.2 m 的圆：横向比真车宽（0.95 m）更保守，纵向却比真车短得多
    （2.3 m）。结果是 GT 加 1 m 噪声就有 24.5% 触发硬否决，惩罚对扰动过敏。
    现在改为真正的矩形-矩形相交（分离轴），软惩罚用重叠深度/间距，硬否决只在
    真正相交时触发。
    """

    name = "collision"

    def compute(self, ctx):
        boxes = ctx.boxes_seq()
        if boxes is None:
            return _zero(ctx), None, {"skipped": True}

        ego_l = self.get("ego_length", 4.6)
        ego_w = self.get("ego_width", 1.9)
        b, m, t = ctx.b, ctx.m, ctx.t
        ca = ctx.pos                                             # [B,M,T,2]
        ya = ctx.yaw                                             # [B,M,T]
        la = ctx.pos.new_full((b, m, t), float(ego_l))
        wa = ctx.pos.new_full((b, m, t), float(ego_w))

        ov = obb_pair_overlap(ca, ya, la, wa,
                              boxes[..., :2], boxes[..., 4],
                              boxes[..., 2], boxes[..., 3])       # [B,M,N,T]
        mask = ctx.agent_mask()
        if mask is not None:
            # 注意符号：重叠是「越大越危险」，padding 必须填一个大负数（远离），
            # 填 BIG 正数会让 padding（尺寸 0 的假框）成为最重叠者而恒判碰撞。
            ov = torch.where(mask[:, None, :, None], ov,
                             torch.full_like(ov, -1e3))

        margin = self.get("safety_margin", 0.2)
        # 每帧取「重叠最深」的障碍物：重叠为正，间距为负。
        # 必须用 amax（最重叠者），amin 会选中离得最远的车（最负值）。
        worst = ov.amax(dim=2)                                   # [B,M,T]
        # 软项只对「真的压上去」的部分给分（重叠深度），不做「最近间距」惩罚：
        # 密集车流里相邻车道的车横向间距恒在 1.6 m 左右，按间距罚会让该项恒饱和
        # （实测均值 0.80≈上限、标准差 0.02，等价于常数偏移）。近失风险交给 TTC。
        cap = float(self.get("soft_cap", 0.6))
        value = worst.clamp(0.0, cap).mean(dim=-1)
        hard = (worst > 0.0).any(dim=-1)
        return value, hard, {"min_overlap": worst.amax(dim=-1)}


@register
class BoundaryTerm(RewardTerm):
    """偏离车道超过硬阈值直接否决（比 drivable 更严格）。"""

    name = "boundary"

    def compute(self, ctx):
        if ctx.lane_pts() is None:
            return _zero(ctx), None, {"skipped": True}
        d = point_to_polyline_dist(ctx.pos, ctx.lane_pts(), ctx.lane_mask())  # [B,M,T]
        soft_offset = self.get("soft_offset", 6.0)
        hard_offset = self.get("hard_offset", soft_offset)
        value = (d - soft_offset).clamp_min(0.0).mean(dim=-1)

        # 硬否决必须「持续若干帧」才生效：单帧越界通常来自地图采样缺口，
        # 而不是真的冲出边界。实测 GT（人开）也有 6% 被单帧规则误杀。
        viol = d > hard_offset
        min_frames = int(self.get("min_frames", 2))
        if min_frames > 1 and viol.shape[-1] >= min_frames:
            c = torch.cumsum(viol.float(), dim=-1)
            c = torch.cat([torch.zeros_like(c[..., :1]), c], dim=-1)
            win = c[..., min_frames:] - c[..., :-min_frames]
            hard = (win >= min_frames - 1e-6).any(dim=-1)
        else:
            hard = viol.any(dim=-1)
        return value, hard, {"max_offset": d.amax(dim=-1)}


@register
class TTCTerm(RewardTerm):
    """Time-To-Collision：比"当前距离"更能反映风险（近距离但同速并不危险）。

    注意必须做「走廊过滤」：只看横向偏移在自车宽度内的障碍物，
    否则相邻车道的车会被算成正面来袭（距离 3.5m、接近速度 11m/s
    → TTC 0.3s，误判为极危险）。
    """

    name = "ttc"

    def compute(self, ctx):
        if ctx.boxes() is None or ctx.t < 2:
            return _zero(ctx), None, {"skipped": True}
        seq = ctx.boxes_seq()
        boxes = seq[:, :, :, :2] if seq is not None else ctx.boxes()[:, :, None, :2]
        rel = boxes[:, None, :, :, :] - ctx.pos[:, :, None, :, :]        # [B,M,N,T,2]
        dist = rel.norm(dim=-1).clamp_min(1e-3)                         # [B,M,N,T]
        unit = rel / dist.unsqueeze(-1)

        valid = torch.ones_like(dist, dtype=torch.bool)
        corridor = self.get("corridor_half_width", 2.0)
        # 轨迹坐标系 x 向前、y 向左，rel[..., 1] 就是横向偏移
        valid = valid & (rel[..., 1].abs() <= corridor)

        mask = ctx.agent_mask()
        if mask is not None:
            valid = valid & mask[:, None, :, None]
        dist = torch.where(valid, dist, torch.full_like(dist, BIG))

        # 相对接近速度：自车速度减去他车速度在视线方向上的分量。
        # 旧实现只用自车速度，导致「同速跟车」也算成正面来袭
        # （间距 10 m / 自车 12 m/s → TTC 0.8 s，误判为极危险）。
        ego_v = ctx.vel.unsqueeze(2).expand(-1, -1, dist.shape[2], -1, -1)  # [B,M,N,T-1,2]
        if ctx.agent_vel_seq is not None:
            av = ctx.agent_vel_seq[:, None, :, :-1, :]                  # [B,1,N,T-1,2]
            rel_v = ego_v - av
        else:
            rel_v = ego_v
        approach = (rel_v * unit[:, :, :, :-1, :]).sum(dim=-1)          # [B,M,N,T-1]
        ttc = dist[:, :, :, :-1] / approach.clamp_min(0.1)
        ttc = torch.where(approach > 0.1, ttc, torch.full_like(ttc, BIG))
        ttc_min = ttc.amin(dim=(2, 3))                                   # [B,M]

        safe = self.get("safe_ttc", 1.5)
        value = (safe - ttc_min).clamp_min(0.0)
        hard = (ttc_min < self.get("hard_ttc", 0.3)) if self.get("hard", False) else None
        return value, hard, {"ttc_min": ttc_min}


# --------------------------------------------------------------------------- #
# 合规
# --------------------------------------------------------------------------- #
@register
class DrivableTerm(RewardTerm):
    name = "drivable"

    def compute(self, ctx):
        if ctx.lane_pts() is None:
            return _zero(ctx), None, {"skipped": True}
        d = point_to_polyline_dist(ctx.pos, ctx.lane_pts(), ctx.lane_mask())
        max_offset = self.get("max_offset", 2.5)
        value = (d - max_offset).clamp_min(0.0).mean(dim=-1)
        return value, None, {"center_dist": d.mean(dim=-1)}


@register
class SpeedTerm(RewardTerm):
    name = "speed"

    def compute(self, ctx):
        limit = ctx.batch.get("speed_limit")
        if limit is None:
            limit = torch.full((ctx.b,), self.get("default_limit", 15.0), device=ctx.pos.device)
        limit = limit.reshape(ctx.b, 1)
        v_max = ctx.speed.amax(dim=-1) if ctx.speed.shape[2] > 0 else _zero(ctx)
        return (v_max - limit).clamp_min(0.0), None, {"v_max": v_max}


@register
class TrafficRuleTerm(RewardTerm):
    """红灯 / 停止线。batch 未提供相关字段时自动跳过（不算分）。"""

    name = "traffic_rule"

    def compute(self, ctx):
        state = ctx.batch.get("traffic_light")
        stop_x = ctx.batch.get("stop_line_x")
        if state is None or stop_x is None:
            return _zero(ctx), None, {"skipped": True}
        crossed = ctx.pos[..., 0].amax(dim=-1) > stop_x.reshape(ctx.b, 1)   # [B,M]
        violation = (state.reshape(ctx.b, 1) == 1) & crossed                 # 1 = 红灯
        value = violation.float()
        hard = violation if self.get("hard", True) else None
        return value, hard, {"violation": violation}


# --------------------------------------------------------------------------- #
# 舒适度
# --------------------------------------------------------------------------- #
class _ThresholdTerm(RewardTerm):
    """超出阈值的软惩罚，子类只需给出对应特征。"""

    def feature(self, ctx):  # pragma: no cover
        raise NotImplementedError

    def threshold(self):  # pragma: no cover
        raise NotImplementedError

    def compute(self, ctx):
        f = self.feature(ctx)
        if f is None or f.numel() == 0:
            return _zero(ctx), None, {"skipped": True}
        return (f - self.threshold()).clamp_min(0.0).mean(dim=-1), None, {}


@register
class AccelTerm(_ThresholdTerm):
    name = "accel"

    def feature(self, ctx):
        return ctx.acc_mag

    def threshold(self):
        return self.get("max_acc", 2.5)


@register
class JerkTerm(_ThresholdTerm):
    name = "jerk"

    def feature(self, ctx):
        return ctx.jerk

    def threshold(self):
        return self.get("max_jerk", 5.0)


@register
class LatAccTerm(_ThresholdTerm):
    name = "lat_acc"

    def feature(self, ctx):
        return ctx.lat_acc

    def threshold(self):
        return self.get("max_lat_acc", 2.5)


@register
class CurvatureTerm(_ThresholdTerm):
    name = "curvature"

    def feature(self, ctx):
        return ctx.curvature

    def threshold(self):
        return self.get("max_kappa", 0.15)


@register
class ReverseTerm(RewardTerm):
    name = "reverse"

    def compute(self, ctx):
        if ctx.t < 2:
            return _zero(ctx), None, {"skipped": True}
        vx = ctx.vel[..., 0]                                   # [B,M,T-1]
        floor = self.get("min_forward_speed", -0.2)
        return (floor - vx).clamp_min(0.0).mean(dim=-1), None, {}


# --------------------------------------------------------------------------- #
# 贴合 / 进度
# --------------------------------------------------------------------------- #
@register
class CenterTerm(RewardTerm):
    """横向偏离目标车道中心线（线性项，按米计）。

    用路由（navi = 自车实际行驶的车道）而不是「所有车道的最近距离」：
    一束 20 条平行车道下，任何点都离某条车道 < 2 m，最近距离恒为 0，
    该项就失去区分能力（实测原始版本均值仅 0.04）。

    与 route 的区别：center 是**线性**的横向偏移（鼓励贴中心），
    route 只在超出走廊容差后才罚（允许在自己的车道内左右偏移）。
    """

    name = "center"

    def compute(self, ctx):
        route = ctx.route()
        if route is None:
            if ctx.lane_pts() is None:
                return _zero(ctx), None, {"skipped": True}
            d = point_to_polyline_dist(ctx.pos, ctx.lane_pts(), ctx.lane_mask())
            return d.mean(dim=-1), None, {"ref": "lanes"}
        d = point_to_polyline_dist(ctx.pos, route.unsqueeze(1))
        return d.mean(dim=-1), None, {"ref": "route"}


@register
class HeadingTerm(RewardTerm):
    """航向偏差。

    默认与路由方向比较；若 use_route=False 则与自车 x 轴比较。
    接入 HD map 后应替换为「最近车道方向」，当前实现是近似。
    """

    name = "heading"

    def compute(self, ctx):
        route = ctx.route()
        if self.get("use_route", True) and route is not None:
            d = route[:, -1, :] - route[:, 0, :]
            ref = torch.atan2(d[:, 1], d[:, 0]).reshape(ctx.b, 1, 1)
        else:
            ref = ctx.pos.new_zeros(ctx.b, 1, 1)

        # sin(yaw - ref) = sin·cos_ref - cos·sin_ref，避免角度回绕
        sin_ref = torch.sin(ref)
        cos_ref = torch.cos(ref)
        sin_diff = ctx.sin * cos_ref - ctx.cos * sin_ref
        return sin_diff.abs().mean(dim=-1), None, {}


@register
class RouteTerm(RewardTerm):
    """偏离路由走廊（超出容差才罚，容差默认半个车道宽）。

    和 center 的分工：center 线性鼓励贴中心线；route 只惩罚「跑出这条车道」。
    两者若都直接用距离，会完全共线（实测皮尔逊相关 1.0，等于同一项算两遍）。
    """

    name = "route"

    def compute(self, ctx):
        route = ctx.route()
        if route is None:
            return _zero(ctx), None, {"skipped": True}
        d = point_to_polyline_dist(ctx.pos, route.unsqueeze(1))    # [B,M,T]
        tol = self.get("tol", 1.75)
        return (d - tol).clamp_min(0.0).mean(dim=-1), None, {"dist": d.mean(dim=-1)}


@register
class GoalTerm(RewardTerm):
    name = "goal"

    def compute(self, ctx):
        route = ctx.route()
        if route is None:
            return _zero(ctx), None, {"skipped": True}
        end = ctx.pos[:, :, -1, :]                                 # [B,M,2]
        target = route[:, -1, :].unsqueeze(1)                      # [B,1,2]
        return (end - target).norm(dim=-1), None, {}


@register
class ProgressTerm(RewardTerm):
    """沿路由方向的进度，归一化成「相对当前车速可达距离的完成率」，取值 [0,1]。

    旧实现返回 end·direction 的原始米数（norm=50 → 可到 2.2），无上界、
    且不区分「合理前进」和「踩到底冲出去」：实测它独占 76% 的方差，
    把整个奖励退化成「开得越远越好」。现在以 v_ego·T 为参照饱和，
    既保留「别原地不动」的意图，又不会压过安全项。
    """

    name = "progress"
    kind = "reward"

    def compute(self, ctx):
        route = ctx.route()
        end = ctx.pos[:, :, -1, :]
        if route is None:
            direction = ctx.pos.new_tensor([1.0, 0.0]).reshape(1, 1, 2)
        else:
            d = route[:, -1, :] - route[:, 0, :]
            direction = (d / d.norm(dim=-1, keepdim=True).clamp_min(1e-3)).unsqueeze(1)
        s = (end * direction).sum(dim=-1)                        # [B,M] 米

        span = self.get("min_ref_dist", 20.0)
        if ctx.v_ego is not None:
            ref = (ctx.v_ego * (ctx.t * ctx.dt)).clamp_min(span).unsqueeze(-1)  # [B,1]
        else:
            # 不能写 torch.full_like(s, span) 再 unsqueeze(-1)：那会得到 [B,M,1]，
            # 与 s[B,M] 广播成 [B,M,M]（缺 ego 字段的数据集上会静默产生垃圾分）。
            ref = s.new_full((s.shape[0], 1), float(span))                      # [B,1]
        return (s / ref).clamp(0.0, self.get("max_ratio", 1.0)), None, {
            "progress_m": s,
        }
