"""感知特征适配器（Adapter）。

本目录**不包含感知模型**。上游感知模块输出的已经是结构化特征，
这里只做「维度对齐 + 时序压缩 -> token」，每个 adapter 都很薄（1~2 层）。
真正的算力应该花在下游的融合与流匹配头上。

输入契约（由感知模块保证）：
    agents    [B, N, T_hist, agent_feat_dim]   跟踪框序列 + 类别 + 置信度
    map_lines [B, L, P, map_point_dim]         矢量 polyline（车道中心线/边界）
    ego       [B, ego_dim]                     自车状态 + 历史
    navi      [B, K, navi_dim]                 导航路由采样点
    bev_feat  [B, C, H, W]                     可选：上游已融合的 BEV 特征
"""

import torch
import torch.nn as nn

from .attention import SelfAttnBlock


class AgentAdapter(nn.Module):
    """动态障碍物：逐帧投影 + 时间维自注意力 -> 每个 agent 一个 token。"""

    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Linear(cfg.agent_feat_dim, cfg.d_model)
        self.time_pos = nn.Parameter(torch.zeros(1, cfg.agent_hist, cfg.d_model))
        self.blocks = nn.ModuleList([
            SelfAttnBlock(cfg.d_model, cfg.n_heads, cfg.ffn_ratio, cfg.dropout)
            for _ in range(getattr(cfg, "agent_layers", 1))
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, agents):
        b, n, t, _ = agents.shape
        h = self.proj(agents) + self.time_pos[:, :t].to(agents.dtype)
        h = h.reshape(b * n, t, -1)
        for blk in self.blocks:
            h = blk(h)
        h = h.mean(dim=1).reshape(b, n, -1)
        return self.ln(h)


class MapAdapter(nn.Module):
    """高精地图：polyline 内点自注意力 + 平均池化 -> 每条线一个 token。"""

    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Linear(cfg.map_point_dim, cfg.d_model)
        self.point_pos = nn.Parameter(torch.zeros(1, cfg.map_points, cfg.d_model))
        self.blocks = nn.ModuleList([
            SelfAttnBlock(cfg.d_model, cfg.n_heads, cfg.ffn_ratio, cfg.dropout)
            for _ in range(getattr(cfg, "map_layers", 1))
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, map_lines):
        b, l, p, _ = map_lines.shape
        h = self.proj(map_lines) + self.point_pos[:, :p].to(map_lines.dtype)
        h = h.reshape(b * l, p, -1)
        for blk in self.blocks:
            h = blk(h)
        h = h.mean(dim=1).reshape(b, l, -1)
        return self.ln(h)


class NaviAdapter(nn.Module):
    """导航路由：保留序列，不池化（终点信息对目标约束很关键）。"""

    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Linear(cfg.navi_dim, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(1, cfg.navi_points, cfg.d_model))
        self.blocks = nn.ModuleList([
            SelfAttnBlock(cfg.d_model, cfg.n_heads, cfg.ffn_ratio, cfg.dropout)
            for _ in range(getattr(cfg, "navi_layers", 0))
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, navi):
        k = navi.shape[1]
        h = self.ln(self.proj(navi) + self.pos[:, :k].to(navi.dtype))
        for blk in self.blocks:
            h = blk(h)
        return h


class EgoAdapter(nn.Module):
    """自车状态 -> 单个 token。"""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.ego_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )

    def forward(self, ego):
        return self.net(ego).unsqueeze(1)  # [B, 1, D]


class BevAdapter(nn.Module):
    """可选：上游直接给融合好的 BEV 特征图时使用。

    1x1 conv 降维 + 自适应池化到 bev_grid x bev_grid，控制 token 数量。
    """

    def __init__(self, cfg):
        super().__init__()
        self.grid = cfg.bev_grid
        self.proj = nn.Conv2d(cfg.bev_in_channels, cfg.d_model, kernel_size=1)
        self.pos = nn.Parameter(torch.zeros(1, cfg.bev_grid * cfg.bev_grid, cfg.d_model))
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, bev_feat):
        x = self.proj(bev_feat)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (self.grid, self.grid))
        b, d, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)          # [B, h*w, D]
        x = x + self.pos[:, : h * w].to(x.dtype)
        return self.ln(x)


class SceneInputAdapter(nn.Module):
    """把各路感知特征拼成统一的 token 序列。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.agent = AgentAdapter(cfg)
        self.map = MapAdapter(cfg)
        self.navi = NaviAdapter(cfg)
        self.ego = EgoAdapter(cfg)
        self.bev = BevAdapter(cfg) if cfg.use_bev else None

    def segments(self, batch):
        """返回各模态在 token 序列中的区间，供模态 dropout 使用。"""
        sizes = [
            ("agents", batch["agents"].shape[1]),
            ("map", batch["map_lines"].shape[1]),
            ("navi", batch["navi"].shape[1]),
            ("ego", 1),
        ]
        if self.bev is not None and batch.get("bev_feat") is not None:
            sizes.append(("bev", self.cfg.bev_grid * self.cfg.bev_grid))

        out, start = {}, 0
        for name, n in sizes:
            out[name] = (start, start + n)
            start += n
        return out

    def forward(self, batch):
        tokens, masks = [], []

        agent_tok = self.agent(batch["agents"])
        tokens.append(agent_tok)
        masks.append(batch["agent_mask"])

        map_tok = self.map(batch["map_lines"])
        tokens.append(map_tok)
        masks.append(batch["map_mask"])

        navi_tok = self.navi(batch["navi"])
        tokens.append(navi_tok)
        masks.append(torch.ones(navi_tok.shape[:2], dtype=torch.bool, device=navi_tok.device))

        ego_tok = self.ego(batch["ego"])
        tokens.append(ego_tok)
        masks.append(torch.ones(ego_tok.shape[:2], dtype=torch.bool, device=ego_tok.device))

        if self.bev is not None and batch.get("bev_feat") is not None:
            bev_tok = self.bev(batch["bev_feat"])
            tokens.append(bev_tok)
            masks.append(torch.ones(bev_tok.shape[:2], dtype=torch.bool, device=bev_tok.device))

        return torch.cat(tokens, dim=1), torch.cat(masks, dim=1)
