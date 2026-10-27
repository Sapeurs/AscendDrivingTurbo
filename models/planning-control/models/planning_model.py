"""PlanningControlModel —— 端到端规控模型（DiffusionDrive v1+v2 落地版）。

数据流：
    上游感知特征（agent / map / navi / ego [/ bev]）
      -> SceneInputAdapter         （薄适配，本目录不含感知网络）
      -> SceneFusion               （4 层 self-attn 全互连）
      -> TruncDiffusionHead        （截断扩散去噪器，predict-offset，2D 轨迹）
      -> DDIM × M 锚点             （v1：2 步收敛；η=0 确定性推理）
      -> 决策                        （规则硬否决门禁 + 简化两阶段选择器，v2 §4.6）
      -> 轨迹 [B, T=16, 4]（对外补齐 sin/cos，内部 2D）

训练（Stage A：截断扩散 IL）：
    rec    SmoothL1(Δ_θ, τ_gt − a_k)            # v1 Eq4
    smooth 干净轨迹的舒适度正则
    s_bce  意图分数 BCE（正模态 = GT 最近锚点）

RL（Stage B，可选）：
    去噪链即策略（v2 Eq5，逐步高斯乘积）+ 锚点内 GRPO（Eq7/8）
    + 截断优势（Eq10）+ IL 正则（Eq9）。前置条件是 Stage A 的截断扩散生成器。

四入口与仓库内已有模型（ParkingSpotModel / TrafficLightModel）保持一致：
    forward_train / inference / reset_tracking / forward
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import SceneInputAdapter
from .anchor_prior import AnchorPrior
from .diffusion_head import TruncDiffusionHead
from .diffusion_head import timestep_embedding  # noqa: F401  （对外复用）
from .fusion import ModalityDropout, SceneFusion
from .loss import DiffusionV2Loss
from .selector import SimpleSelector
from .solver import (
    alpha_bar_schedule,
    ddim_sample_steps,
    ddim_step,
    forward_diffuse,
    trunc_steps,
)


def traj2d_to_4d(traj_m):
    """米制 2D 轨迹 [..., T, 2] → [..., T, 4] (x, y, sinψ, cosψ)。

    航向由相邻点差分反算，末点复用上一差分方向，保证 sin/cos 与位移自洽
    （reward 的 SceneContext、下游 MPC 都按 4D 契约消费）。
    """
    d = torch.zeros_like(traj_m[..., :2])
    if traj_m.shape[-2] > 1:
        d[..., :-1, :] = traj_m[..., 1:, :] - traj_m[..., :-1, :]
        d[..., -1, :] = d[..., -2, :]
    yaw = torch.atan2(d[..., 1], d[..., 0])
    return torch.cat(
        [traj_m[..., :2], torch.sin(yaw).unsqueeze(-1), torch.cos(yaw).unsqueeze(-1)],
        dim=-1,
    )


class PlanningControlModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.mc = cfg.model

        self.adapter = SceneInputAdapter(self.mc)
        self.fusion = SceneFusion(self.mc)
        self.modality_dropout = ModalityDropout(getattr(self.mc, "modality_dropout_p", 0.0))
        self.anchor = AnchorPrior(self.mc)              # 2D 锚点 [M, T, 2]
        self.head = TruncDiffusionHead(self.mc)         # 截断扩散去噪器
        self.selector = SimpleSelector(cfg)             # 简化两阶段选择器（fine scorer）

        d = self.mc.d_model
        # 意图分数 s_k（coarse scorer，v1 Eq4 / v2 §4.6）
        self.score_head = nn.Linear(d, self.mc.num_anchors)

        # 截断扩散调度（编译期常量，NPU 导出友好）
        self.T_total = int(self.mc.T_total)
        self.T_trunc = int(trunc_steps(self.T_total, float(self.mc.trunc_tau)))
        self.register_buffer(
            "alpha_bar", alpha_bar_schedule(self.T_total), persistent=False
        )

        self.loss_fn = DiffusionV2Loss(cfg)
        # 闭环状态（历史轨迹、上一帧结果）。当前版本无状态，
        # 接入闭环仿真后在这里维护。
        self.history = None

    # ------------------------------------------------------------------ #
    # 基础工具
    # ------------------------------------------------------------------ #
    def _norm(self, traj_m):
        """米制 -> 归一化（只作用于 x, y）。"""
        out = traj_m.clone()
        out[..., 0] = out[..., 0] / self.mc.traj_scale
        out[..., 1] = out[..., 1] / self.mc.traj_scale
        return out

    def _denorm(self, traj_n):
        out = traj_n.clone()
        out[..., 0] = out[..., 0] * self.mc.traj_scale
        out[..., 1] = out[..., 1] * self.mc.traj_scale
        return out

    @staticmethod
    def _masked_mean(tokens, mask):
        w = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def load_state_dict(self, state_dict, strict=True):
        """兼容旧权重：选择器从单块 `selector.cross.*` 改为可变层数 `selector.blocks.N.*`。"""
        fixed = {}
        for k, v in state_dict.items():
            if k.startswith("selector.cross."):
                k = "selector.blocks.0." + k[len("selector.cross."):]
            fixed[k] = v
        return super().load_state_dict(fixed, strict=strict)

    def encode(self, batch):
        """返回融合后的场景 token 与 mask。"""
        tokens, mask = self.adapter(batch)
        # 训练期随机整段丢弃一路模态，逼模型学会传感器失效时降级
        mask = self.modality_dropout(mask, self.adapter.segments(batch), self.training)
        tokens = self.fusion(tokens, mask=mask)
        return tokens, mask

    # ------------------------------------------------------------------ #
    # 训练（Stage A：截断扩散 IL）
    # ------------------------------------------------------------------ #
    def forward_train(self, batch, return_preds: bool = False):
        scene, scene_mask = self.encode(batch)
        pooled = self._masked_mean(scene, scene_mask)          # [B, D]

        gt_norm = self._norm(batch["gt_traj"])[..., :2]        # [B, T, 2]
        b = gt_norm.shape[0]
        mc = self.mc
        ab = self.alpha_bar.to(gt_norm.device)

        # 1) 正模态：GT 最近的语义锚点（v1 Eq4 的 y^k）
        anchor_idx, a_k = self.anchor.nearest(gt_norm)         # [B], [B, T, 2]
        y = F.one_hot(anchor_idx, mc.num_anchors).float()      # [B, M]

        # 2) 截断扩散加噪（v1 Eq3：x_t = √ᾱ_t·a + √(1−ᾱ_t)·ε，t ~ U{1..T_trunc}）
        t = torch.randint(1, self.T_trunc + 1, (b,), device=gt_norm.device)
        x_t = forward_diffuse(a_k, t, ab)

        # 3) predict-offset：Δ_θ(τ_t, t, z, a_k)，干净轨迹 x0_pred = a_k + Δ
        offset = self.head(x_t, t, a_k, scene, scene_mask)     # [B, T, 2]
        x0_pred = a_k + offset

        # 4) 意图分数（coarse scorer）
        s_logits = self.score_head(pooled)                     # [B, M]

        losses = self.loss_fn(
            offset,
            gt_norm - a_k,
            x0_pred,
            s_logits,
            y,
            self.mc.traj_scale,
        )

        if return_preds:
            losses["_x0_pred_m"] = self._denorm(x0_pred.detach())
        return losses

    # ------------------------------------------------------------------ #
    # 推理（DDIM，v1 2 步收敛）
    # ------------------------------------------------------------------ #
    def generate_modes(self, batch, num_steps: int = None, eta: float = None,
                       r_per_anchor: int = 1, return_chain: bool = False):
        """从 M 条锚点出发做截断 DDIM 采样，生成候选轨迹（归一化坐标）。

        不加 torch.no_grad()：Stage B 需要对 μ_θ 求梯度做策略更新。

        Args:
            num_steps: DDIM 更新步数（推理 2；RL 探索可传 1）
            eta: 随机性（None → cfg.infer.eta_eval=0 确定性；RL 传 1.0）
            r_per_anchor: >1 时每个锚点采 R 条噪声样本，布局 [B, M*R, T, 2]
            return_chain: 记录采样链 (x_t, x_prev, t, t_prev, anchor) 供 RL log π

        Returns:
            traj_n [B, M*R, T, 2], anchor_probs [B, M], pooled [B, D]
            （return_chain=True 时返回 (traj_n, anchor_probs, pooled, chain)）
        """
        mc = self.mc
        num_steps = num_steps or self.cfg.infer.num_steps
        eta = self.cfg.infer.eta_eval if eta is None else eta
        scene, scene_mask = self.encode(batch)
        b, s, d = scene.shape
        ab = self.alpha_bar.to(scene.device)

        anchors = self.anchor()                                # [M, T, 2]
        m = anchors.shape[0]
        r = max(1, int(r_per_anchor))

        # 截断起点：x_T = √ᾱ_T·a + √(1−ᾱ_T)·ε，T = T_trunc（v1 Eq3）
        x_t = torch.sqrt(ab[self.T_trunc]) * anchors.unsqueeze(0) + \
            torch.sqrt(1.0 - ab[self.T_trunc]) * torch.randn_like(anchors.unsqueeze(0))
        x_t = x_t.expand(b, m, -1, -1).clone()                 # [B, M, T, 2]

        if r > 1:
            x_t = x_t.unsqueeze(2).expand(b, m, r, -1, -1).reshape(b * m * r, mc.traj_len, 2)
        else:
            x_t = x_t.reshape(b * m, mc.traj_len, 2)
        a_rep = anchors.unsqueeze(0).unsqueeze(2).expand(b, m, r, -1, -1) if r > 1 else \
            anchors.unsqueeze(0).unsqueeze(2).expand(b, m, 1, -1, -1)
        a_rep = a_rep.reshape(b * m * r, mc.traj_len, 2)

        scene_rep = scene.unsqueeze(1).expand(b, m * r, s, d).reshape(b * m * r, s, d)
        mask_rep = scene_mask.unsqueeze(1).expand(b, m * r, s).reshape(b * m * r, s)

        steps = ddim_sample_steps(self.T_trunc, num_steps)
        chain = [] if return_chain else None
        for i in range(len(steps) - 1):
            t, t_prev = steps[i], steps[i + 1]
            t_full = torch.full((b * m * r,), t, dtype=torch.long, device=scene.device)
            offset = self.head(x_t, t_full, a_rep, scene_rep, mask_rep)
            x0_pred = a_rep + offset
            if return_chain:
                chain.append({
                    "x_t": x_t.detach(),
                    "t": t_full.detach(),
                    "t_prev": torch.full((b * m * r,), t_prev, dtype=torch.long, device=scene.device),
                    "anchor": a_rep.detach(),
                    "scene": scene_rep.detach(),
                    "scene_mask": mask_rep.detach(),
                })
            x_t = ddim_step(x_t, t, t_prev, x0_pred, ab, eta=eta)
            if return_chain:
                chain[-1]["x_prev"] = x_t.detach()

        traj_n = x_t.reshape(b, m * r, mc.traj_len, 2)
        pooled = self._masked_mean(scene, scene_mask)
        anchor_probs = self.score_head(pooled).softmax(dim=-1)  # [B, M]
        if return_chain:
            return traj_n, anchor_probs, pooled, chain
        return traj_n, anchor_probs, pooled

    @torch.no_grad()
    def inference(self, batch, scorer=None, num_steps: int = None, select: str = None):
        """生成 M 条候选，并按 select 指定的策略决策。

        可选项（core.config.InferConfig.select_mode，或这里的 select 参数）：

            "reward"            规则打分。安全项可硬否决，可解释，但不学数据偏好
            "prior"             意图分数 s_k（纯学习，零开销）
            "learned"           简化选择器 fine 分数（对标 v2 §4.6）
            "veto_then_learned" （默认）规则硬否决剔除后按 fine 排序（安全兜底）
            "none"              不做选择，M 条全返回

        Returns:
            List[Dict]，每个 batch 元素一个 dict：
                traj         [T, 4]     选中的轨迹（米制，4D 兼容下游）
                traj_all     [M, T, 4]  全部候选（米制）
                scores       [M]        各候选得分（含义随模式变化）
                anchor_probs [M]        锚点先验概率
                selected_by  str        实际生效的选择策略
                rejected     [M] bool   仅 veto_then_learned：是否被硬否决
        """
        mc = self.mc
        num_steps = num_steps or self.cfg.infer.num_steps
        mode = select or getattr(self.cfg.infer, "select_mode", "veto_then_learned")
        traj_n, anchor_probs, pooled = self.generate_modes(batch, num_steps)
        b = traj_n.shape[0]
        traj_m = self._denorm(traj_n)                           # [B, M, T, 2] 米制
        traj4d = traj2d_to_4d(traj_m)                           # [B, M, T, 4]

        scores, rejected = self._decide(mode, traj_n, traj_m, traj4d,
                                        batch, anchor_probs, scorer)
        best = scores.argmax(dim=-1)                            # [B]

        results = []
        for i in range(b):
            results.append({
                "traj": traj4d[i, best[i]],
                "traj_all": traj4d[i],
                "scores": scores[i],
                "anchor_probs": anchor_probs[i],
                "selected_by": mode,
                "rejected": rejected[i] if rejected is not None else None,
            })
        return results

    def _decide(self, mode, traj_n, traj_m, traj4d, batch, anchor_probs, scorer):
        """返回 (scores [B,M], rejected [B,M] or None)。分数越大越优。"""
        if mode in ("none", "prior"):
            return anchor_probs, None

        if mode in ("learned", "veto_then_learned"):
            # fine scorer 需要场景 token；推理期重新编码（eval 下无 dropout，与生成一致）
            scene, scene_mask = self.encode(batch)
            fine = self.selector(traj_n, scene, scene_mask)     # [B, M]
            if mode == "learned":
                return fine, None
            if scorer is None:
                print(f"[planning-control] select_mode={mode} 但未传 scorer，回退到 prior")
                return anchor_probs, None
            out = scorer.score(traj4d, batch)
            hard = out["hard"]
            scores = torch.where(
                hard, fine.new_full(fine.shape, -1e4), fine
            )
            return scores, hard

        if mode == "reward":
            if scorer is None:
                print("[planning-control] select_mode=reward 但未传 scorer，回退到 prior")
                return anchor_probs, None
            out = scorer.score(traj4d, batch)
            return out["score"], out["hard"]

        raise ValueError(
            f"未知 select_mode '{mode}'，可选: reward / prior / learned / veto_then_learned / none"
        )

    def reset_tracking(self):
        """重置闭环状态（接入闭环仿真时使用）。"""
        self.history = None

    def forward(self, batch, scorer=None):
        if "gt_traj" in batch and self.training:
            return self.forward_train(batch)
        return self.inference(batch, scorer=scorer)
