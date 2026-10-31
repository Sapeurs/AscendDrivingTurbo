"""规则打分器（reward）——可配置、插件式。

**它不是网络，也不参与训练。** 这里放的是「规则型规划器的知识」：
安全、合规、舒适度、贴合度、进度。作用有两个：

1. 推理时对 M 条生成轨迹排序选一条（配合流匹配使用）
2. 离线评测时直接当指标（eval/metrics.py 复用）

配置方式（三级覆盖）：
    reward/defaults.py  ->  --reward-config xxx.toml  ->  overrides 字典

新增分项：在 reward/terms.py 里写一个带 @register 的类，
再在 reward/defaults.py 里加默认项即可，不用改本文件。
"""

import torch

from .config import load_spec
from .context import SceneContext
from .terms import TERM_REGISTRY


class RewardScorer:
    def __init__(self, cfg=None, spec=None, spec_path=None, overrides=None):
        self.cfg = cfg
        # 与模型的时间步保持一致（nuPlan 8s@2Hz -> 0.5s）
        self.dt = 0.5
        if cfg is not None and getattr(cfg, "model", None) is not None:
            self.dt = getattr(cfg.model, "traj_dt", 0.5)

        if spec is None:
            if cfg is not None and getattr(cfg, "reward", None) is not None:
                spec_path = spec_path or getattr(cfg.reward, "spec_path", None)
                cfg_over = getattr(cfg.reward, "spec_overrides", None)
                if cfg_over:
                    overrides = {**(overrides or {}), **cfg_over}
            spec = load_spec(spec_path, overrides)

        self.spec = spec
        self.hard_score = float(spec["scoring"].get("hard_violation_score", -100.0))
        self.clip = spec["scoring"].get("clip", None)
        self.terms = self._build_terms(spec["terms"])

    # ------------------------------------------------------------------ #
    def _build_terms(self, term_specs):
        built = {}
        for name, params in term_specs.items():
            if not params.get("enabled", True):
                continue
            if name not in TERM_REGISTRY:
                raise KeyError(
                    f"未知 reward 分项 '{name}'，可用分项: {sorted(TERM_REGISTRY)}"
                )
            built[name] = TERM_REGISTRY[name](params)
        if not built:
            raise ValueError("reward 配置里没有任何启用的分项")
        return built

    def weight(self, name):
        return float(self.spec["terms"][name].get("weight", 1.0))

    def set_weight(self, name, value):
        """运行时改权重（评测调参用）。"""
        self.spec["terms"][name]["weight"] = float(value)

    def enable(self, name, enabled=True):
        """运行时开关某个分项（会同步重建 term 实例）。"""
        if name not in self.spec["terms"]:
            raise KeyError(f"未知 reward 分项 '{name}'，可用: {sorted(self.spec['terms'])}")
        self.spec["terms"][name]["enabled"] = bool(enabled)
        if enabled:
            self.terms[name] = TERM_REGISTRY[name](self.spec["terms"][name])
        else:
            self.terms.pop(name, None)

    def describe(self):
        """打印当前生效的配置，便于复现。"""
        lines = [f"hard_violation_score = {self.hard_score}"]
        for name, term in self.terms.items():
            p = self.spec["terms"][name]
            extra = {k: v for k, v in p.items() if k not in ("enabled", "weight")}
            lines.append(
                f"  {name:<13} {term.kind:<7} w={p.get('weight', 1.0):<5} {extra}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def score(self, traj, batch, return_terms=True):
        """
        Args:
            traj: [B, M, T, 4] 米制轨迹，(x, y, sinψ, cosψ)
            batch: 场景数据，至少包含 agent_boxes / lane_pts / navi
        Returns:
            dict:
                score  [B, M]      总分（硬否决时为 hard_violation_score）
                hard   [B, M] bool 是否触发硬否决
                terms  {name: [B, M]}  各分项归一化后的值
                info   {name: dict}    分项内部诊断量
        """
        ctx = SceneContext(traj, batch, self.dt)

        total = traj.new_zeros(ctx.b, ctx.m)
        hard_all = torch.zeros(ctx.b, ctx.m, dtype=torch.bool, device=traj.device)
        term_values, term_info = {}, {}

        for name, term in self.terms.items():
            params = self.spec["terms"][name]
            weight = float(params.get("weight", 1.0))
            norm = float(params.get("norm", 1.0)) or 1.0
            clamp = params.get("clamp", None)

            value, hard, info = term.compute(ctx)
            value = value / norm
            if clamp is not None:
                value = value.clamp(max=float(clamp))

            if term.kind == "reward":
                total = total + weight * value
            else:
                total = total - weight * value

            if hard is not None:
                hard_all = hard_all | hard
            if return_terms:
                term_values[name] = value
                term_info[name] = info

        score = torch.where(
            hard_all, torch.full_like(total, self.hard_score), total
        )
        if self.clip is not None:
            c = float(self.clip)
            score = score.clamp(min=-c, max=c)

        out = {"score": score, "hard": hard_all}
        if return_terms:
            out["terms"] = term_values
            out["info"] = term_info
        return out

    @torch.no_grad()
    def select(self, traj, batch):
        """返回最优候选的下标与完整打分结果。"""
        out = self.score(traj, batch)
        return out["score"].argmax(dim=-1), out
