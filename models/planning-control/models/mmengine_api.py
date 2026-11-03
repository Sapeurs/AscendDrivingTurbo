# -*- coding: utf-8 -*-
"""MMEngine 集成层：Registry + Dataset + BaseModel 包装 + Metric。

设计原则：**不侵入** `models/` 里已有的类。`PlanningControlModel` 仍然只吃
`cfg` dataclass；本文件只是把它包成 MMEngine 认识的 `BaseModel`，
并让「宽度 / 各子模块层数」通过配置文件传入。

用法：
    python train_mmengine.py configs_mmengine/sft_100m_nuplan.py
"""

import dataclasses
import glob
import os
import sys

import torch
from mmengine.evaluator import BaseMetric
from mmengine.model import BaseModel
# 注册表：直接复用 mmengine 的根注册表（scope = 'mmengine'）。
#
# 试过 `Registry('model', scope='planning_control')`：它只记录 scope 名，不会在根
# 注册表下建出 scope 子表，default_scope 解析不到，build 时报
# "PlanningNet is not in the mmengine::model registry"；手工建 scope 子表又会和
# mmengine 内部预建的树冲突（AssertionError: scope ... exists）。
# 独立项目直接进根表最稳，配置里也不需要写 scope 前缀。
from mmengine.registry import DATASETS as MODELS_DATASETS  # noqa: E402
from mmengine.registry import METRICS as MODELS_METRICS    # noqa: E402
from mmengine.registry import MODELS as MODELS_MODELS      # noqa: E402

MODELS = MODELS_MODELS
DATASETS = MODELS_DATASETS
METRICS = MODELS_METRICS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import get_config                              # noqa: E402
from models.planning_model import PlanningControlModel, traj2d_to_4d  # noqa: E402


# --------------------------------------------------------------------------- #
# 配置：把配置文件里的扁平字段写回 dataclass，保证「一个地方定义默认值」
# --------------------------------------------------------------------------- #
def build_cfg(model_fields=None, infer=None, reward=None, grpo=None):
    """构造完整 dataclass 配置，并用传入字段覆盖其中的 ModelConfig。"""
    cfg = get_config()
    model_fields = dict(model_fields or {})
    valid = {f.name for f in dataclasses.fields(cfg.model)}
    unknown = set(model_fields) - valid
    if unknown:
        raise KeyError(f"未知的模型字段 {sorted(unknown)}；可选 {sorted(valid)}")
    for k, v in model_fields.items():
        setattr(cfg.model, k, v)
    for name, patch in (("infer", infer), ("reward", reward), ("grpo", grpo)):
        if not patch:
            continue
        sub = getattr(cfg, name)
        for k, v in patch.items():
            if not hasattr(sub, k):
                raise KeyError(f"cfg.{name} 没有字段 {k}")
            setattr(sub, k, v)
    return cfg


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
def load_cache(cache_path):
    """读窗口缓存，返回 `list[dict]`。

    支持两种形态：
      * 单个 `.pt`：`torch.load` 整份
      * 目录：按文件名排序读其中的 `*.pt` 再拼接（分片缓存）

    分片是为了过代码托管平台的单文件体积限制（本仓库远端是 10 MiB/文件），
    `data/nuplan_samples/part-00.pt … part-05.pt` 每片 500 窗口。
    分片顺序按文件名排序，所以命名必须零填充。
    """
    if os.path.isdir(cache_path):
        parts = sorted(glob.glob(os.path.join(cache_path, "*.pt")))
        if not parts:
            raise FileNotFoundError(f"缓存目录里没有 .pt：{cache_path}")
        out = []
        for p in parts:
            out.extend(torch.load(p, map_location="cpu", weights_only=False))
        return out
    return torch.load(cache_path, map_location="cpu", weights_only=False)


@DATASETS.register_module()
class PlanningWindowDataset(torch.utils.data.Dataset):
    """把 `data/*_samples.pt`（per-sample dict 的 list）切成 train / val。

    Args:
        cache_path: `.pt` 缓存，或装分片 `.pt` 的目录（nuplan_dataset.py / prepare_ngsim 生成）
        split: 'train' | 'val'
        val_ratio: 验证集比例（按样本数切，固定 seed，保证 train/val 不重叠）
        num_samples: 只取前 N 条（调试用，None = 全量）
        seed: 切分种子
    """

    KEYS = ("agents", "agent_mask", "agent_future", "agent_boxes", "map_lines",
            "map_mask", "navi", "ego", "speed_limit", "gt_traj")

    def __init__(self, cache_path, split="train", val_ratio=0.15,
                 num_samples=None, seed=0):
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"缓存不存在：{cache_path}")
        samples = load_cache(cache_path)
        n = len(samples)
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
        if split == "train":
            order = idx[n_val:]
        elif split == "val":
            order = idx[:n_val]
        else:                                     # 'all'：不切分（快速验证用）
            order = idx
        if num_samples:
            order = order[:num_samples]
        self.samples = [samples[i] for i in order]
        self.split = split
        # mmengine 的 build_dataloader 在 dataset 没有 collate_fn 属性时会退回
        # pseudo_collate（返回 list 而不是堆叠的 tensor），模型就拿不到张量。
        from torch.utils.data.dataloader import default_collate
        self.collate_fn = default_collate

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return {k: s[k] for k in self.KEYS if k in s}


# --------------------------------------------------------------------------- #
# 模型包装
# --------------------------------------------------------------------------- #
@MODELS.register_module()
class PlanningNet(BaseModel):
    """Stage A（截断扩散 IL）的 MMEngine 包装。

    所有 ModelConfig 字段都可以直接写在配置的 `model=dict(...)` 里，
    例如 `d_model=768, n_heads=12, fusion_layers=3, head_layers=4`。
    """

    def __init__(self, infer=None, reward=None, init_from=None,
                 count_params=False, **model_fields):
        super().__init__()
        self.cfg = build_cfg(model_fields, infer=infer, reward=reward)
        self.model = PlanningControlModel(self.cfg)
        self._scorer = None
        if init_from:
            self.load_pretrained(init_from)
        if count_params:
            self.print_param_table()

    # ---------------- 权重 ----------------
    def load_pretrained(self, path, strict=False):
        """加载 Stage A 权重（MMEngine 训练产物或 `torch.save(state_dict())`）。

        两种来源的键名前缀不同，都要抹掉才能对上 `self.model`（PlanningControlModel）：
          - MMEngine Runner 存盘：`model.adapter.*`（外壳 PlanningNet.model 这一层）
          - DataParallel：`module.adapter.*`
          - 手写循环 / 裸 state_dict：`adapter.*`（原样使用）
        """
        sd = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
        fixed = {}
        for k, v in sd.items():
            for prefix in ("module.", "model."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            fixed[k] = v
        # 交给 PlanningControlModel 的 load_state_dict：它带旧 ckpt 的键名映射
        # （selector.cross.* → selector.blocks.*）。若走 PlanningNet.load_state_dict，
        # 会绕开这个 override，旧权重会整块对不上。
        missing, unexpected = self.model.load_state_dict(fixed, strict=strict)
        print(f"[PlanningNet] 载入 {path}：缺失 {len(missing)} / 多余 {len(unexpected)}")
        return missing, unexpected

    def print_param_table(self):
        total = sum(p.numel() for p in self.parameters())
        print(f"[PlanningNet] 总参数 {total:,} ({total / 1e6:.2f} M)")
        for name in ("adapter", "fusion", "head", "selector"):
            sub = getattr(self.model, name, None)
            if sub is None:
                continue
            n = sum(p.numel() for p in sub.parameters())
            print(f"  {name:<10}{n:>13,}{n / total:>8.1%}")

    # ---------------- 前向 ----------------
    def forward(self, batch, mode="loss"):
        if mode == "loss":
            return self.model.forward_train(batch)
        if mode in ("predict", "tensor"):
            return self.predict_traj(batch)
        raise ValueError(f"未知 mode {mode}")

    def _scorer_obj(self):
        """规则打分器（懒加载）：veto_then_learned 选择需要它。"""
        if self._scorer is None:
            from reward.reward import RewardScorer
            self._scorer = RewardScorer(self.cfg)
        return self._scorer

    @torch.no_grad()
    def predict_traj(self, batch):
        """走部署同款决策路径（cfg.infer.select_mode，默认 veto_then_learned）。

        之前这里直接用 selector logits argmax，绕过了规则硬否决门禁，验证出来的
        L2 和 inference.py 的部署数值对不上（同样的权重，14.5 m vs 8.7 m）。
        现在统一走 `model.inference()`，val 指标才和部署口径一致。
        """
        mode = getattr(self.cfg.infer, "select_mode", "veto_then_learned")
        scorer = self._scorer_obj() if mode.startswith("veto") else None
        res = self.model.inference(batch, scorer=scorer)
        all_xy = torch.stack([r["traj_all"][..., :2] for r in res])   # [B,M,T,2]
        sel = torch.stack([r["traj"][..., :2] for r in res])          # [B,T,2]
        return all_xy, sel

    # ---------------- 训练 / 验证 ----------------
    def train_step(self, data, optim_wrapper):
        out = self.forward(data, mode="loss")
        loss = out["total_loss"]
        optim_wrapper.update_params(loss)
        logs = {k: v.detach() for k, v in out.items() if torch.is_tensor(v) and v.numel() == 1}
        logs["loss"] = loss.detach()
        return logs

    def val_step(self, data):
        xy, sel = self.predict_traj(data)
        gt = data["gt_traj"][..., :2].detach()                # [B,T,2] 米
        return [{"pred": xy[i].cpu(), "pred_sel": sel[i].cpu(), "gt": gt[i].cpu()}
                for i in range(xy.shape[0])]


# --------------------------------------------------------------------------- #
# Stage B：GRPO（锚点内组相对优势）
# --------------------------------------------------------------------------- #
@MODELS.register_module()
class PlanningNetGRPO(PlanningNet):
    """Stage B 的 MMEngine 包装：`train_step` 里做「采样 → 打分 → 优势 → 策略梯度」。

    与早期手写循环的差异只在于「谁驱动循环」：这里由 MMEngine 的
    `IterBasedTrainLoop` 驱动，优化器/梯度裁剪/日志/断点全部走 Runner。
    算法细节沿用已经修好的三条：
      1. logπ 按 dim 归一（否则梯度大两个数量级）；
      2. 去噪链折扣 γ^{n-1-i}（最后一步权重最大）；
      3. exact_logp=True 用 DDIM 后验的精确高斯（否则均值≠采样均值，方向会错）。
    """

    def __init__(self, samples_per_anchor=4, eta=1.0, exact_logp=True,
                 il_coef=0.0, trunc_floor=-1.0, step_gamma=None, **kwargs):
        super().__init__(**kwargs)
        self.samples_per_anchor = samples_per_anchor
        self.eta = eta
        self.exact_logp = exact_logp
        self.il_coef = il_coef
        self.trunc_floor = trunc_floor
        self.step_gamma = step_gamma if step_gamma is not None else self.cfg.grpo.step_gamma

    def _scorer_obj(self):
        """规则打分器（懒加载）：veto_then_learned 与 GRPO 打分都要它。"""
        return PlanningNet._scorer_obj(self)

    def train_step(self, data, optim_wrapper):
        from models.grpo import truncate_advantage
        from models.policy import stepwise_log_prob, stepwise_log_prob_ddim
        from models.rollout import rollout

        r = self.samples_per_anchor
        roll = rollout(self.model, self._scorer_obj(), data, r, self.eta, self.cfg)
        b, mr = roll["shaped"].shape
        m = mr // r
        score_g = roll["shaped"].view(b, m, r).mean(dim=-1)
        hard_g = roll["hard"].view(b, m, r).any(dim=-1) if roll["hard"] is not None else None
        adv, degen = truncate_advantage(score_g, hard_g, trunc_floor=self.trunc_floor)
        adv = adv.unsqueeze(-1).expand(-1, -1, r).reshape(-1)

        chain = roll["chain"]
        n_steps = len(chain)
        ab = self.model.alpha_bar
        fn = stepwise_log_prob_ddim if self.exact_logp else stepwise_log_prob
        logp_total = torch.zeros_like(adv)
        for i, c in enumerate(chain):
            lp, _ = fn(c["x_prev"], c["x_t"], c["t"], c["t_prev"], c["anchor"],
                       c["scene"], c["scene_mask"], self.model.head, ab, eta=self.eta)
            logp_total = logp_total + (self.step_gamma ** (n_steps - 1 - i)) * lp

        numel = n_steps * self.model.mc.traj_len * self.model.mc.traj_dim
        rl_loss = -((logp_total / numel) * adv.detach()).mean()

        loss = rl_loss
        logs = {"loss": rl_loss.detach(), "rl_loss": rl_loss.detach(),
                "reward": roll["score"].mean().detach()}
        if torch.is_tensor(degen):          # [B, M] 组内无差异标记 → 取均值才能进日志
            logs["degen"] = degen.float().mean().detach()
        if self.il_coef > 0:
            il = self.model.forward_train(data)["total_loss"]
            loss = loss + self.il_coef * il
            logs["il_loss"] = il.detach()

        optim_wrapper.update_params(loss)
        return logs


# --------------------------------------------------------------------------- #
# 验证指标
# --------------------------------------------------------------------------- #
@METRICS.register_module()
class PlanningMetric(BaseMetric):
    """L2（选择器选中 / 全候选最优）+ 规则 reward + 硬否决率。

    口径与早期手写循环的 evaluate() 一致，方便跟历史数字对账。
    """

    default_prefix = "plan"

    def __init__(self, horizons=(1, 2, 4, 8), dt=0.5, with_reward=True,
                 collect_device="cpu", prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.horizons = horizons
        self.dt = dt
        self.with_reward = with_reward
        self._scorer = None

    def process(self, data_batch, data_samples):
        n = len(data_samples)
        for i, ds in enumerate(data_samples):
            gt = ds["gt"]
            item = {}
            for h in self.horizons:
                k = max(1, int(round(h / self.dt))) - 1          # 第 h 秒对应索引
                k = min(k, gt.shape[0] - 1)
                item[f"l2_sel@{h}s"] = float(
                    (ds["pred_sel"][: k + 1] - gt[: k + 1]).norm(dim=-1).mean())
                item[f"l2_best@{h}s"] = float(
                    (ds["pred"][:, : k + 1] - gt[None, : k + 1]).norm(dim=-1).mean(-1).min())
            if self.with_reward:
                if self._scorer is None:
                    from reward.reward import RewardScorer
                    self._scorer = RewardScorer(get_config())
                # 2D 米制 → 4D（sinψ/cosψ 由相邻点差分反算），reward 只吃 4D
                pred4 = traj2d_to_4d(ds["pred_sel"])[None, None]   # [1,1,T,4]
                one = {}
                for k, v in data_batch.items():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
                        one[k] = v[i:i + 1]
                    else:
                        one[k] = v
                out = self._scorer.score(pred4, one)
                item["reward"] = float(out["score"].reshape(-1)[0])
                item["hard"] = float(out["hard"].reshape(-1)[0])
            self.results.append(item)

    def compute_metrics(self, results):
        if not results:
            return {}
        keys = results[0].keys()
        out = {k: sum(r[k] for r in results) / len(results) for k in keys}
        return out
