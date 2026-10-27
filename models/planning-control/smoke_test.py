"""Smoke test: 验证整条链路可构建、可前向、可反传、输出 shape 正确。

覆盖（DiffusionDrive v1+v2 落地版）：
    [1] 模型构建与参数量
    [2] 感知特征适配（各 adapter 输出 shape）
    [3] 场景 token 融合
    [4] 截断扩散 IL 训练前向（rec / smooth / intent BCE）
    [5] 反向传播（含零初始化输出头的梯度预热现象）
    [6] 推理（DDIM 2 步 × 8 锚点 + 硬否决 + 学习式选择，输出 4D 兼容下游）
    [7] 平滑性惩罚
    [8] reward 打分器行为（碰撞候选必须被硬否）
    [9] reward 打分可配置（权重 / 启用开关 / 文件覆盖 / 未知项报错 / 红灯）
    [10] 多候选决策策略（reward / prior / learned / veto_then_learned / none）
    [11] 逐步高斯策略 + 截断优势的数学正确性（v2 Eq5/Eq7/Eq10）
    [12] 2D 锚点库 + 截断扩散调度 + DDIM η 行为（v1 Eq3 / v2 §4.3）

运行： python smoke_test.py
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import get_config
from data.mock_dataset import get_mock_dataloader
from models.planning_model import PlanningControlModel, traj2d_to_4d
from reward.reward import RewardScorer

OK = "[OK]"


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main():
    torch.manual_seed(0)
    cfg = get_config()
    # 冒烟测试关掉模态 dropout，保证梯度探针可复现
    cfg.model.modality_dropout_p = 0.0
    device = torch.device("cpu")

    section("SMOKE TEST: Planning & Control (truncated diffusion, v1+v2)")

    # ---------------- [1] 构建 ----------------
    print("\n[1] Building model...")
    model = PlanningControlModel(cfg).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"    parameters: {n_param:,} ({n_param / 1e6:.2f}M)")
    assert n_param > 5_000_000, "参数量异常偏小"

    loader = get_mock_dataloader(num_samples=4, batch_size=2, cfg=cfg, shuffle=False)
    batch = next(iter(loader))

    # ---------------- [2] 适配器 ----------------
    print("\n[2] Perception adapters (输入由上游感知模块提供)...")
    tokens, mask = model.adapter(batch)
    print(f"    agents     {list(batch['agents'].shape)}  -> [B, N, T, F]")
    print(f"    map_lines  {list(batch['map_lines'].shape)}")
    print(f"    navi       {list(batch['navi'].shape)}")
    print(f"    ego        {list(batch['ego'].shape)}")
    print(f"    tokens     {list(tokens.shape)}  mask {list(mask.shape)}")
    assert tokens.shape[0] == batch["agents"].shape[0]
    assert tokens.shape[-1] == cfg.model.d_model
    assert mask.dtype == torch.bool

    # ---------------- [3] 融合 ----------------
    print("\n[3] Scene fusion...")
    fused = model.fusion(tokens, mask)
    print(f"    fused      {list(fused.shape)}  layers={cfg.model.fusion_layers}")
    assert fused.shape == tokens.shape
    assert torch.isfinite(fused).all(), "融合输出出现 NaN/Inf"

    # ---------------- [4] 训练前向 ----------------
    print("\n[4] forward_train (truncated diffusion IL, v1 Eq4)...")
    losses = model.forward_train(batch)
    for k, v in losses.items():
        print(f"    {k:<12} {v.item():.5f}")
    assert torch.isfinite(losses["total_loss"])
    assert losses["total_loss"].item() > 0
    assert losses["rec_loss"].item() > 0

    # ---------------- [5] 反传 ----------------
    print("\n[5] Backward...")
    # 输出头是零初始化：第一轮 offset == 0，只有输出层能拿到梯度（正常现象）
    losses["total_loss"].backward()
    out_grad = model.head.out.weight.grad
    assert out_grad is not None, "输出头没有梯度"
    print(f"    head.out.weight grad norm = {out_grad.norm().item():.6f}")
    assert out_grad.norm().item() > 0

    # 走一步优化器，打破零初始化，再验证上游模块确实能收到梯度
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()
    opt.zero_grad()
    losses = model.forward_train(batch)
    losses["total_loss"].backward()

    probes = {
        "adapter.agent.proj": model.adapter.agent.proj.weight,
        "adapter.map.proj": model.adapter.map.proj.weight,
        "fusion.blocks[0]": model.fusion.blocks[0].attn.q_proj.weight,
        "anchor.residual": model.anchor.residual,
        "head.traj_in": model.head.traj_in.weight,
        "head.blocks[0].attn": model.head.blocks[0].attn.q_proj.weight,
        "score_head": model.score_head.weight,
    }
    for name, p in probes.items():
        g = p.grad
        norm = 0.0 if g is None else g.norm().item()
        print(f"    {name:<24} grad = {norm:.6f}")
        assert g is not None and norm > 0, f"{name} 没有梯度，计算图可能被截断"

    # ---------------- [6] 推理 ----------------
    print(f"\n[6] Inference (DDIM {cfg.infer.num_steps} 步 × {cfg.model.num_anchors} 锚点, "
          f"select={cfg.infer.select_mode})...")
    # 用未扰动的模型做推理：上面那一步 Adam 会把可学习锚点推离车道，
    # 导致候选全部撞车，测不出选优逻辑。
    infer_model = PlanningControlModel(cfg).eval()
    scorer = RewardScorer(cfg)
    with torch.no_grad():
        results = infer_model.inference(batch, scorer=scorer)
    r = results[0]
    print(f"    traj       {list(r['traj'].shape)}  (4D 兼容下游 MPC/reward)")
    print(f"    traj_all   {list(r['traj_all'].shape)}")
    print(f"    scores     {list(r['scores'].shape)}  max={r['scores'].max().item():.3f}")
    assert r["traj"].shape == (cfg.model.traj_len, 4)
    assert r["traj_all"].shape == (cfg.model.num_anchors, cfg.model.traj_len, 4)
    assert r["scores"].shape == (cfg.model.num_anchors,)
    assert r["anchor_probs"].shape == (cfg.model.num_anchors,)
    assert torch.isfinite(r["traj_all"]).all()
    assert r["scores"].max().item() > scorer.hard_score, (
        "所有候选都撞车：锚点库或 reward 的 mask 处理有问题"
    )
    assert torch.allclose(r["traj"], r["traj_all"][r["scores"].argmax()]), "选中的不是最高分候选"

    # ---------------- [7] 平滑性 ----------------
    print("\n[7] Smoothness penalty reacts to a zigzag trajectory...")
    from models.loss import smoothness_penalty

    t_idx = torch.arange(cfg.model.traj_len)
    zigzag = torch.zeros(1, cfg.model.traj_len, 4)
    zigzag[0, :, 0] = t_idx.float() * 5.0                       # 前进
    zigzag[0, :, 1] = (t_idx % 2).float() * 2.0                 # 横向 ±2m 来回摆
    penalty = smoothness_penalty(zigzag, dt=cfg.model.traj_dt)
    print(f"    横向摆动轨迹的平滑惩罚 = {penalty.item():.3f}")
    assert penalty.item() > 0, "平滑项对来回摆动的轨迹没有反应"

    # ---------------- [8] reward 行为 ----------------
    print("\n[8] Reward scorer sanity (碰撞必须被硬否)...")
    t = cfg.model.traj_len
    xs = torch.linspace(0, 20, t)
    straight = torch.stack([xs, torch.zeros(t), torch.zeros(t), torch.ones(t)], dim=-1)  # [T,4]
    detour = straight.clone()
    detour[:, 1] = 4.0   # 偏出 4m：避开障碍物，但会吃到可行驶区域惩罚
    traj = torch.stack([straight, detour], dim=0).unsqueeze(0)  # [1,2,T,4]

    fake_batch = {
        "agent_boxes": torch.tensor([[[10.0, 0.0, 4.5, 1.9, 0.0]]]),          # 挡在直行路径上
        "lane_pts": torch.tensor([[[[-10.0, 0.0], [40.0, 0.0]]]]),            # [1,1,2,2]
        "navi": torch.tensor([[[0.0, 0.0, 60.0], [40.0, 0.0, 20.0]]]),        # [1,2,3]
        "speed_limit": torch.tensor([15.0]),
    }
    out = scorer.score(traj, fake_batch)
    print(f"    straight hard={bool(out['hard'][0, 0])}, score={out['score'][0, 0].item():.3f}")
    print(f"    detour   hard={bool(out['hard'][0, 1])}, score={out['score'][0, 1].item():.3f}")
    assert bool(out["hard"][0, 0]) is True, "直行穿过障碍物未被判定碰撞"
    assert bool(out["hard"][0, 1]) is False, "绕行候选被误判碰撞"
    assert out["score"][0, 0].item() < out["score"][0, 1].item(), "碰撞候选得分未低于安全候选"

    # ---------------- [9] reward 可配置性 ----------------
    print("\n[9] Reward configuration (weights / enable / file override)...")
    from reward.config import load_spec

    default_terms = set(scorer.terms)
    print(f"    启用分项 {len(default_terms)} 个: {sorted(default_terms)}")
    assert len(default_terms) >= 12, "分项太少"

    # 9.1 改权重应该改变总分
    base = scorer.score(traj, fake_batch)["score"]
    scorer.set_weight("progress", 20.0)
    boosted = scorer.score(traj, fake_batch)["score"]
    print(f"    progress 权重 1->20 后: {base[0, 1].item():.3f} -> {boosted[0, 1].item():.3f}")
    assert not torch.allclose(base, boosted), "改权重没有影响总分"
    scorer.set_weight("progress", 1.0)

    # 9.2 关掉某个分项后不再出现在 terms 里
    scorer.enable("center", False)
    out_off = scorer.score(traj, fake_batch)
    assert "center" not in out_off["terms"], "disable 之后分项仍然生效"
    scorer.enable("center", True)

    # 9.3 未知分项要报错并提示可选项
    try:
        from reward.reward import RewardScorer as _RS

        _RS(spec=load_spec(overrides={"terms": {"no_such_term": {"enabled": True}}}))
        raise AssertionError("未知分项没有报错")
    except KeyError as e:
        print(f"    未知分项报错正常: {str(e)[:48]}...")

    # 9.4 从 toml 文件覆盖（临时生成，避免依赖仓库里的示例文件）
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        toml_path = os.path.join(_td, "reward_override.toml")
        with open(toml_path, "w", encoding="utf-8") as _f:
            _f.write("[terms.collision]\nweight = 8.0\n")
        file_scorer = RewardScorer(spec_path=toml_path)
        w = file_scorer.weight("collision")
        print(f"    toml 覆盖生效: collision 权重 = {w}")
        assert w != scorer.weight("collision"), "toml 覆盖没有生效"

    # 9.5 红灯项
    red_batch = dict(fake_batch)
    red_batch["traffic_light"] = torch.tensor([1])       # 红灯
    red_batch["stop_line_x"] = torch.tensor([5.0])       # 停止线在 x=5
    red_out = scorer.score(traj, red_batch)
    print(f"    红灯 + 停止线: hard={red_out['hard'].tolist()}")
    assert bool(red_out["hard"][0, 0]) is True, "闯红灯未被硬否决"

    # ---------------- [10] 多候选决策策略 ----------------
    print("\n[10] Selection strategies (reward 不是必须的)...")
    from models.anchor_prior import ANCHOR_NAMES

    modes = ["reward", "prior", "learned", "veto_then_learned", "none"]
    with torch.no_grad():
        for mode in modes:
            res = infer_model.inference(batch, scorer=scorer, select=mode)[0]
            assert res["selected_by"] == mode
            assert res["traj_all"].shape == (
                cfg.model.num_anchors, cfg.model.traj_len, 4
            )
            assert res["scores"].shape == (cfg.model.num_anchors,)
            assert torch.isfinite(res["traj"]).all()
            best = int(res["scores"].argmax())
            name = ANCHOR_NAMES[best]
            extra = ""
            if mode == "veto_then_learned":
                rej = res["rejected"]
                assert rej is not None and rej.dtype == torch.bool
                assert not bool(rej[best]), "veto_then_learned 选中了被硬否决的候选"
                extra = f"  rejected={int(rej.sum())}/{rej.numel()}"
            print(f"    {mode:<17} -> [{best}] {name:<4} score={res['scores'][best].item():>8.3f}{extra}")

    # veto_then_learned 必须真的否决掉越界/碰撞候选（左转/右转锚点会压到可行驶区外）
    with torch.no_grad():
        vtl = infer_model.inference(batch, scorer=scorer, select="veto_then_learned")[0]
    assert vtl["rejected"].any(), "veto_then_learned 没有否决任何候选，规则层可能没生效"

    # ---------------- [11] 逐步高斯策略 + 截断优势数学 ----------------
    print("\n[11] Stepwise Gaussian policy / truncated advantage math (v2 Eq5/Eq7/Eq10)...")
    import torch.distributions as dist

    from models.grpo import shape_reward, truncate_advantage
    from models.policy import stepwise_log_prob
    from models.solver import trunc_steps

    head = model.head
    ab = model.alpha_bar
    b2, s, d = 2, 8, cfg.model.d_model
    scene = torch.randn(b2, s, d)
    mask2 = torch.ones(b2, s, dtype=torch.bool)
    x_prev = torch.randn(b2, cfg.model.traj_len, 2)
    x_t = torch.randn(b2, cfg.model.traj_len, 2)
    t_t = torch.tensor([4, 2])
    t_prev_t = torch.tensor([2, 0])
    anchor = torch.randn(b2, cfg.model.traj_len, 2)

    # 11.1 逐步 log π 必须与 torch.distributions 一致（否则 RL 梯度全错）
    logp, mu = stepwise_log_prob(
        x_prev, x_t, t_t, t_prev_t, anchor, scene, mask2, head, ab, eta=1.0
    )
    var = 1.0 * (1.0 - ab[t_t])                                # [B]
    manual = dist.Independent(
        dist.Normal(mu.detach(), var.sqrt()[:, None, None].expand_as(mu)), 2
    ).log_prob(x_prev)
    diff = (manual - logp).abs().max().item()
    print(f"    stepwise log_prob vs torch.distributions: max|diff| = {diff:.2e}")
    assert diff < 1e-3, "stepwise_log_prob 实现和标准高斯不一致"
    assert mu.requires_grad and logp.requires_grad, "策略 log π 没有梯度通道"

    # 11.2 截断优势（v2 Eq10）：碰撞 → -1，其余 max(0, z-score)
    rewards = torch.tensor([[[0.1, 1.0], [2.0, 3.0]]])          # [1, 2组, R=2]
    hard = torch.tensor([[[True, False], [False, False]]])
    adv, deg = truncate_advantage(rewards, hard, trunc_floor=-1.0)
    print(f"    截断优势: {adv[0].tolist()}")
    assert abs(adv[0, 0, 0].item() + 1.0) < 1e-5, "碰撞样本没有固定为 -1"
    assert (adv[0, 0, 1:].item() >= 0.0) and (adv[0, 1].min().item() >= 0.0), \
        "非碰撞样本出现负优势（应被 max(0,·) 截断）"

    # 11.3 REINFORCE 方向：优势为正时提高 log π 必须降低损失
    a3 = torch.tensor([[1.0, -0.5, 0.2, 0.0]])
    lp_good = 0.1 * a3
    lp_bad = -0.1 * a3
    l_good = -(lp_good * a3).mean()
    l_bad = -(lp_bad * a3).mean()
    print(f"    loss(优势↑概率↑)={l_good.item():+.4f} loss(反向)={l_bad.item():+.4f}")
    assert l_good.item() < l_bad.item(), "REINFORCE 目标方向反了"

    # 11.4 塑形边界
    raw = torch.tensor([[-100.0, 0.5, 1.0, 1.5]])
    hard4 = torch.tensor([[True, False, False, False]])
    shaped = shape_reward(raw, hard4, veto_reward=-1.0, scale=3.0)
    print(f"    极端分塑形后: {[round(v, 3) for v in shaped[0].tolist()]}")
    assert shaped.max() <= 1.0 and shaped.min() >= -1.0

    # 11.5 端到端：η=1 随机 DDIM 采样链 + 截断优势 + 逐步 log π 反传
    rb = next(iter(get_mock_dataloader(num_samples=2, batch_size=2, cfg=cfg, shuffle=False)))
    rl_model = PlanningControlModel(cfg)
    # 输出头 zero-init：先走一步假训练打破，否则首轮 out.weight=0，
    # 上游（traj_in/blocks）只能拿到 0 梯度，RL 回传探针测不出通道
    _pre = rl_model.forward_train(rb)["total_loss"]
    _pre.backward()
    torch.optim.AdamW(rl_model.parameters(), lr=1e-3).step()
    rl_model.zero_grad()
    traj_n, _, _, chain = rl_model.generate_modes(
        rb, eta=1.0, r_per_anchor=2, return_chain=True
    )
    assert traj_n.shape == (2, cfg.model.num_anchors * 2, cfg.model.traj_len, 2)
    traj_m4d = traj2d_to_4d(rl_model._denorm(traj_n))
    scorer2 = RewardScorer(cfg)
    out2 = scorer2.score(traj_m4d, rb)
    score_g = out2["score"].view(2, cfg.model.num_anchors, 2)
    hard_g = out2["hard"].view(2, cfg.model.num_anchors, 2)
    adv2, _ = truncate_advantage(score_g, hard_g, trunc_floor=-1.0)
    adv2 = adv2.reshape(-1)
    gamma = cfg.grpo.step_gamma
    logp2 = torch.zeros_like(adv2)
    for i, c in enumerate(chain):
        lp_i, _ = stepwise_log_prob(
            c["x_prev"], c["x_t"], c["t"], c["t_prev"], c["anchor"],
            c["scene"], c["scene_mask"], rl_model.head, rl_model.alpha_bar, eta=1.0,
        )
        logp2 = logp2 + (gamma ** i) * lp_i
    loss_rl = -(logp2 / len(chain) * adv2).mean()
    loss_rl.backward()
    g_out = rl_model.head.out.weight.grad
    g_traj_in = rl_model.head.traj_in.weight.grad
    print(f"    端到端 RL 反传: head.out grad = {g_out.norm().item():.6f}, "
          f"head.traj_in grad = {g_traj_in.norm().item():.6f}")
    assert g_out is not None and g_out.norm().item() > 0, "RL 损失没有反传到去噪器输出头"
    assert g_traj_in is not None and g_traj_in.norm().item() > 0, "RL 没有反传到轨迹输入投影"
    rl_model.zero_grad()

    # ---------------- [12] 锚点库 + 截断扩散调度 + DDIM η 行为 ----------------
    print(f"\n[12] 2D anchors + truncated diffusion schedule + DDIM η behavior "
          f"({cfg.model.traj_len * cfg.model.traj_dt:.0f}s @ {1 / cfg.model.traj_dt:.0f}Hz)...")
    from models.anchor_prior import ANCHOR_NAMES, build_default_anchors
    from models.solver import alpha_bar_schedule, ddim_sample_steps, ddim_step, forward_diffuse

    # 12.1 2D 锚点几何
    anchors_m = build_default_anchors(cfg.model.traj_len, cfg.model.traj_dt, 1.0)  # 米制
    assert anchors_m.shape == (cfg.model.num_anchors, cfg.model.traj_len, 2)
    assert len(ANCHOR_NAMES) == cfg.model.num_anchors

    print(f"    {'anchor':<8}{'end_x':>9}{'end_y':>9}")
    for i, name in enumerate(ANCHOR_NAMES):
        end = anchors_m[i, -1]
        print(f"    {name:<8}{end[0]:>9.1f}{end[1]:>9.1f}")

    # 所有锚点从原点附近出发，且 x 单调递增（不允许倒退）
    assert (anchors_m[:, 1:, 0] > anchors_m[:, :-1, 0]).all(), "锚点出现横向或倒退"
    # 2D → 4D 后 sin/cos 必须是单位向量（traj2d_to_4d 的差分航向自洽）
    anchors4d = traj2d_to_4d(anchors_m)
    norm2 = anchors4d[..., 2] ** 2 + anchors4d[..., 3] ** 2
    assert torch.allclose(norm2, torch.ones_like(norm2), atol=1e-5), "sin/cos 归一化被破坏"

    idx = {n: i for i, n in enumerate(ANCHOR_NAMES)}
    assert anchors_m[idx["直行"], -1, 0] > 60, "8s 直行距离不合理"
    assert abs(anchors_m[idx["直行"], -1, 1]) < 0.5, "直行锚点有横向漂移"
    assert anchors_m[idx["左转"], -1, 1] > 10, "左转锚点没转过去"
    assert anchors_m[idx["右转"], -1, 1] < -10, "右转锚点没转过去"
    assert abs(anchors_m[idx["左变道"], -1, 1] - 3.5) < 0.1, "左变道横移量不对"
    assert abs(anchors_m[idx["右变道"], -1, 1] + 3.5) < 0.1, "右变道横移量不对"
    assert anchors_m[idx["减速"], -1, 0] < anchors_m[idx["直行"], -1, 0], "减速锚点比直行还远"
    assert anchors_m[idx["加速"], -1, 0] < anchors_m[idx["直行"], -1, 0], "加速锚点应更近（初速低）"

    # 12.2 截断扩散调度
    T_total = cfg.model.T_total
    ab12 = alpha_bar_schedule(T_total)
    assert abs(ab12[0].item() - 1.0) < 1e-6, "alpha_bar[0] 应为 1"
    assert (ab12[1:] < ab12[:-1]).all(), "alpha_bar 应严格递减"
    assert ab12[-1].item() > 0, "alpha_bar 末项被推成负值"
    T_trunc = trunc_steps(T_total, cfg.model.trunc_tau)
    assert T_trunc == max(1, math.ceil(cfg.model.trunc_tau * T_total))
    print(f"    alpha_bar: [{ab12[0].item():.4f} -> {ab12[-1].item():.4f}], "
          f"T_total={T_total}, T_trunc={T_trunc}")

    # 12.3 前向加噪（v1 Eq3）：t=0 应回到锚点，t=T 是高噪声
    a1 = anchors_m[idx["直行"]].unsqueeze(0) / cfg.model.traj_scale      # [1,T,2] 归一化
    t0 = torch.tensor([0])
    x0 = forward_diffuse(a1, t0, ab12)
    assert torch.allclose(x0, a1, atol=1e-5), "t=0 加噪未回到锚点"

    # 12.4 DDIM η 行为（v2 §4.3）：η=0 确定性，η=1 随机
    t_now, t_next = 4, 2
    x0p = torch.randn_like(a1)
    xa = ddim_step(a1.clone(), t_now, t_next, x0p, ab12, eta=0.0)
    xb = ddim_step(a1.clone(), t_now, t_next, x0p, ab12, eta=0.0)
    assert torch.allclose(xa, xb, atol=1e-6), "η=0 的 DDIM 步不确定"
    torch.manual_seed(1)
    xc = ddim_step(a1.clone(), t_now, t_next, x0p, ab12, eta=1.0)
    torch.manual_seed(2)
    xd = ddim_step(a1.clone(), t_now, t_next, x0p, ab12, eta=1.0)
    assert not torch.allclose(xc, xd, atol=1e-4), "η=1 的 DDIM 步没有随机性"
    print("    DDIM: η=0 确定性 ✓  η=1 随机探索 ✓")

    # 12.5 推理步表（编译期写死）
    assert ddim_sample_steps(4, 2) == [4, 2, 0], "T_trunc=4, 2 步的步表不对"
    assert ddim_sample_steps(4, 1) == [4, 0], "T_trunc=4, 1 步的步表不对"

    print("\n" + "=" * 68)
    print(f"ALL TESTS PASSED {OK}")
    print("=" * 68)


if __name__ == "__main__":
    main()
