# 100M 规模：d=768 / 12 heads / 14 个注意力块
#
# 参数账（实测 100,551,435）：
#   单个注意力块 @d=768 = 12d² + 13d = 7,087,872
#   14 块 = 99,230,208；非块部分（投影/位置编码/时间 MLP）= 1,321,227
# 分布：adapter 1+1、fusion 3、DiT 4 层（=8 块）、selector 1 → 1+1+3+8+1 = 14
model = dict(
    type='PlanningNet',
    d_model=768,
    n_heads=12,
    ffn_ratio=4,
    dropout=0.0,
    agent_layers=1,
    map_layers=1,
    navi_layers=0,
    fusion_layers=3,
    head_layers=4,        # DiT 去噪器层数（每层 = waypoint 自注意力 + 场景交叉注意力）
    selector_layers=1,
    infer=dict(num_steps=2, eta_eval=0.0),
    init_from=None,
    count_params=True,
)
