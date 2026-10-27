# 9M 对照组：与 v3_sft 完全一致的形状（8,865,803），用于跟 100M 对账
model = dict(
    type='PlanningNet',
    d_model=256,
    n_heads=8,
    ffn_ratio=4,
    dropout=0.0,
    agent_layers=1,
    map_layers=1,
    navi_layers=0,
    fusion_layers=4,
    head_layers=2,
    selector_layers=1,
    infer=dict(num_steps=2, eta_eval=0.0),
    init_from=None,
    count_params=True,
)
