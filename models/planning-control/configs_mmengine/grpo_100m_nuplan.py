# Stage B：100M 模型 + GRPO
# 用法（先用 Stage A 的权重初始化）：
#   python train_mmengine.py configs_mmengine/grpo_100m_nuplan.py \
#       --cfg-options model.init_from=work_dirs/sft_100m_nuplan/epoch_30.pth
_base_ = [
    './_base_/model_100m.py',
    './_base_/dataset_nuplan.py',
    './_base_/schedule_grpo.py',
    './_base_/runtime.py',
]

# GRPO 需要的额外开关（type 换成 PlanningNetGRPO，其余结构字段继承 model_100m）
model = dict(
    type='PlanningNetGRPO',
    d_model=768,
    n_heads=12,
    ffn_ratio=4,
    agent_layers=1,
    map_layers=1,
    fusion_layers=3,
    head_layers=4,
    selector_layers=1,
    infer=dict(num_steps=2, eta_eval=0.0),
    init_from=None,
    count_params=True,
    samples_per_anchor=4,     # 组内样本数（越大优势方差越小，但显存/时间线性增长）
    eta=1.0,                  # 探索噪声：η=1 才有采样方差
    exact_logp=True,          # 用 DDIM 后验精确似然（否则梯度方向系统性偏）
    il_coef=0.0,              # 混合 IL 项系数
    trunc_floor=-1.0,
)

work_dir = 'work_dirs/grpo_100m_nuplan'
experiment_name = 'grpo_100m_nuplan'
