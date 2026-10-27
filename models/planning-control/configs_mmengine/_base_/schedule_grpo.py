# Stage B（GRPO）训练计划：更小的学习率 + 迭代式循环
#
# 与 Stage A 的差别：
#   - IterBasedTrainLoop（RL 的「一个 epoch」没有意义，按迭代数算）
#   - lr 小得多：logπ 已按维度归一后，实测 5e-7 才能保持中性
#   - 关闭 warmup/cosine（RL 用恒定 lr 更容易复现）
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=5e-7, weight_decay=0.0, betas=(0.9, 0.999)),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

param_scheduler = []
train_cfg = dict(type='IterBasedTrainLoop', max_iters=200, val_interval=50)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

val_evaluator = dict(type='PlanningMetric', horizons=(1, 2, 4, 8), dt=0.5,
                     with_reward=True)
test_evaluator = val_evaluator
