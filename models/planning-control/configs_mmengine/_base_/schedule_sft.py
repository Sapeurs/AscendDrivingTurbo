# Stage A（截断扩散 IL）训练计划：优化器 / 学习率 / 循环
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=3e-4, weight_decay=0.01, betas=(0.9, 0.999)),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=True, begin=0, end=3),
    dict(type='CosineAnnealingLR', T_max=27, eta_min=1e-5, by_epoch=True, begin=3, end=30),
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=30, val_interval=1, dynamic_intervals=None)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

val_evaluator = dict(
    type='PlanningMetric',
    horizons=(1, 2, 4, 8),
    dt=0.5,
    with_reward=True,
)
test_evaluator = val_evaluator
