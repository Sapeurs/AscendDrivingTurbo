# 运行时默认配置：Runner / 日志 / 断点 / 随机性
# 注册表直接用 mmengine 根表（见 models/mmengine_api.py 顶部说明），所以 scope 保持 mmengine
default_scope = 'mmengine'

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'),
)

randomness = dict(seed=0, deterministic=False)
log_level = 'INFO'
log_processor = dict(by_epoch=True, window_size=10)

load_from = None
resume = False

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='Visualizer', vis_backends=vis_backends, name='visualizer')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=2,
        save_best='plan/l2_sel@8s',
        rule='less',
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)
