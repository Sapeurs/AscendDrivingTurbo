_base_ = [
    '../_base_/default_runtime.py',
    './model.py',
]

default_scope = 'e2e'
runner_type = 'E2ERunner'

train_dataloader = dict(
    MoTask=dict(
        batch_size=2,
        num_workers=4,
        persistent_workers=True,
        sampler=dict(type='DefaultSampler', shuffle=True),
        dataset=dict(
            type='E2EDataset',
            data_root='data/nuscenes/',
            ann_file='nuscenes_infos_train.pkl',
            data_prefix=dict(img_path='samples', pts_path='samples'),
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='NormalizeImage', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
                dict(type='PadImage', size_divisor=32),
                dict(type='PackE2EInputs'),
            ],
            test_mode=False,
        ),
    ),
    OccTask=dict(
        batch_size=2,
        num_workers=4,
        persistent_workers=True,
        sampler=dict(type='DefaultSampler', shuffle=True),
        dataset=dict(
            type='E2EDataset',
            data_root='data/nuscenes/',
            ann_file='nuscenes_infos_train.pkl',
            data_prefix=dict(img_path='samples', pts_path='samples'),
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='NormalizeImage', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
                dict(type='PadImage', size_divisor=32),
                dict(type='PackE2EInputs'),
            ],
            test_mode=False,
        ),
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='E2EDataset',
        data_root='data/nuscenes/',
        ann_file='nuscenes_infos_val.pkl',
        data_prefix=dict(img_path='samples', pts_path='samples'),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='NormalizeImage', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='PadImage', size_divisor=32),
            dict(type='PackE2EInputs'),
        ],
        test_mode=True,
    ),
)

val_evaluator = dict(type='E2EMetric')

test_dataloader = val_dataloader
test_evaluator = val_evaluator

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01, fused=True),  # fused=True 提升 CUDA 训练性能
    clip_grad=dict(max_norm=35, norm_type=2),
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.33333333,
        by_epoch=True,
        begin=0,
        end=5,
        convert_to_iter_based=True,
    ),
    dict(
        type='CosineAnnealingLR',
        begin=5,
        T_max=20,
        end=20,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]

train_cfg = dict(type='MultiTaskTrainLoop', max_epochs=20, val_interval=1)
val_cfg = dict()
test_cfg = dict()

custom_hooks = [
    dict(type='GradNormHook', log_interval=100),
]
