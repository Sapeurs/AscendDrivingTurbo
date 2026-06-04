data_root = 'data/nuscenes/'
dataset_type = 'E2EDataset'
data_prefix = dict(img_path='samples', pts_path='samples')

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadPointsFromFile', load_dim=5, use_dim=4),
    dict(type='NormalizeImage', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
    dict(type='PadImage', size_divisor=32),
    dict(type='PackE2EInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadPointsFromFile', load_dim=5, use_dim=4),
    dict(type='NormalizeImage', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
    dict(type='PadImage', size_divisor=32),
    dict(type='PackE2EInputs'),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='nuscenes_infos_train.pkl',
        data_prefix=data_prefix,
        pipeline=train_pipeline,
        test_mode=False,
        filter_cfg=dict(min_num_instances=1),
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='nuscenes_infos_val.pkl',
        data_prefix=data_prefix,
        pipeline=val_pipeline,
        test_mode=True,
    ),
)

test_dataloader = val_dataloader
