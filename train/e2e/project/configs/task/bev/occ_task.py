_base_ = [
    '../../feat/common/resnet50.py',
    '../../feat/bev/bevformer_encoder.py',
    '../../head/bev/occ_head.py',
]

occ_task = dict(
    type='OccTask',
    image_backbone=_base_[0].image_backbone,
    bev_encoder=_base_[1].bev_encoder,
    heads=dict(
        occ_head=_base_[2].occ_head,
    ),
    task_loss_weight=dict(
        occ=1.0,
    ),
)

occ_task_dataloader = dict(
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
)
