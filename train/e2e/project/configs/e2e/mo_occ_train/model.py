_base_ = [
    '../../task/bev/mo_task.py',
    '../../task/bev/occ_task.py',
]

default_scope = 'e2e'

shared_modules = dict(
    image_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
    ),
    bev_encoder=dict(
        type='BEVFormerEncoder',
        num_layers=6,
        return_intermediate=True,
    ),
)

model = dict(
    type='E2EBaseModel',
    shared_modules=shared_modules,
    tasks=[
        dict(
            type='MoTask',
            dataloader=_base_[0].mo_task_dataloader,
            **_base_[0].mo_task,
            image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone'),
            bev_encoder=dict(type='BEVFormerEncoder', shared=True, shared_name='bev_encoder'),
        ),
        dict(
            type='OccTask',
            dataloader=_base_[1].occ_task_dataloader,
            **_base_[1].occ_task,
            image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone'),
            bev_encoder=dict(type='BEVFormerEncoder', shared=True, shared_name='bev_encoder'),
        ),
    ],
    data_preprocessor=dict(
        type='E2EDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_size_divisor=32,
    ),
)
