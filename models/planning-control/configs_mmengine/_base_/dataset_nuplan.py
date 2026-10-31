# nuPlan 结构化窗口数据（data/nuplan_samples/，由 data/nuplan/nuplan_dataset.py 生成）
#
# 训练/验证按 val_ratio 切分（seed 固定），两者不重叠 —— 早期手写循环曾把
# eval 当成 train 的子集，这里从数据层就分开。
#
# cache_path 可以是单个 .pt，也可以是装分片 .pt 的目录（这里用目录：3,000 窗口
# 共 55 MB，超过托管平台 10 MiB/文件的限制，拆成 6 片各 8.7 MiB）。
data_root = 'data'
cache_path = 'data/nuplan_samples'
val_ratio = 0.15

train_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    # mmengine 默认对非 BaseDataset 用 pseudo_collate（返回 list），模型要张量
    collate_fn=dict(type='default_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='PlanningWindowDataset',
        cache_path=cache_path,
        split='train',
        val_ratio=val_ratio,
        seed=0,
    ),
)

val_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    collate_fn=dict(type='default_collate'),
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='PlanningWindowDataset',
        cache_path=cache_path,
        split='val',
        val_ratio=val_ratio,
        seed=0,
    ),
)

test_dataloader = val_dataloader
