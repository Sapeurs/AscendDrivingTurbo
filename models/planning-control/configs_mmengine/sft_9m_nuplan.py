# Stage A：9M 对照组（形状与 checkpoints/v3_sft 完全一致）
_base_ = [
    './_base_/model_9m.py',
    './_base_/dataset_nuplan.py',
    './_base_/schedule_sft.py',
    './_base_/runtime.py',
]

work_dir = 'work_dirs/sft_9m_nuplan'
experiment_name = 'sft_9m_nuplan'
