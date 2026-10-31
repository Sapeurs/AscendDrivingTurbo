# Stage A：100M 模型在 nuPlan 上做截断扩散 IL
_base_ = [
    './_base_/model_100m.py',
    './_base_/dataset_nuplan.py',
    './_base_/schedule_sft.py',
    './_base_/runtime.py',
]

work_dir = 'work_dirs/sft_100m_nuplan'
experiment_name = 'sft_100m_nuplan'
