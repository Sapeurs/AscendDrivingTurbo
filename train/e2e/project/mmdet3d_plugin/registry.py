"""E2E 训练框架注册表定义。

该模块定义了框架使用的所有自定义注册表，继承自 MMEngine 的根注册表。
注册表用于管理和构建框架中的各种组件，包括模型、数据集、钩子、变换等。

注册表列表:
    - MODELS: 模型注册表，用于注册和构建所有模型组件
    - DATASETS: 数据集注册表，用于注册和构建数据集
    - HOOKS: 钩子注册表，用于注册和构建训练钩子
    - TRANSFORMS: 变换注册表，用于注册和构建数据变换
    - METRICS: 指标注册表，用于注册和构建评估指标
    - RUNNERS: Runner 注册表，用于注册和构建训练 Runner
"""
from mmengine.registry import Registry, DATASETS as MMENGINE_DATASETS
from mmengine.registry import HOOKS as MMENGINE_HOOKS
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmengine.registry import TRANSFORMS as MMENGINE_TRANSFORMS
from mmengine.registry import METRICS as MMENGINE_METRICS
from mmengine.registry import RUNNERS as MMENGINE_RUNNERS

DATASETS = Registry('dataset', parent=MMENGINE_DATASETS, locations=['project.mmdet3d_plugin.dataset'])
HOOKS = Registry('hook', parent=MMENGINE_HOOKS, locations=['project.mmdet3d_plugin.engine.hooks'])
MODELS = Registry('model', parent=MMENGINE_MODELS, locations=['project.mmdet3d_plugin.models'])
TRANSFORMS = Registry('transform', parent=MMENGINE_TRANSFORMS, locations=['project.mmdet3d_plugin.dataset.transforms'])
METRICS = Registry('metric', parent=MMENGINE_METRICS, locations=['project.mmdet3d_plugin.evaluation'])
RUNNERS = Registry('runner', parent=MMENGINE_RUNNERS, locations=['project.mmdet3d_plugin.engine.runners'])
