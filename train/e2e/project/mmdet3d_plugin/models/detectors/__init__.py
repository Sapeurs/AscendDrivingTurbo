"""检测器模块。

该模块实现了 E2E 训练框架的核心检测器/模型类。

包含的检测器:
    - E2EBaseModel: E2E 基础模型类，支持多任务组合训练，每次 forward/loss 只处理一个任务
    - TaskModel: Task 模型类，封装单个任务的完整模型结构
"""
from .e2e_base_model import E2EBaseModel
from .task_model import TaskModel

__all__ = ['E2EBaseModel', 'TaskModel']
