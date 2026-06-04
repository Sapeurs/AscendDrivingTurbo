# Tasks: E2E 训练框架

## 1. 项目结构设置
- [x] 创建 `openspec/` 目录结构
- [x] 创建 `openspec/project.md`
- [x] 创建 `openspec/AGENTS.md`
- [x] 创建 `openspec/changes/add-e2e-training-framework/proposal.md`
- [x] 创建 `openspec/changes/add-e2e-training-framework/tasks.md`
- [x] 创建 `openspec/changes/add-e2e-training-framework/specs/e2e-training-framework/spec.md`

## 2. 目录结构创建
- [x] 创建 `tools/` 目录（训练/测试脚本）
- [x] 创建 `project/` 目录
- [x] 创建 `project/configs/` 目录结构（feat、head、task、dataloader、_base_、e2e）
- [x] 创建 `project/configs/e2e/` 目录结构（每个训练配置一个子目录，包含 model.py 和 entry.py）
- [x] 创建 `project/configs/head/map/` 和 `project/configs/head/pnc/` 目录
- [x] 创建 `project/mmdet3d_plugin/` 目录结构
- [x] 创建 `project/mmdet3d_plugin/dataset/` 目录（包含 e2e_dataset.py, e2e_data_sample.py）
- [x] 创建 `project/mmdet3d_plugin/engine/dataloader/`、`runner/`、`hooks/`、`loops/` 目录
- [x] 创建 `project/mmdet3d_plugin/models/` 目录（backbones、necks、dense_heads、layers、detectors）
- [x] 创建 `project/mmdet3d_plugin/loss/` 目录
- [x] 创建 `test/` 目录

## 3. 核心框架
- [x] 创建注册表定义（MODELS、DATASETS、HOOKS、TRANSFORMS、METRICS、RUNNERS）
- [x] 创建 `E2EDataSample` 数据结构（位于 `dataset/` 目录下）

## 4. 训练入口点
- [x] 创建 `tools/train.py` 集成 MMEngine Runner
- [x] 创建 `tools/dist_train.sh` 多节点训练脚本
- [x] 创建 `tools/slurm_train.sh` Slurm 训练脚本

## 5. 模型实现 (mmdet3d_plugin/models/)
- [x] 创建 `detectors/e2e_base_model.py` 支持单任务前向传播的 E2EBaseModel
- [x] 创建 `detectors/task_model.py` 包含单个 Task 模型封装，支持共享模块
- [x] 创建 `backbones/` 目录实现 image_backbone, bev_encoder, pv_encoder, lidar_encoder
- [x] 创建 `necks/` 目录实现特征融合 Neck
- [x] 创建 `dense_heads/` 目录实现 mo_head, map_head, pnc_head, simulation_score_head, occ_head, cyc2d_head, lidar_land_head
- [x] 创建 `layers/` 目录实现基础网络层（注意力机制、Transformer 层等）
- [x] 创建 `data_preprocessor.py` 包含 E2EDataPreprocessor

## 6. 数据集实现 (mmdet3d_plugin/dataset/)
- [x] 创建 `e2e_dataset.py` 包含 E2EDataset 类
- [x] 创建 `e2e_data_sample.py` 包含 E2EDataSample 类（数据结构属于 dataset 功能范围）
- [x] 创建 `transforms/` 目录包含数据加载和格式化变换

## 7. 引擎组件 (mmdet3d_plugin/engine/)
- [x] 创建 `dataloader/multi_task_dataloader.py` 实现 MultiTaskDataLoader
- [x] 重写 `build_dataloader` 返回 MultiTaskDataLoader
- [x] 创建 `runner/custom_runner.py` 包含自定义 Runner
- [x] 创建 `loops/multi_task_loop.py` 重写 EpochBasedTrainLoop.run_epoch 支持多任务轮流训练
- [x] 创建自定义钩子（可视化、梯度监控、权重迁移、内存检查）

## 8. 损失函数实现 (mmdet3d_plugin/loss/)
- [x] 创建损失函数目录（FocalLoss、SmoothL1Loss）

## 9. 示例配置
- [x] 创建 `configs/feat/common/resnet50.py`
- [x] 创建 `configs/feat/bev/bevformer_encoder.py`
- [x] 创建 `configs/head/bev/mo_head.py`, `map_head.py`, `pnc_head.py`, `simulation_score_head.py`, `occ_head.py`
- [x] 创建 `configs/head/pv/cyc2d_head.py`
- [x] 创建 `configs/head/lidar/lidar_land_head.py`
- [x] 创建 `configs/head/map/` 地图头配置
- [x] 创建 `configs/head/pnc/` 规控头配置
- [x] 创建 `configs/task/bev/mo_task.py` (组合 image_backbone + bev_encoder + mo_head + map_head + pnc_head + simulation_score_head)
- [x] 创建 `configs/task/bev/occ_task.py` (组合 image_backbone + bev_encoder + occ_head)
- [x] 创建 `configs/e2e/mo_occ_train/model.py` (组合多个 task，支持共享模块配置，替代原根目录 model.py)
- [x] 创建 `configs/e2e/mo_occ_train/entry.py` (多任务 DataLoader 字典配置，训练超参数)
- [x] 删除 `configs/model.py`，其功能完全由 `configs/e2e/<训练配置>/model.py` 替代

## 10. 文档
- [x] 创建 `README.md` 包含使用说明和配置目录说明
- [x] 为所有类添加标准文档字符串说明
