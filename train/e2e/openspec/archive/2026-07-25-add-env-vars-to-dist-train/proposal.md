## Why

端到端自动驾驶模型训练需要长时间稳定运行，特别是在大规模分布式训练场景下。当前 dist_train.sh 启动脚本缺少性能优化和稳定性相关的环境变量配置，导致：
1. 内存分配效率不高，影响大规模模型训练性能
2. RDMA 通信参数未调优，可能在高负载场景下出现通信超时
3. 缺少昇腾 NPU 特定的性能优化配置，无法充分利用硬件特性

## What Changes

- 在 `dist_train.sh` 启动脚本中添加性能优化环境变量（ACLNN 缓存、昇腾增强功能、任务队列、内存分配优化）
- 在 `dist_train.sh` 启动脚本中添加稳定性提升环境变量（内存复用、HCCL 通信优化、RDMA 参数）
- 配置 HCCL 通信超时和重试参数，确保长时间训练不中断

## Capabilities

### New Capabilities

N/A - 这是对现有训练脚本的环境变量配置优化，不引入新的功能能力。

### Modified Capabilities

- `e2e-training-framework`: 扩展分布式训练启动脚本规格，新增性能优化和稳定性相关的环境变量要求。启动脚本 MUST 配置内存管理、RDMA 通信和昇腾性能优化相关的环境变量。

## Impact

**Affected Code:**
- `train/e2e/tools/dist_train.sh`: 新增 12 个环境变量导出语句

**Dependencies:**
- 无新增依赖，所有环境变量为华为昇腾平台和 PyTorch NPU 标准配置

**Performance:**
- 预期提升大规模模型训练的内存分配效率
- 减少 RDMA 通信超时风险，提升长时间训练稳定性
- ACLNN 缓存优化可减少算子编译开销

**Compatibility:**
- 向后兼容，所有环境变量均有合理默认值
- 不影响现有训练脚本的使用方式