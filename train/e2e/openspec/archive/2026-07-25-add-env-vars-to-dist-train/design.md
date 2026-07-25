## Context

端到端自动驾驶模型训练使用分布式训练脚本 `dist_train.sh` 启动。当前脚本仅设置基本的分布式参数（NNODES、NODE_RANK、PORT、MASTER_ADDR），缺少性能优化和稳定性相关的环境变量配置。在大规模模型训练场景下，这导致内存利用效率低、RDMA 通信不稳定等问题。

## Goals / Non-Goals

**Goals:**
- 添加性能优化环境变量，提升大规模模型训练效率
- 配置 RDMA 通信参数，减少长时间训练的超时风险
- 启用昇腾 NPU 特定优化功能（ACLNN 缓存、增强功能、任务队列）
- 提供稳定的训练环境，支持长时间分布式训练

**Non-Goals:**
- 不修改训练脚本的核心启动逻辑
- 不引入新的训练参数或配置选项
- 不修改分布式启动参数（GPUS、NNODES、MASTER_ADDR 等）

## Decisions

### 1. 性能优化环境变量配置

**决策:** 启用 ACLNN 缓存、昇腾增强功能和任务队列

**理由:**
- `ACLNN_CACHE_LIMIT=100000`: 增加 ACLNN 算子缓存上限，减少重复编译开销，特别适合包含多种算子的端到端模型
- `ASCEND_ENHANCE_ENABLE=1`: 启用昇腾硬件增强功能，充分利用 NPU 特性
- `TASK_QUEUE_ENABLE=2`: 启用任务队列优化，提升算子调度效率，减少 kernel launch 开销

**替代方案:** 使用默认配置
- 默认配置未充分优化算子编译和调度效率，训练吞吐量较低

### 2. 内存管理优化

**决策:** 启用 expandable_segments 和 multi_stream_memory_reuse

**理由:**
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`: 允许 PyTorch 动态扩展内存段，减少内存碎片，提升内存利用率
- `MULTI_STREAM_MEMORY_REUSE=1`: 启用多流内存复用，降低内存占用峰值，适合多任务并发训练场景

**替代方案:** 静态内存分配
- 静态分配在大 batch size 训练时内存效率较低，容易出现 OOM

### 3. RDMA 通信参数优化

**决策:** 配置 RDMA 超时、重试、TC 和 SL 参数

**理由:**
- `HCCL_RDMA_TIMEOUT=20`: RDMA 操作超时 20 秒，平衡响应速度和稳定性
- `HCCL_RDMA_RETRY_CNT=7`: 重试 7 次，应对网络抖动，提升容错能力
- `HCCL_RDMA_TC=132`: Traffic Class 132（低延迟优先级），优化 RDMA 路由
- `HCCL_RDMA_SL=4`: Service Level 4，适合大规模分布式训练场景

**替代方案:** 使用默认 RDMA 配置
- 默认配置在高负载 RDMA 网络下容易超时，导致训练中断

### 4. HCCL 通信稳定性配置

**决策:** 设置 HCCL 超时和端口参数

**理由:**
- `HCCL_EXEC_TIMEOUT=7200`: 执行超时 7200 秒（2 小时），避免长时间训练超时中断
- `HCCL_CONNECT_TIMEOUT=7200`: 连接超时 7200 秒，应对大规模集群启动延迟
- `HCCL_IF_BASE_PORT=64001`: 固定 HCCL 通信起始端口，便于防火墙配置和网络监控

## Risks / Trade-offs

### Risk 1: 环境变量兼容性
**风险:** 部分环境变量可能在旧版 CANN 或 PyTorch 中不支持
**缓解:** 环境变量具有向后兼容性，不支持的参数会被忽略，不影响训练运行

### Risk 2: 内存配置影响
**风险:** expandable_segments 可能增加内存管理复杂度，在极端情况下可能导致内存碎片化
**缓解:** 在大规模模型训练场景下收益大于风险，监控内存使用情况即可

### Risk 3: RDMA 参数调优
**风险:** RDMA TC/SL 参数依赖网络配置，可能在部分集群上效果不佳
**缓解:** 参数为推荐值，用户可通过环境变量覆盖，不影响训练流程