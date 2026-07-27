## ADDED Requirements

N/A - 无新增 capability，仅修改现有训练框架的环境变量配置。

## MODIFIED Requirements

### Requirement: 分布式训练启动脚本环境变量配置
启动脚本 MUST 自动设置以下环境变量以提升模型运行时的性能和稳定性：

#### 性能优化环境变量
- `ACLNN_CACHE_LIMIT=100000`：ACLNN 缓存限制
- `ASCEND_ENHANCE_ENABLE=1`：启用昇腾增强功能
- `TASK_QUEUE_ENABLE=2`：启用任务队列
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`：NPU 内存分配配置

#### 稳定性提升环境变量
- `MULTI_STREAM_MEMORY_REUSE=1`：启用多流内存复用
- `HCCL_EXEC_TIMEOUT=7200`：执行超时 7200 秒
- `HCCL_CONNECT_TIMEOUT=7200`：连接超时 7200 秒
- `HCCL_RDMA_TIMEOUT=20`：RDMA 超时 20 秒
- `HCCL_RDMA_RETRY_CNT=7`：RDMA 重试次数 7 次
- `HCCL_RDMA_TC=132`：RDMA TC 配置
- `HCCL_RDMA_SL=4`：RDMA SL 配置
- `HCCL_IF_BASE_PORT=64001`：HCCL 基础端口

#### Scenario: 大规模模型训练
- **WHEN** 执行大规模分布式模型训练
- **THEN** 性能优化环境变量 MUST 提升内存利用效率和算子执行效率

#### Scenario: 长时间训练稳定性
- **WHEN** 训练持续时间较长（超过 2 小时）
- **THEN** 稳定性提升环境变量 MUST 确保通信不会因超时而中断

## REMOVED Requirements

N/A - 无移除的需求。