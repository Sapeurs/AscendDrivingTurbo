## 1. 环境变量配置

- [x] 1.1 在 `dist_train.sh` 中添加性能优化环境变量（ACLNN_CACHE_LIMIT, ASCEND_ENHANCE_ENABLE, TASK_QUEUE_ENABLE）
- [x] 1.2 在 `dist_train.sh` 中添加内存管理环境变量（PYTORCH_NPU_ALLOC_CONF, MULTI_STREAM_MEMORY_REUSE）
- [x] 1.3 在 `dist_train.sh` 中添加 HCCL 通信环境变量（HCCL_EXEC_TIMEOUT, HCCL_CONNECT_TIMEOUT, HCCL_IF_BASE_PORT）
- [x] 1.4 在 `dist_train.sh` 中添加 RDMA 通信环境变量（HCCL_RDMA_TIMEOUT, HCCL_RDMA_RETRY_CNT, HCCL_RDMA_TC, HCCL_RDMA_SL）

## 2. 规格更新

- [x] 2.1 更新 `train/e2e/openspec/specs/e2e-training-framework/spec.md` 中的环境变量配置规格说明