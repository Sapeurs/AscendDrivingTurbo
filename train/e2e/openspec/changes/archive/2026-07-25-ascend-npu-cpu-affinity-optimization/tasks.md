# Tasks: ascend-npu-cpu-affinity-optimization

## 1. Apply Patches
- [x] 1.1 执行 `bash third/affinity/apply_patch.sh` 应用补丁
- [x] 1.2 验证 `worker.py` 和 `local_elastic_agent.py` 包含 "CPU_AFFINITY"

## 2. Verification
- [x] 2.1 启动训练任务，确认 `numactl` 生效（`ps -ef | grep numactl`）
- [x] 2.2 检查 DataLoader worker CPU 绑定（`taskset -p <pid>`）
- [x] 2.3 验证训练收敛性无异常

## 3. Documentation
- [x] 3.1 更新 README 说明补丁用途和用法