#!/usr/bin/env bash
# ============================================================================
# stability_env.sh - 大规模分布式训练长稳配置模板
#
# 三层参数: HCCL 通信库 / ModelArts 作业调度 / Moxing 文件操作
# 推荐值来源: 案例01 (21 子任务自动驾驶模型长稳训练生产实践)
#
# 使用方法:
#   1. 按部署平台裁剪:
#        - 自建集群: 删除 "## ModelArts" 段 (MA_* 仅 ModelArts 生效)
#        - ModelArts: 保留全部, MA_* 通过平台作业配置注入
#   2. 在训练启动脚本开头 source 本文件, 或在平台作业环境变量中逐条添加
#   3. 应用前必须:
#        - 检查 HCCL_IF_BASE_PORT 起始端口及后续 32 个端口未被占用
#        - 与网络侧确认 HCCL_RDMA_SL / HCCL_RDMA_TC 与 PFC/DSCP 策略一致
#
# 生效核对:
#   env | grep -E 'HCCL_|MA_|MOX_' | sort
# ============================================================================

# ----------------------------------------------------------------------------
# ① HCCL 通信库参数 (节点间通信容错)
# ----------------------------------------------------------------------------

# 关闭异步错误处理, 避免瞬时错误导致进程被误杀, 由上层框架超时策略接管
export HCCL_ASYNC_ERROR_HANDLING=0

# 延长设备间 socket 建链超时 (秒), 适应大规模集群初始化慢
# 注意: 实际超时 = 配置值 + 20 秒
export HCCL_CONNECT_TIMEOUT=7200

# 延长通信执行同步等待时间 (秒), 避免因 Checkpoint 等操作导致不同步退出
export HCCL_EXEC_TIMEOUT=7200

# Host 网卡起始端口, 系统占用后续 32 个端口 (64000-64031), 需确保未被占用
export HCCL_IF_BASE_PORT=64000

# 仅开启 Server 间通信域的重执行, 提升硬件闪断场景下的通信鲁棒性
export HCCL_OP_RETRY_ENABLE="L0:0,L1:1,L2:0"

# 最大 RDMA 重传次数, 提升链路不稳定情况下的传输成功率
export HCCL_RDMA_RETRY_CNT=7

# RDMA Service Level, 必须与网卡 PFC 优先级一致, 否则性能劣化 (需网络侧确认)
export HCCL_RDMA_SL=4

# RDMA Traffic Class (ToS), 影响 QoS 与 DSCP 设置 (需网络侧确认)
export HCCL_RDMA_TC=132

# RDMA 重传超时系数, 增强高延迟网络下的稳定性
export HCCL_RDMA_TIMEOUT=20

# ----------------------------------------------------------------------------
# ② ModelArts 作业调度参数 (仅 ModelArts 平台生效, 自建集群删除本段)
# ----------------------------------------------------------------------------

# 允许的最大故障恢复次数, 适配长周期训练任务
export MA_JOB_RETRY_NUM=10000

# 解除"相同报错最多连续 3 次恢复"的限制, 提升极端场景下的任务连续性
export MA_JOB_UNCONDITIONAL_UNLIMITED_RETRY=TRUE

# NPU 故障原地恢复等待时间 (秒), 超时后直接触发作业重调度并隔离故障节点
export MA_NPU_RECOVER_TIMEOUT_SECS=10

# 内核级网络参数: 提升 TCP 连接处理能力, 缓解 SYN Flood 与连接队列溢出
export MA_SYSCTLS='{"net.core.somaxconn":"65536","net.ipv4.tcp_max_syn_backlog":"65536"}'

# ----------------------------------------------------------------------------
# ③ Moxing 文件操作参数 (IO 稳定性)
# ----------------------------------------------------------------------------

# Moxing 文件读写分片大小 (字节, 1MB), 降低单次 IO 压力, 提高大文件传输稳定性
# 小分片更易与 copy_parallel 等并行接口配合
export MOX_FILE_CHUNK_SIZE=1048576

# ============================================================================
# 应用前检查 (取消注释执行)
# ============================================================================
# # 端口占用检查 (起始端口 + 后续 32 个)
# for p in $(seq ${HCCL_IF_BASE_PORT} $((HCCL_IF_BASE_PORT + 32))); do
#     if ss -tlnp 2>/dev/null | grep -q ":$p "; then
#         echo "⚠️  端口 $p 已被占用"; exit 1
#     fi
# done
# echo "✅ HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT} 端口段可用"
#
# # 生效值核对
# env | grep -E 'HCCL_|MA_|MOX_' | sort
