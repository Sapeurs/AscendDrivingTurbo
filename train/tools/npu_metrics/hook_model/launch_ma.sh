#!/usr/bin/env bash
set -x

# ========================================
#  MA平台多机启动脚本
#  默认同时运行计算+显存两个脚本
#  逐卡启动独立OS进程，规避Python多进程fork问题
# ========================================
#
# 环境变量:
#   MA_TASK_SCRIPT    指定运行哪个脚本: all | compute | memory，默认 all
#   MA_DURATION       运行时长（秒），默认无限
#   MA_MEMORY_RATIO   显存占用比例(0.0-1.0)，默认0.90
#
# MA平台自动注入的环境变量:
#   VC_WORKER_NUM     总节点数
#   VC_WORKER_HOSTS   所有节点主机列表（逗号分隔）
#   GLOBO_SOCKET_IFNAME  网络接口名
#   TRAIN_OPT_GPU_NUMS   每节点NPU数量
#
# 示例:
#   bash launch_ma.sh
#   MA_TASK_SCRIPT=compute MA_DURATION=3600 bash launch_ma.sh
#   MA_TASK_SCRIPT=memory MA_MEMORY_RATIO=0.9 bash launch_ma.sh
#

# ---------- 加载 Ascend 环境 ----------
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# ---------- 平台标识 ----------
export TRAIN_OPT_PLATFORM=AI_TRAINING

# ---------- 获取项目根目录 ----------
SCRIPT_DIR=$(dirname "$0")
ROOT_DIR="$(cd "$SCRIPT_DIR" && pwd)"

# ---------- 任务参数 ----------
TASK_SCRIPT="${MA_TASK_SCRIPT:-all}"
DURATION="${MA_DURATION:-}"
MEMORY_RATIO="${MA_MEMORY_RATIO:-0.90}"

# ---------- 检查脚本文件 ----------
if [[ ! -f "$ROOT_DIR/model_a_compute.py" ]]; then
    echo "Error: model_a_compute.py not found at $ROOT_DIR"
    exit 1
fi
if [[ ! -f "$ROOT_DIR/model_b_memory.py" ]]; then
    echo "Error: model_b_memory.py not found at $ROOT_DIR"
    exit 1
fi

# ---------- 获取本机 IP ----------
get_current_ip() {
    local ip
    ip=$(ip -4 addr | grep -v '127.0.0.1' | grep -oP '(?<=inet\s)\d+(\.\d+){3}' | head -n1 2>/dev/null)
    if [[ -z "$ip" ]]; then
        ip=$(ip -4 addr | grep -v '127.0.0.1' | awk '/inet/ {gsub(/\/.*/,""); print $2}' | head -n1 2>/dev/null)
    fi
    echo "${ip:-}"
}
CURRENT_IP=$(get_current_ip)

# ---------- 多机参数设置 ----------
export NNODES=${VC_WORKER_NUM:-1}
export MASTER_PORT=${MASTER_PORT:-29501}
export HCCL_SOCKET_IFNAME=${GLOBO_SOCKET_IFNAME:-eth0}

if [ "$NNODES" -gt 1 ]; then
    MASTER_ADDR_RAW="${VC_WORKER_HOSTS%%,*}"
    export MASTER_ADDR=$(python3 -c "import socket; print(socket.gethostbyname('${MASTER_ADDR_RAW}'))")
    export RANK=$(python3 -c "import os, socket; hosts = os.environ.get('VC_WORKER_HOSTS', '').split(','); cur='${CURRENT_IP}'; print(next((i for i, h in enumerate(hosts) if socket.gethostbyname(h.strip()) == cur), 0))")
    echo "[INFO] Multi-Node: Master=$MASTER_ADDR, Rank=$RANK, Total=$NNODES"
else
    export MASTER_ADDR="127.0.0.1"
    export RANK=0
    echo "[INFO] Single-Node Mode"
fi

# ---------- 设置 PYTHONPATH ----------
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

# ---------- HCCL 配置 ----------
export HCCL_WHITELIST_DISABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=1

# ---------- 限制OpenMP/MKL线程，避免多进程CPU争抢 ----------
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# ---------- 日志函数 ----------
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [node-${RANK}/${NNODES}] $*"
}

# ---------- NPU 数量 ----------
NPU_PER_NODE=${TRAIN_OPT_GPU_NUMS:-16}

log "==== MA平台多机启动 ===="
log "任务模式: ${TASK_SCRIPT}"
log "节点信息: rank=${RANK}, total=${NNODES}, npu_per_node=${NPU_PER_NODE}"
log "Master: ${MASTER_ADDR}:${MASTER_PORT}"
log "显存占用比例: ${MEMORY_RATIO}"
log "运行时长: ${DURATION:-无限}"
log "启动方式: 逐卡独立OS进程"

# ---------- 检查 python3 ----------
if ! command -v python3 >/dev/null 2>&1; then
    log "错误: 未找到 python3"
    exit 1
fi

# ---------- 构造参数 ----------
COMPUTE_ARGS=""
MEMORY_ARGS="--ratio ${MEMORY_RATIO}"
if [ -n "${DURATION}" ]; then
    COMPUTE_ARGS="--duration ${DURATION}"
    MEMORY_ARGS="${MEMORY_ARGS} --duration ${DURATION}"
fi

# ---------- 逐卡启动任务 ----------
PIDS=()

run_compute_per_card() {
    log "逐卡启动计算脚本 (${NPU_PER_NODE}个进程)..."
    for i in $(seq 0 $((NPU_PER_NODE - 1))); do
        log "  启动 compute 进程: NPU=${i}"
        ASCEND_RT_VISIBLE_DEVICES=$i python3 "${ROOT_DIR}/model_a_compute.py" ${COMPUTE_ARGS} &
        PIDS+=($!)
    done
}

run_memory_per_card() {
    log "逐卡启动显存脚本 (${NPU_PER_NODE}个进程)..."
    for i in $(seq 0 $((NPU_PER_NODE - 1))); do
        log "  启动 memory 进程: NPU=${i}"
        ASCEND_RT_VISIBLE_DEVICES=$i python3 "${ROOT_DIR}/model_b_memory.py" ${MEMORY_ARGS} &
        PIDS+=($!)
    done
}

case "${TASK_SCRIPT}" in
    all)
        # 错峰启动：先启动memory完成显存分配，再逐卡启动compute
        run_memory_per_card
        log "等待 memory 完成显存分配 (20秒)..."
        sleep 20
        run_compute_per_card
        ;;
    compute)
        run_compute_per_card
        ;;
    memory)
        run_memory_per_card
        ;;
    *)
        log "错误: MA_TASK_SCRIPT 可选值为 all | compute | memory，当前值: ${TASK_SCRIPT}"
        exit 1
        ;;
esac

log "已启动 ${#PIDS[@]} 个子进程，PID: ${PIDS[*]}"

# ---------- 信号处理 ----------
cleanup() {
    log "收到停止信号，正在终止子进程..."
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    log "所有子进程已终止"
    exit 0
}

trap cleanup SIGINT SIGTERM

log "运行中，等待子进程结束..."
wait "${PIDS[@]}" 2>/dev/null || true

EXIT_CODE=0
for pid in "${PIDS[@]}"; do
    if ! wait "${pid}" 2>/dev/null; then
        EXIT_CODE=1
    fi
done

if [ ${EXIT_CODE} -eq 0 ]; then
    log "==== 任务正常结束 ===="
else
    log "==== 任务异常结束 ===="
fi

exit ${EXIT_CODE}
