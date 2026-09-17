#!/bin/bash
# ============================================================================
# bind_train.sh — CPU 绑核训练启动脚本模板
# ============================================================================
#
# 功能: 自动化完成绑核配置 + 训练启动
# 权限: 无需 root 权限（enqueue/dequeue 绑核部分自动检测权限）
# 平台: Linux (昇腾 NPU 560T / 752T / 910B)
#
# 用法:
#   bash bind_train.sh [CONFIG_FILE] [NPU_PER_NODE] [EXTRA_ARGS...]
#
# 参数:
#   CONFIG_FILE:   训练配置文件路径
#   NPU_PER_NODE:  每节点 NPU 数量，默认 8
#   EXTRA_ARGS:    传递给 dist_train 的额外参数
#
# 环境变量（可选，有默认值）:
#   BIND_SCHEME:     绑核方案 (a/b/c/d)，默认 b
#   HAS_ROOT:        是否有宿主机 root 权限 (yes/no)，自动检测
#   ROOT_DIR:        工程根目录，默认当前目录
#   WORK_DIR:        训练输出目录
#   LOG_DIR:         日志输出目录
#
# ============================================================================

set -e

# ============================================================================
# 1. 基础配置
# ============================================================================
CONFIG_FILE=${1:-"configs_v2/task/bevrg/bevrg.py"}
NPU_PER_NODE=${2:-8}
shift 2 2>/dev/null || true
EXTRA_ARGS="$@"

ROOT_DIR=${ROOT_DIR:-"$(cd "$(dirname "$0")/.." && pwd)"}
BIND_CORE_DIR="${ROOT_DIR}/qr_npu_plugin/bind_core_opt"
SKILL_DIR="$(cd "$(dirname "$0")" && pwd)"

# ============================================================================
# 2. 环境探测
# ============================================================================
echo "============================================================"
echo "  CPU 绑核训练启动脚本"
echo "============================================================"
echo "  工程根目录: $ROOT_DIR"
echo "  配置文件: $CONFIG_FILE"
echo "  每节点 NPU: $NPU_PER_NODE"
echo ""

# CPU 信息
TOTAL_CPUS=$(nproc 2>/dev/null || echo "unknown")
echo "  CPU 核心数: $TOTAL_CPUS"

# NUMA 信息
if command -v numactl &>/dev/null; then
    NUMA_NODES=$(numactl --hardware 2>/dev/null | grep "available:" | awk '{print $2}')
    echo "  NUMA 节点数: $NUMA_NODES"
fi

# NPU 信息
if command -v npu-smi &>/dev/null; then
    NPU_INFO=$(npu-smi info -l 2>/dev/null | head -3)
    echo "  NPU 信息: $(echo $NPU_INFO | head -1)"
fi

# ============================================================================
# 3. 权限检测
# ============================================================================
HAS_ROOT=${HAS_ROOT:-"auto"}
if [ "$HAS_ROOT" = "auto" ]; then
    if sudo -n true 2>/dev/null; then
        HAS_ROOT="yes"
    else
        HAS_ROOT="no"
    fi
fi
echo "  宿主机 root 权限: $HAS_ROOT"

# ============================================================================
# 4. 绑核方案选择
# ============================================================================
BIND_SCHEME=${BIND_SCHEME:-"b"}

# 根据权限和方案设置核心分配
if [ "$HAS_ROOT" = "yes" ]; then
    # 有 root 权限: enqueue/dequeue:NPU:DL:Python
    case "$BIND_SCHEME" in
        a) RESERVED=0; NPU_CPU=4; DL_CPU=6; PYTHON_CPU=6  ;;
        b) RESERVED=0; NPU_CPU=4; DL_CPU=4; PYTHON_CPU=8  ;;
        c) RESERVED=0; NPU_CPU=4; DL_CPU=8; PYTHON_CPU=4  ;;
        d) RESERVED=0; NPU_CPU=4; DL_CPU=2; PYTHON_CPU=10 ;;
        *) RESERVED=0; NPU_CPU=4; DL_CPU=4; PYTHON_CPU=8  ;;
    esac
else
    # 无 root 权限: 预留:NPU:DL:Python
    case "$BIND_SCHEME" in
        a) RESERVED=2; NPU_CPU=4; DL_CPU=6; PYTHON_CPU=8  ;;
        b) RESERVED=2; NPU_CPU=4; DL_CPU=4; PYTHON_CPU=10 ;;
        c) RESERVED=2; NPU_CPU=4; DL_CPU=8; PYTHON_CPU=6  ;;
        d) RESERVED=4; NPU_CPU=4; DL_CPU=6; PYTHON_CPU=6  ;;
        *) RESERVED=2; NPU_CPU=4; DL_CPU=4; PYTHON_CPU=10 ;;
    esac
fi

# 计算每 Rank 核心数
DIE_COUNT=$NPU_PER_NODE
if [ "$TOTAL_CPUS" != "unknown" ]; then
    DIE_CPU_COUNT=$((TOTAL_CPUS / DIE_COUNT))
else
    DIE_CPU_COUNT=20  # 默认值
fi

echo ""
echo "  绑核方案: $BIND_SCHEME"
echo "    预留: $RESERVED 核"
echo "    NPU 绑核: $NPU_CPU 核"
echo "    DataLoader 绑核: $DL_CPU 核"
echo "    Python 绑核: $PYTHON_CPU 核"
echo "    每 Rank 总核心数: $DIE_CPU_COUNT"

# ============================================================================
# 5. 环境变量导出
# ============================================================================
export RESERVED_CPU_COUNT=$RESERVED
export NPU_CPU_COUNT=$NPU_CPU
export DATA_WORKER_CPU_COUNT=$DL_CPU
export PYTHON_CPU_COUNT=$PYTHON_CPU
export DIE_CPU_COUNT=$DIE_CPU_COUNT
export DIE_COUNT=$DIE_COUNT

# 生成 CPU_AFFINITY_CONF（NPU 绑核配置）
npu_cpu_start=$RESERVED_CPU_COUNT
npu_cpu_end=$((RESERVED_CPU_COUNT + NPU_CPU_COUNT - 1))
cpu_affinity_conf="1"
for ((die_index=0; die_index < DIE_COUNT; die_index++)); do
    die_offset=$((die_index * DIE_CPU_COUNT))
    cpu_affinity_conf="${cpu_affinity_conf},npu${die_index}:$((npu_cpu_start + die_offset))-$((npu_cpu_end + die_offset))"
done
export CPU_AFFINITY_CONF="$cpu_affinity_conf"
echo ""
echo "  CPU_AFFINITY_CONF=$CPU_AFFINITY_CONF"

# ============================================================================
# 6. Enqueue/Dequeue 绑核（需 root 权限）
# ============================================================================
if [ "$HAS_ROOT" = "yes" ]; then
    echo ""
    echo "  执行 enqueue/dequeue 绑核..."
    BIND_WQ_SCRIPT="${SKILL_DIR}/bind_wq.sh"
    if [ -f "$BIND_WQ_SCRIPT" ]; then
        sudo bash "$BIND_WQ_SCRIPT" bind $DIE_COUNT
    else
        echo "  [WARN] bind_wq.sh 不存在: $BIND_WQ_SCRIPT"
    fi
else
    echo ""
    echo "  跳过 enqueue/dequeue 绑核（无 root 权限）"
fi

# ============================================================================
# 7. 覆盖框架文件
# ============================================================================
echo ""
echo "  覆盖框架文件..."
TORCH_PATH=$(pip show torch 2>/dev/null | grep Location | awk '{print $2"/torch"}')
TORCH_NPU_PATH=$(pip show torch_npu 2>/dev/null | grep Location | awk '{print $2"/torch_npu"}')

if [ -d "$BIND_CORE_DIR" ] && [ -n "$TORCH_PATH" ]; then
    # Worker/Fetcher 绑核
    [ -f "$BIND_CORE_DIR/worker.py" ] && cp -rf "$BIND_CORE_DIR/worker.py" "$TORCH_PATH/utils/data/_utils/"
    [ -f "$BIND_CORE_DIR/fetch.py" ] && cp -rf "$BIND_CORE_DIR/fetch.py" "$TORCH_PATH/utils/data/_utils/"
    [ -f "$BIND_CORE_DIR/pin_memory.py" ] && cp -rf "$BIND_CORE_DIR/pin_memory.py" "$TORCH_PATH/utils/data/_utils/"

    # Python 进程绑核
    [ -f "$BIND_CORE_DIR/local_elastic_agent.py" ] && cp -rf "$BIND_CORE_DIR/local_elastic_agent.py" "$TORCH_PATH/distributed/elastic/agent/server/"

    # SyncBatchNorm
    if [ -n "$TORCH_NPU_PATH" ]; then
        [ -f "$BIND_CORE_DIR/syncbatchnorm.py" ] && cp -rf "$BIND_CORE_DIR/syncbatchnorm.py" "$TORCH_NPU_PATH/utils/"
    fi
    [ -f "$BIND_CORE_DIR/batchnorm.py" ] && cp -rf "$BIND_CORE_DIR/batchnorm.py" "$TORCH_PATH/nn/modules/"
    [ -f "$BIND_CORE_DIR/_functions.py" ] && cp -rf "$BIND_CORE_DIR/_functions.py" "$TORCH_PATH/nn/modules/"

    echo "  [OK] 框架文件覆盖完成"
else
    echo "  [WARN] 框架文件覆盖跳过 (BIND_CORE_DIR=$BIND_CORE_DIR, TORCH_PATH=$TORCH_PATH)"
fi

# ============================================================================
# 8. 其他环境变量
# ============================================================================
export PREFETCH_FACTOR=${PREFETCH_FACTOR:-4}
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH}"

# NPU 类型检测
TFLOPS_INT=$(npu-smi info -l 2>/dev/null | grep -i "tflops" | head -1 | awk '{print $2}')
if [[ -n "$TFLOPS_INT" ]] && [[ "$TFLOPS_INT" -le 650 ]]; then
    export HCCL_INTER_HCCS_DISABLE=TRUE
    echo "  NPU 类型: 560T (HCCL_INTER_HCCS_DISABLE=TRUE)"
else
    echo "  NPU 类型: 752T"
fi

# ============================================================================
# 9. 启动训练
# ============================================================================
SCRIPT_DIR="${ROOT_DIR}/tools"
TRAIN_SCRIPT="${SCRIPT_DIR}/train.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "[ERROR] 训练脚本不存在: $TRAIN_SCRIPT"
    exit 1
fi

# 单机/多机配置
if [ "$NNODES" -gt 1 ] 2>/dev/null; then
    echo "  多机训练: NNODES=$NNODES, RANK=$RANK"
else
    export MASTER_ADDR="0.0.0.0"
    export RANK=0
    echo "  单机训练"
fi

# 工作目录
WORK_DIR=${WORK_DIR:-"${ROOT_DIR}/workdir/output"}
LOG_DIR=${LOG_DIR:-"$WORK_DIR/logs"}
mkdir -p "$WORK_DIR" "$LOG_DIR"

echo ""
echo "============================================================"
echo "  启动训练"
echo "  配置: $CONFIG_FILE"
echo "  NPU: $NPU_PER_NODE"
echo "  工作目录: $WORK_DIR"
echo "  日志目录: $LOG_DIR"
echo "============================================================"

# 执行训练
cd "$ROOT_DIR"
bash "${SCRIPT_DIR}/dist_train.sh" "$CONFIG_FILE" "$NPU_PER_NODE" \
    --work-dir "$WORK_DIR" \
    $EXTRA_ARGS
