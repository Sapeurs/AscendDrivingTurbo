#!/bin/bash
# ============================================================================
# bind_wq.sh — Enqueue/Dequeue CPU 绑核脚本
# ============================================================================
#
# 功能: 将 NPU 设备的 workqueue (send_wq / sq_fair_wq) 绑定到指定 CPU 核心
# 权限: 需要宿主机 root 权限
# 平台: Linux (昇腾 NPU 560T / 752T / 910B)
#
# 用法:
#   sudo bash bind_wq.sh bind   [NPU_COUNT]   # 执行绑核
#   sudo bash bind_wq.sh unbind [NPU_COUNT]   # 取消绑核（恢复全核）
#   sudo bash bind_wq.sh status [NPU_COUNT]   # 查看当前绑核状态
#
# 参数:
#   NPU_COUNT: NPU 数量，默认 16
#
# 注意:
#   1. 必须有 root 权限才能写入 /sys/devices/virtual/workqueue/
#   2. CPU 核心映射基于 560T/752T 的 320 核 / 16 NPU 拓扑
#      每个 NPU 对应 20 个 CPU 核心，NPU i → 核心 [i*20, i*20+19]
#   3. 每个 NPU 的 send_wq 绑定 2 核，sq_fair_wq 绑定 2 核
#      send_wq 核心: NPU i → 核心 i*20, i*20+1
#      sq_fair_wq 核心: NPU i → 核心 i*20+2, i*20+3
#
# ============================================================================

set -e

# ---- 配置 ----
NPU_COUNT=${2:-16}
DIE_CPU_COUNT=20
TOTAL_CPUS=$((NPU_COUNT * DIE_CPU_COUNT))
WQ_BASE="/sys/devices/virtual/workqueue"

# 计算 cpumask 需要的 hex group 数（每 group 32 bit = 8 hex digits）
NUM_GROUPS=$(( (TOTAL_CPUS + 31) / 32 ))

# ---- 函数 ----

# 生成全 0 的 cpumask 字符串
generate_zero_mask() {
    local mask="00000000"
    for ((i = 1; i < NUM_GROUPS; i++)); do
        mask="00000000,${mask}"
    done
    echo "$mask"
}

# 生成全 1 的 cpumask 字符串（取消绑核用）
generate_full_mask() {
    local mask="ffffffff"
    for ((i = 1; i < NUM_GROUPS; i++)); do
        mask="ffffffff,${mask}"
    done
    echo "$mask"
}

# 根据 CPU 核心号生成 cpumask
# 参数: $1 = CPU 核心号列表（空格分隔），如 "0 1" 或 "2 3"
# 输出: cpumask 字符串
generate_cpumask() {
    local cores=$1
    # 初始化全 0 mask 数组
    local -a groups
    for ((i = 0; i < NUM_GROUPS; i++)); do
        groups[$i]=0
    done

    # 对每个核心，设置对应 bit
    for core in $cores; do
        local group_idx=$(( (TOTAL_CPUS - 1 - core) / 32 ))
        local bit_pos=$(( core % 32 ))
        groups[$group_idx]=$(( groups[$group_idx] | (1 << bit_pos) ))
    done

    # 转换为 hex 字符串
    local mask=""
    for ((i = 0; i < NUM_GROUPS; i++)); do
        if [ -n "$mask" ]; then
            mask="${mask},"
        fi
        mask="${mask}$(printf '%08x' ${groups[$i]})"
    done
    echo "$mask"
}

# 检查 root 权限
check_root() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "[ERROR] 此脚本需要 root 权限，请使用 sudo 运行"
        echo "  用法: sudo bash bind_wq.sh bind [NPU_COUNT]"
        exit 1
    fi
}

# 检查 workqueue 目录是否存在
check_wq_dir() {
    if [ ! -d "$WQ_BASE" ]; then
        echo "[ERROR] workqueue 目录不存在: $WQ_BASE"
        echo "  可能原因: 当前环境不支持 workqueue 绑核"
        exit 1
    fi
}

# 执行绑核
do_bind() {
    check_root
    check_wq_dir

    echo "============================================================"
    echo "  Enqueue/Dequeue CPU 绑核"
    echo "  NPU 数量: $NPU_COUNT"
    echo "  每 NPU 核心数: $DIE_CPU_COUNT"
    echo "  总 CPU 核心数: $TOTAL_CPUS"
    echo "============================================================"

    for ((dev = 0; dev < NPU_COUNT; dev++)); do
        # send_wq: 绑定 NPU dev 的前 2 个核心 (dev*20, dev*20+1)
        local send_core1=$((dev * DIE_CPU_COUNT))
        local send_core2=$((dev * DIE_CPU_COUNT + 1))
        local send_mask=$(generate_cpumask "$send_core1 $send_core2")

        local send_wq="${WQ_BASE}/dev${dev}_sq_send_wq/cpumask"
        if [ -f "$send_wq" ]; then
            echo "$send_mask" > "$send_wq"
            echo "  dev${dev}_sq_send_wq → cores ${send_core1},${send_core2}  mask=${send_mask}"
        else
            echo "  [WARN] dev${dev}_sq_send_wq 不存在，跳过"
        fi

        # sq_fair_wq: 绑定 NPU dev 的第 3~4 个核心 (dev*20+2, dev*20+3)
        local fair_core1=$((dev * DIE_CPU_COUNT + 2))
        local fair_core2=$((dev * DIE_CPU_COUNT + 3))
        local fair_mask=$(generate_cpumask "$fair_core1 $fair_core2")

        local fair_wq="${WQ_BASE}/dev${dev}_sq_fair_wq/cpumask"
        if [ -f "$fair_wq" ]; then
            echo "$fair_mask" > "$fair_wq"
            echo "  dev${dev}_sq_fair_wq → cores ${fair_core1},${fair_core2}  mask=${fair_mask}"
        else
            echo "  [WARN] dev${dev}_sq_fair_wq 不存在，跳过"
        fi
    done

    echo ""
    echo "[OK] 绑核完成"
}

# 取消绑核（恢复全核）
do_unbind() {
    check_root
    check_wq_dir

    local full_mask=$(generate_full_mask)
    echo "============================================================"
    echo "  取消 Enqueue/Dequeue 绑核（恢复全核）"
    echo "  NPU 数量: $NPU_COUNT"
    echo "============================================================"

    for ((dev = 0; dev < NPU_COUNT; dev++)); do
        local send_wq="${WQ_BASE}/dev${dev}_sq_send_wq/cpumask"
        local fair_wq="${WQ_BASE}/dev${dev}_sq_fair_wq/cpumask"

        if [ -f "$send_wq" ]; then
            echo "$full_mask" > "$send_wq"
            echo "  dev${dev}_sq_send_wq → ALL cores"
        fi

        if [ -f "$fair_wq" ]; then
            echo "$full_mask" > "$fair_wq"
            echo "  dev${dev}_sq_fair_wq → ALL cores"
        fi
    done

    echo ""
    echo "[OK] 取消绑核完成"
}

# 查看当前绑核状态
do_status() {
    check_wq_dir

    echo "============================================================"
    echo "  Enqueue/Dequeue 绑核状态"
    echo "  NPU 数量: $NPU_COUNT"
    echo "============================================================"

    for ((dev = 0; dev < NPU_COUNT; dev++)); do
        echo "  NPU dev${dev}:"

        local send_wq="${WQ_BASE}/dev${dev}_sq_send_wq/cpumask"
        if [ -f "$send_wq" ]; then
            local send_val=$(cat "$send_wq")
            echo "    sq_send_wq:   ${send_val}"
        else
            echo "    sq_send_wq:   [不存在]"
        fi

        local fair_wq="${WQ_BASE}/dev${dev}_sq_fair_wq/cpumask"
        if [ -f "$fair_wq" ]; then
            local fair_val=$(cat "$fair_wq")
            echo "    sq_fair_wq:   ${fair_val}"
        else
            echo "    sq_fair_wq:   [不存在]"
        fi
    done
}

# ---- 主入口 ----
ACTION=${1:-help}

case "$ACTION" in
    bind)
        do_bind
        ;;
    unbind)
        do_unbind
        ;;
    status)
        do_status
        ;;
    help|--help|-h|*)
        echo "用法: sudo bash bind_wq.sh <bind|unbind|status> [NPU_COUNT]"
        echo ""
        echo "命令:"
        echo "  bind   [NPU_COUNT]  执行绑核（默认 16 NPU）"
        echo "  unbind [NPU_COUNT]  取消绑核，恢复全核"
        echo "  status [NPU_COUNT]  查看当前绑核状态"
        echo ""
        echo "示例:"
        echo "  sudo bash bind_wq.sh bind       # 16 NPU 绑核"
        echo "  sudo bash bind_wq.sh bind 8     # 8 NPU 绑核"
        echo "  sudo bash bind_wq.sh unbind     # 取消绑核"
        ;;
esac
