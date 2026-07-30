#!/usr/bin/env bash
# -*- coding:utf-8 -*-
# =============================================================================
# ascend_preflight_check.sh - 昇腾训练前环境预检脚本
#
# 功能：
#   训练启动前一键检查环境是否就绪，避免因环境变量/设备/端口/依赖问题
#   导致训练中断。检查项：
#     1. CANN 环境加载检查（set_env.sh / ASCEND_TOOLKIT_HOME）
#     2. NPU 设备检查（npu-smi / /dev/davinci* / torch.npu）
#     3. 环境变量合法性检查（调用 ascend_env_runner.py diagnose）
#     4. 端口占用检查（HCCL_IF_BASE_PORT / MASTER_PORT）
#     5. LD_PRELOAD 库存在性检查
#     6. ASCEND_RT_VISIBLE_DEVICES 与实际 NPU 数量匹配检查
#     7. tcmalloc 库存在性检查（若启用 LD_PRELOAD）
#
# 用法：
#   ./ascend_preflight_check.sh [场景名]
#     场景名可选（train/perf/bench/inference/debug），用于诊断时对齐预设
#
# 退出码：
#     0 - 全部通过
#     1 - 存在警告（可继续训练，建议修复）
#     2 - 存在错误（不建议启动训练）
# =============================================================================

set -o pipefail

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 脚本所在目录（用于定位 ascend_env_runner.py）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 计数器
PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

# 当前场景（用于诊断对齐预设）
SCENE="${1:-}"

print_pass() { echo -e "${GREEN}[PASS]${NC} $1"; ((PASS_COUNT++)); }
print_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; ((WARN_COUNT++)); }
print_fail() { echo -e "${RED}[FAIL]${NC} $1"; ((FAIL_COUNT++)); }
print_info() { echo -e "[INFO] $1"; }

echo "================================ 昇腾训练预检 ================================"
echo "检查时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "场景: ${SCENE:-(未指定)}"
echo ""

# -----------------------------------------------------------------------------
# 检查 1: CANN 环境加载
# -----------------------------------------------------------------------------
echo "--- 1/10 CANN 环境加载检查 ---"
if [ -n "${ASCEND_TOOLKIT_HOME}" ]; then
    print_pass "ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}"
else
    # 尝试检测 set_env.sh 是否已 source（通过 PATH 中是否含 ascend-toolkit）
    if echo "${PATH}" | grep -q "ascend-toolkit"; then
        print_pass "CANN 环境已加载（PATH 含 ascend-toolkit）"
    else
        SET_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"
        if [ -f "${SET_ENV}" ]; then
            print_warn "CANN 环境未加载，建议执行: source ${SET_ENV}"
        else
            print_fail "CANN 环境未加载且未找到 set_env.sh（${SET_ENV}）"
        fi
    fi
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 2: NPU 设备
# -----------------------------------------------------------------------------
echo "--- 2/10 NPU 设备检查 ---"
NPU_SMI_OK=0
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info >/dev/null 2>&1; then
        NPU_SMI_OK=1
        NPU_COUNT=$(npu-smi info -t board -l 2>/dev/null | grep -c "NPU" || echo 0)
        if [ "${NPU_COUNT}" -eq 0 ]; then
            # 备用计数：解析 npu-smi info 输出
            NPU_COUNT=$(npu-smi info 2>/dev/null | grep -c "NPU Name" || echo 0)
        fi
        if [ "${NPU_COUNT}" -eq 0 ]; then NPU_COUNT=1; fi
        print_pass "npu-smi 可用，检测到 ${NPU_COUNT} 个 NPU"
    else
        print_fail "npu-smi 存在但执行失败，NPU 驱动可能异常"
    fi
else
    # 检查设备节点
    if ls /dev/davinci* >/dev/null 2>&1; then
        NPU_COUNT=$(ls /dev/davinci* 2>/dev/null | wc -l)
        print_pass "检测到 /dev/davinci* 设备节点（${NPU_COUNT} 个），npu-smi 不可用"
        NPU_SMI_OK=1
    else
        print_fail "未找到 npu-smi 且无 /dev/davinci* 设备节点，非 NPU 环境"
    fi
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 3: 环境变量合法性（调用 Python 诊断工具）
# -----------------------------------------------------------------------------
echo "--- 3/10 环境变量合法性检查 ---"
RUNNER="${SCRIPT_DIR}/ascend_env_runner.py"
if [ -f "${RUNNER}" ]; then
    if command -v python3 >/dev/null 2>&1 || command -v python >/dev/null 2>&1; then
        PY_BIN=$(command -v python3 || command -v python)
        if [ -n "${SCENE}" ]; then
            DIAG_OUTPUT=$("${PY_BIN}" "${RUNNER}" diagnose "${SCENE}" 2>&1)
        else
            DIAG_OUTPUT=$("${PY_BIN}" "${RUNNER}" diagnose --all 2>&1)
        fi
        DIAG_RET=$?
        # 提取统计行
        STAT_LINE=$(echo "${DIAG_OUTPUT}" | grep "^统计:")
        echo "  ${STAT_LINE}"
        if [ ${DIAG_RET} -eq 2 ]; then
            print_fail "环境变量存在错误配置（见上方诊断报告）"
        elif [ ${DIAG_RET} -eq 1 ]; then
            print_warn "环境变量存在告警/冲突（见上方诊断报告）"
        else
            print_pass "环境变量检查通过"
        fi
        # 提取冲突段
        if echo "${DIAG_OUTPUT}" | grep -q "\[冲突\]"; then
            echo "${DIAG_OUTPUT}" | grep -A 100 "冲突与组合检测" | grep -E "^\[冲突\]|^  - |^      " | head -20
        fi
    else
        print_warn "未找到 python 解释器，跳过环境变量合法性检查"
    fi
else
    print_warn "未找到 ascend_env_runner.py（${RUNNER}），跳过环境变量合法性检查"
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 4: 端口占用检查
# -----------------------------------------------------------------------------
echo "--- 4/10 端口占用检查 ---"
check_port() {
    local name=$1
    local port=$2
    if [ -z "${port}" ]; then
        return
    fi
    if lsof -i :${port} >/dev/null 2>&1; then
        local proc=$(lsof -i :${port} 2>/dev/null | grep LISTEN | head -1 | awk '{print $1, $2}')
        print_warn "${name} 端口 ${port} 已被占用: ${proc}"
    else
        print_pass "${name} 端口 ${port} 空闲"
    fi
}
if [ -n "${HCCL_IF_BASE_PORT}" ]; then
    check_port "HCCL_IF_BASE_PORT" "${HCCL_IF_BASE_PORT}"
else
    print_info "HCCL_IF_BASE_PORT 未设置，使用系统分配端口"
fi
if [ -n "${MASTER_PORT}" ]; then
    check_port "MASTER_PORT" "${MASTER_PORT}"
else
    print_info "MASTER_PORT 未设置，默认 29500"
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 5: LD_PRELOAD 库存在性
# -----------------------------------------------------------------------------
echo "--- 5/10 LD_PRELOAD 库存在性检查 ---"
if [ -n "${LD_PRELOAD}" ]; then
    IFS=':' read -ra LIBS <<< "${LD_PRELOAD}"
    for lib in "${LIBS[@]}"; do
        if [ -f "${lib}" ]; then
            print_pass "LD_PRELOAD 库存在: ${lib}"
        else
            print_fail "LD_PRELOAD 库不存在: ${lib}（进程将启动失败）"
        fi
    done
    # 多分配器冲突检测
    if echo "${LD_PRELOAD}" | grep -q "tcmalloc" && echo "${LD_PRELOAD}" | grep -q "jemalloc"; then
        print_fail "LD_PRELOAD 同时包含 tcmalloc 和 jemalloc，会产生冲突"
    fi
else
    print_info "LD_PRELOAD 未设置（性能场景建议启用 tcmalloc）"
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 6: 可见设备与实际 NPU 数量匹配
# -----------------------------------------------------------------------------
echo "--- 6/10 可见设备与实际 NPU 数量匹配检查 ---"
if [ "${NPU_SMI_OK}" -eq 1 ] && [ -n "${ASCEND_RT_VISIBLE_DEVICES}" ]; then
    VISIBLE_COUNT=$(echo "${ASCEND_RT_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l | tr -d ' ')
    if [ -n "${NPU_COUNT}" ] && [ "${NPU_COUNT}" -gt 0 ] 2>/dev/null; then
        if [ "${VISIBLE_COUNT}" -gt "${NPU_COUNT}" ]; then
            print_fail "ASCEND_RT_VISIBLE_DEVICES(${VISIBLE_COUNT}) 多于实际 NPU(${NPU_COUNT})"
        else
            print_pass "可见设备 ${VISIBLE_COUNT} 个，实际 NPU ${NPU_COUNT} 个（匹配）"
        fi
    else
        print_info "无法获取实际 NPU 数量，跳过匹配检查"
    fi
else
    print_info "ASCEND_RT_VISIBLE_DEVICES 未设置或非 NPU 环境，跳过匹配检查"
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 7: 冲突配置检测
# -----------------------------------------------------------------------------
echo "--- 7/10 冲突配置检测 ---"
if [ "${ASCEND_LAUNCH_BLOCKING}" = "1" ]; then
    if [ "${TASK_QUEUE_ENABLE}" = "2" ]; then
        print_fail "ASCEND_LAUNCH_BLOCKING=1 与 TASK_QUEUE_ENABLE=2 冲突（同步破坏流水线）"
    fi
    if [ "${MULTI_STREAM_MEMORY_REUSE}" = "1" ]; then
        print_warn "ASCEND_LAUNCH_BLOCKING=1 与 MULTI_STREAM_MEMORY_REUSE=1 冲突（建议关闭其一）"
    fi
fi
if [ "${HCCL_EXEC_TIMEOUT}" = "0" ] && [ "${SCENE}" = "train" ]; then
    print_fail "训练场景 HCCL_EXEC_TIMEOUT=0 禁用超时，无法发现通信故障"
fi
if [ -n "${ASCEND_RT_VISIBLE_DEVICES}" ] && [ -n "${ASCEND_DEVICE_ID}" ]; then
    VISIBLE_SET=$(echo "${ASCEND_RT_VISIBLE_DEVICES}" | tr ',' ' ')
    if ! echo " ${VISIBLE_SET} " | grep -q " ${ASCEND_DEVICE_ID} "; then
        print_fail "ASCEND_DEVICE_ID=${ASCEND_DEVICE_ID} 不在 VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES} 中"
    fi
fi
# 若无冲突触发，给出通过
if [ ${FAIL_COUNT} -eq 0 ] && [ ${WARN_COUNT} -eq 0 ]; then
    print_pass "未检测到冲突配置"
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 8: tcmalloc 安装检测
# -----------------------------------------------------------------------------
echo "--- 8/10 tcmalloc 安装检测 ---"
TCMALLOC_FOUND=""
for tcm_path in /usr/local/lib/libtcmalloc.so.4 \
                /usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 \
                /usr/lib64/libtcmalloc.so.4; do
    if [ -f "${tcm_path}" ]; then
        TCMALLOC_FOUND="${tcm_path}"
        break
    fi
done
if [ -n "${TCMALLOC_FOUND}" ]; then
    print_pass "tcmalloc 库已安装: ${TCMALLOC_FOUND}"
    if [ -z "${LD_PRELOAD}" ]; then
        print_warn "tcmalloc 已安装但 LD_PRELOAD 未设置，性能场景建议启用: export LD_PRELOAD=${TCMALLOC_FOUND}"
    fi
else
    if [ "${SCENE}" = "perf" ] || [ "${SCENE}" = "train" ]; then
        print_info "tcmalloc 未安装（性能场景建议安装以提升内存分配效率）"
    else
        print_info "tcmalloc 未安装（当前场景非必需）"
    fi
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 9: 磁盘空间检查
# -----------------------------------------------------------------------------
echo "--- 9/10 磁盘空间检查 ---"
CHECK_DIRS="${HOME}/.cache ${HOME}/logs ./logs ./work_dirs ./outputs"
DISK_LOW=0
for dir in ${CHECK_DIRS}; do
    if [ -d "${dir}" ]; then
        # 获取可用空间（KB），兼容 macOS/Linux
        AVAIL_KB=$(df -k "${dir}" 2>/dev/null | awk 'NR==2{print $4}')
        if [ -n "${AVAIL_KB}" ] && [ "${AVAIL_KB}" -gt 0 ] 2>/dev/null; then
            AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
            if [ "${AVAIL_GB}" -lt 10 ]; then
                print_warn "${dir} 所在磁盘可用空间不足 10GB（当前 ${AVAIL_GB}GB），训练可能因空间不足中断"
                DISK_LOW=1
            else
                print_pass "${dir} 可用空间 ${AVAIL_GB}GB"
            fi
        fi
    fi
done
if [ ${DISK_LOW} -eq 0 ] && [ ${PASS_COUNT} -gt 0 ] 2>/dev/null; then
    :
fi
echo ""

# -----------------------------------------------------------------------------
# 检查 10: MASTER_ADDR 可达性
# -----------------------------------------------------------------------------
echo "--- 10/10 MASTER_ADDR 可达性检查 ---"
if [ -n "${MASTER_ADDR}" ] && [ "${MASTER_ADDR}" != "127.0.0.1" ] && [ "${MASTER_ADDR}" != "localhost" ]; then
    if command -v ping >/dev/null 2>&1; then
        # 超时 2 秒，发 1 个包
        if ping -c 1 -W 2 "${MASTER_ADDR}" >/dev/null 2>&1; then
            print_pass "MASTER_ADDR ${MASTER_ADDR} 可达"
        else
            print_fail "MASTER_ADDR ${MASTER_ADDR} 不可达，分布式训练将无法建链"
        fi
    else
        print_info "无 ping 命令，跳过 MASTER_ADDR 可达性检查"
    fi
else
    print_info "MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}（单机或本机，跳过可达性检查）"
fi
echo ""

# -----------------------------------------------------------------------------
# 汇总
# -----------------------------------------------------------------------------
echo "================================ 预检汇总 ================================"
echo -e "通过: ${GREEN}${PASS_COUNT}${NC}  警告: ${YELLOW}${WARN_COUNT}${NC}  错误: ${RED}${FAIL_COUNT}${NC}"
echo ""

if [ ${FAIL_COUNT} -gt 0 ]; then
    echo -e "${RED}[结论] 存在 ${FAIL_COUNT} 项错误，不建议启动训练，请先修复。${NC}"
    exit 2
elif [ ${WARN_COUNT} -gt 0 ]; then
    echo -e "${YELLOW}[结论] 存在 ${WARN_COUNT} 项警告，可继续训练但建议修复。${NC}"
    exit 1
else
    echo -e "${GREEN}[结论] 全部检查通过，环境就绪，可启动训练。${NC}"
    exit 0
fi
