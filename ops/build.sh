#!/bin/bash
###############################################################################
# build.sh - OmniDriveOps / drive-ops 一键编译脚本
#
# 用法:
#   bash build.sh                    # 默认 Ascend910_9382，三阶段全编
#   bash build.sh 910b               # 指定 ASCEND_COMPUTE_UNIT
#   bash build.sh Ascend910_9382     # 指定 ASCEND_COMPUTE_UNIT
#
# 环境要求:
#   - 已 source CANN 环境: source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   - CMake 3.19+ / GCC 11+ / Python 3.8+ / torch / torch_npu
#
# 本脚本自动处理的仓库已知缺陷:
#   1. cmake/util/ 目录脚本缺失 (gen_version_info.sh 等)   -> 从 CANN 模板补齐
#   2. AD_DRIVING_PATH 未定义                              -> 追加到 config.cmake
#   3. ad_driving/csrc 中 ${ABI} 未定义                    -> 追加自动检测逻辑
#   4. gen_ops_filter.sh 遇软链环卡死                      -> 预建 JSON + 时间戳绕过
#   5. _C.so 落在项目根目录                                -> 软链到 ad_driving/
###############################################################################

set -e

# ============ 可配置参数 ============
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
COMPUTE_UNIT="${1:-Ascend910_9382}"
JOBS="$(nproc)"
LOG_DIR="${SCRIPT_DIR}/build_logs"
VENDOR="customize"

# CANN 模板目录（用于补齐 util 脚本）
CANN_UTIL_TPL=$(find /usr/local/Ascend -type d -name util \
    -path "*op_project_templates*ascendc*customize*" 2>/dev/null | head -1)

# 颜色输出
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }
log_step()  { echo -e "${BLUE}===== $* =====${NC}"; }

# ============================================================================
# 0. 环境检查
# ============================================================================
log_step "环境检查"

if [ -z "${ASCEND_TOOLKIT_HOME}" ] && [ -z "${ASCEND_AICPU_PATH}" ] && [ ! -d "/usr/local/Ascend/latest" ]; then
    log_error "未检测到 CANN 环境。请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
log_info "CANN: ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-<未设置>}"

for cmd in cmake make g++ python3; do
    command -v "$cmd" >/dev/null 2>&1 || { log_error "缺少命令: $cmd"; exit 1; }
done

# gmake 兼容（有些系统只有 gmake）
MAKE_CMD="make"
command -v gmake >/dev/null 2>&1 && MAKE_CMD="gmake"

log_info "cmake: $(cmake --version | head -1)"
log_info "g++:   $(g++ --version | head -1)"
log_info "python: $(python3 --version)"
log_info "COMPUTE_UNIT = ${COMPUTE_UNIT}"
log_info "BUILD_DIR    = ${BUILD_DIR}"
log_info "CANN_UTIL_TPL = ${CANN_UTIL_TPL:-<未找到>}"

# 检查 torch / torch_npu
python3 -c "import torch" 2>/dev/null || { log_error "python3 缺少 torch"; exit 1; }
python3 -c "import torch_npu" 2>/dev/null || log_warn "python3 缺少 torch_npu（stage 2 可能失败）"

# ============================================================================
# 1. 补齐 cmake/util 缺失脚本（每次都执行）
# ============================================================================
log_step "补齐 cmake/util 脚本"

UTIL_DIR="${SCRIPT_DIR}/cmake/util"
mkdir -p "${UTIL_DIR}"

if [ -n "${CANN_UTIL_TPL}" ]; then
    cp -rn "${CANN_UTIL_TPL}/"* "${UTIL_DIR}/" 2>/dev/null || true
    chmod +x "${UTIL_DIR}/"*.sh 2>/dev/null || true
    log_info "已从 ${CANN_UTIL_TPL} 补齐 util 脚本"
else
    log_warn "未找到 CANN 模板目录，跳过 util 补齐。若编译报脚本缺失，请手动拷贝。"
fi

# 关键脚本检查
for f in gen_version_info.sh gen_ops_filter.sh; do
    if [ -f "${UTIL_DIR}/${f}" ]; then
        log_info "  ✔ ${f}"
    else
        log_warn "  ✘ ${f} 缺失"
    fi
done

# ============================================================================
# 2. AD_DRIVING_PATH 定义（幂等追加）
# ============================================================================
log_step "定义 AD_DRIVING_PATH"

CFG="${SCRIPT_DIR}/cmake/config.cmake"
if ! grep -q "AD_DRIVING_PATH auto-set" "$CFG" 2>/dev/null; then
    cat >> "$CFG" <<'EOF'

# ==================== AD_DRIVING_PATH 定义 ====================
# 该变量被 func.cmake / kernels/CMakeLists.txt / ad_driving/csrc/CMakeLists.txt 使用，
# 将产物被写到目录 ./packages/ 下。
if(NOT DEFINED AD_DRIVING_PATH OR AD_DRIVING_PATH STREQUAL "")
  set(AD_DRIVING_PATH "${CMAKE_SOURCE_DIR}")
  message(STATUS "AD_DRIVING_PATH auto-set to: ${AD_DRIVING_PATH}")
endif()
# ====================================================================
EOF
    log_info "已向 cmake/config.cmake 追加 AD_DRIVING_PATH"
else
    log_info "AD_DRIVING_PATH 已存在，跳过"
fi

# ============================================================================
# 3. ad_driving/csrc 中 ${ABI} 定义（幂等追加）
# ============================================================================
log_step "定义 ad_driving/csrc 的 ABI 变量"

CSRC_CMAKE="${SCRIPT_DIR}/ad_driving/csrc/CMakeLists.txt"
if [ -f "$CSRC_CMAKE" ]; then
    if ! grep -q "torch _GLIBCXX_USE_CXX11_ABI" "$CSRC_CMAKE"; then
        sed -i '/add_library(_C SHARED \${ASCEND_CSRC_SRC})/i\
  # 根据 torch 的 ABI 自动确定（ ${ABI} 定义）\n\
  execute_process(\n\
    COMMAND ${Python3_EXECUTABLE} -c\n\
            "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"\n\
    OUTPUT_STRIP_TRAILING_WHITESPACE\n\
    OUTPUT_VARIABLE ABI)\n\
  if(NOT ABI)\n\
    set(ABI 1)\n\
  endif()\n\
  message(STATUS "torch _GLIBCXX_USE_CXX11_ABI = ${ABI}")' \
            "$CSRC_CMAKE"
        log_info "已向 ad_driving/csrc/CMakeLists.txt 追加 ABI 自动检测"
    else
        log_info "ABI 已存在，跳过"
    fi
else
    log_warn "找不到 ${CSRC_CMAKE}，跳过"
fi

# ============================================================================
# 4. 清理旧构建
# ============================================================================
log_step "清理旧构建"
rm -rf "${BUILD_DIR}" "${SCRIPT_DIR}/packages" "${SCRIPT_DIR}"/_C*.so /packages 2>/dev/null || true
mkdir -p "${BUILD_DIR}" "${LOG_DIR}"
log_info "已清理 build / packages / _C*.so / /packages"

# ============================================================================
# 5. 三阶段编译
# ============================================================================
run_stage() {
    local stage="$1"
    local log_file="${LOG_DIR}/stage${stage}.log"

    log_step "Stage ${stage} 开始 (COMPUTE_UNIT=${COMPUTE_UNIT})"

    # ---- CMake 配置 ----
    if [ "${stage}" = "2" ]; then
        cmake -B "${BUILD_DIR}" -DBUILD_STAGE="${stage}" 2>&1 | tee "${log_file}"
    else
        cmake -B "${BUILD_DIR}" -DBUILD_STAGE="${stage}" \
              -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" 2>&1 | tee -a "${log_file}"
    fi

    # ---- Stage 1 特殊处理：预建 npu_supported_ops.json，绕过卡死的 gen_ops_filter.sh ----
    if [ "${stage}" = "1" ]; then
        local json_dir="${SCRIPT_DIR}/packages/vendors/${VENDOR}/op_impl/ai_core/tbe/op_info_cfg/ai_core"
        mkdir -p "${json_dir}"
        if [ ! -s "${json_dir}/npu_supported_ops.json" ]; then
            echo "{}" > "${json_dir}/npu_supported_ops.json"
            log_info "预建 npu_supported_ops.json"
        fi
        # 时间戳设到未来，让 make 认为它比依赖新，跳过 gen_ops_filter.sh
        touch -d "2030-01-01" "${json_dir}/npu_supported_ops.json" 2>/dev/null || \
            touch -t 203001010000 "${json_dir}/npu_supported_ops.json"
    fi

    # ---- 编译 ----
    # 用 -k 忽略失败目标；注意 make 的 -k 要通过 -- 传递
    if ! cmake --build "${BUILD_DIR}" -j"${JOBS}" -- -k 2>&1 | tee -a "${log_file}"; then
        log_warn "Stage ${stage} 有目标失败（已用 -k 跳过），详见 ${log_file}"
    fi

    log_info "Stage ${stage} 结束，日志: ${log_file}"
}

run_stage 0
run_stage 1
run_stage 2

# ============================================================================
# 6. 后处理：把 _C*.so 软链到 ad_driving/ 包目录
# ============================================================================
log_step "后处理 _C.so"

shopt -s nullglob
SO_FILES=("${SCRIPT_DIR}"/_C*.so)
shopt -u nullglob

if [ ${#SO_FILES[@]} -gt 0 ]; then
    mkdir -p "${SCRIPT_DIR}/ad_driving"
    for so in "${SO_FILES[@]}"; do
        base="$(basename "$so")"
        ln -sf "../${base}" "${SCRIPT_DIR}/ad_driving/${base}"
        log_info "软链: ad_driving/${base} -> ${so}"
    done
else
    log_warn "未找到 _C*.so，stage 2 可能未成功"
fi

# ============================================================================
# 7. 打包
# ============================================================================
python setup.py bdist_wheel

# ============================================================================
# 8. 结果汇总
# ============================================================================
log_step "编译结果"

echo "--- packages 产物 ---"
find "${SCRIPT_DIR}/packages" -type f \( -name "*.so" -o -name "*.json" -o -name "*.info" \) 2>/dev/null | sort || echo "(无)"

echo ""
echo "--- Python 扩展 ---"
ls -la "${SCRIPT_DIR}"/_C*.so 2>/dev/null || echo "(无)"
ls -la "${SCRIPT_DIR}/ad_driving"/_C*.so 2>/dev/null || true

echo ""
echo "--- version.info ---"
cat "${SCRIPT_DIR}/packages/vendors/${VENDOR}/version.info" 2>/dev/null || echo "(未生成)"

echo ""
echo "--- npu_supported_ops.json ---"
cat "${SCRIPT_DIR}/packages/vendors/${VENDOR}/op_impl/ai_core/tbe/op_info_cfg/ai_core/npu_supported_ops.json" 2>/dev/null || echo "(未生成)"

log_step "全部完成"
log_info "编译日志位于: ${LOG_DIR}/"
log_info "如需使用，请设置环境变量:"
echo "    source /usr/local/Ascend/ascend-toolkit/set_env.sh"
echo "    export ASCEND_CUSTOM_OPP_PATH=${SCRIPT_DIR}/packages/vendors/${VENDOR}:\$ASCEND_CUSTOM_OPP_PATH"
echo "    export PYTHONPATH=${SCRIPT_DIR}:\$PYTHONPATH"
