#!/bin/bash
# ============================================================================
# CPU 绑核迭代优化自动化脚本
# ============================================================================
#
# 功能: 自动执行多轮 CPU 绑核方案迭代优化，找出最优绑核配置
#
# 使用方法:
#   1. 复制此脚本到项目代码根目录
#   2. 修改下方"项目配置"部分的变量
#   3. 运行: bash run_binding_optimization.sh
#
# 输出:
#   - binding_optimization_report/results.csv          # 所有方案测试结果
#   - binding_optimization_report/final_report.md      # 最终优化报告
#   - binding_optimization_report/optimization_log.txt # 详细优化日志
#   - binding_optimization_report/train_*.log          # 各方案训练日志
#
# ============================================================================

# ============================================================================
# 项目配置（⚠️ 需要根据实际项目修改）
# ============================================================================

# 代码路径（项目根目录）
CODE_PATH="${CODE_PATH:-/path/to/your/project}"

# 训练启动命令（不含 nohup）
# 示例: bash ./tools/dist_train.sh ./configs/model.py ../work_dirs/ --omn_load_cfg
TRAIN_CMD="${TRAIN_CMD:-bash ./tools/dist_train.sh ./configs/model.py 8}"

# 绑核文件目录（业务代码中存放 worker.py 和 local_elastic_agent.py 的目录）
BIND_CORE_DIR="${BIND_CORE_DIR:-$CODE_PATH/npu_plugin/bind_core_opt}"

# 报告输出目录
REPORT_DIR="${REPORT_DIR:-$CODE_PATH/binding_optimization_report}"

# PyTorch 路径（自动检测）
TORCH_PATH=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))' 2>/dev/null)

# ============================================================================
# CPU 拓扑配置（⚠️ 需要根据实际硬件修改）
# ============================================================================

# 每 Rank 可用核心数（CPU 总核心数 / NPU 数量）
# 示例: 320 核 / 16 NPU = 20 核/Rank
export DIE_CPU_COUNT="${DIE_CPU_COUNT:-20}"

# NPU 数量（Rank 数）
export DIE_COUNT="${DIE_COUNT:-16}"

# ============================================================================
# 优化参数配置
# ============================================================================

# 每个方案训练的步数
TRAIN_STEPS="${TRAIN_STEPS:-100}"

# 统计时跳过的 warmup 步数
WARMUP_SKIP="${WARMUP_SKIP:-10}"

# 训练端口（torchrun 默认 29500）
TRAIN_PORT="${TRAIN_PORT:-29505}"

# 最大超时时间（秒），超时则强制停止
MAX_TIMEOUT="${MAX_TIMEOUT:-7200}"

# ============================================================================
# 初始化
# ============================================================================

mkdir -p "$REPORT_DIR"

# 结果文件
RESULTS_CSV="$REPORT_DIR/results.csv"
OPT_LOG="$REPORT_DIR/optimization_log.txt"

# 清空旧结果
echo "scheme,reserved,npu,dl,python,avg_step_time,avg_data_time" > "$RESULTS_CSV"

echo "============================================================" > "$OPT_LOG"
echo "  CPU 绑核迭代优化 - 开始时间: $(date)" >> "$OPT_LOG"
echo "============================================================" >> "$OPT_LOG"
echo "" >> "$OPT_LOG"
echo "配置信息:" >> "$OPT_LOG"
echo "  CODE_PATH: $CODE_PATH" >> "$OPT_LOG"
echo "  TRAIN_CMD: $TRAIN_CMD" >> "$OPT_LOG"
echo "  BIND_CORE_DIR: $BIND_CORE_DIR" >> "$OPT_LOG"
echo "  DIE_CPU_COUNT: $DIE_CPU_COUNT" >> "$OPT_LOG"
echo "  DIE_COUNT: $DIE_COUNT" >> "$OPT_LOG"
echo "  TRAIN_STEPS: $TRAIN_STEPS" >> "$OPT_LOG"
echo "" >> "$OPT_LOG"

# ============================================================================
# 工具函数
# ============================================================================

# 函数：清理训练进程
cleanup_training() {
    echo "  清理训练进程..." >> "$OPT_LOG"

    # 杀死所有相关进程
    pkill -9 -f 'train.py' 2>/dev/null
    pkill -9 -f "torchrun.*$TRAIN_PORT" 2>/dev/null

    # 等待进程退出和端口释放
    local wait_count=0
    while [ $wait_count -lt 30 ]; do
        if ! netstat -tlnp 2>/dev/null | grep -q ":$TRAIN_PORT"; then
            echo "  ✅ 端口 $TRAIN_PORT 已释放" >> "$OPT_LOG"
            return 0
        fi
        sleep 2
        wait_count=$((wait_count + 1))
    done

    echo "  ⚠️ 端口释放超时，继续执行..." >> "$OPT_LOG"
    return 1
}

# 函数：运行单个方案并收集结果
run_scheme() {
    local round_num=$1
    local scheme_name=$2
    local reserved=$3
    local npu=$4
    local dl=$5
    local python=$6

    # 先清理
    cleanup_training

    echo "" >> "$OPT_LOG"
    echo "=== 第 ${round_num} 轮 - 方案 ${scheme_name} (${reserved}:${npu}:${dl}:${python}) ===" >> "$OPT_LOG"
    echo "开始时间: $(date)" >> "$OPT_LOG"

    # 设置环境变量
    export RESERVED_CPU_COUNT=$reserved
    export NPU_CPU_COUNT=$npu
    export DATA_WORKER_CPU_COUNT=$dl
    export PYTHON_CPU_COUNT=$python

    # 覆盖框架文件
    if [ -f "$BIND_CORE_DIR/worker.py" ]; then
        cp -rf "$BIND_CORE_DIR/worker.py" "$TORCH_PATH/utils/data/_utils/"
        echo "  ✅ 覆盖 worker.py" >> "$OPT_LOG"
    else
        echo "  ⚠️ worker.py 不存在: $BIND_CORE_DIR/worker.py" >> "$OPT_LOG"
    fi

    if [ -f "$BIND_CORE_DIR/local_elastic_agent.py" ]; then
        cp -rf "$BIND_CORE_DIR/local_elastic_agent.py" "$TORCH_PATH/distributed/elastic/agent/server/"
        echo "  ✅ 覆盖 local_elastic_agent.py" >> "$OPT_LOG"
    else
        echo "  ⚠️ local_elastic_agent.py 不存在: $BIND_CORE_DIR/local_elastic_agent.py" >> "$OPT_LOG"
    fi

    # 启动训练
    cd "$CODE_PATH"
    LOG_FILE="$REPORT_DIR/train_round${round_num}_${scheme_name}_$(date +%Y%m%d_%H%M%S).log"

    echo "  启动训练: $TRAIN_CMD" >> "$OPT_LOG"
    nohup bash -c "$TRAIN_CMD" > "$LOG_FILE" 2>&1 &
    TRAIN_PID=$!

    # 监控至指定步数
    STEP_COUNT=0
    TIMEOUT=0

    while [ $STEP_COUNT -lt $TRAIN_STEPS ] && [ $TIMEOUT -lt $MAX_TIMEOUT ]; do
        sleep 15
        TIMEOUT=$((TIMEOUT + 15))

        # 检查进程是否还在运行
        if ! kill -0 $TRAIN_PID 2>/dev/null; then
            echo "  ❌ 训练进程异常退出" >> "$OPT_LOG"
            cleanup_training
            return 1
        fi

        # 提取当前步数（适配多种日志格式）
        STEP_COUNT=$(grep -oP 'Epoch\(train\) \[\d+\]\[\s*\K\d+' "$LOG_FILE" 2>/dev/null | tail -1)
        if [ -z "$STEP_COUNT" ]; then
            STEP_COUNT=$(grep -oP 'iter:\s*\K\d+' "$LOG_FILE" 2>/dev/null | tail -1)
        fi
        if [ -z "$STEP_COUNT" ]; then
            STEP_COUNT=0
        fi

        # 每 60 秒输出进度
        if [ $((TIMEOUT % 60)) -eq 0 ]; then
            echo "  进度: $STEP_COUNT / $TRAIN_STEPS 步 (已运行 ${TIMEOUT}s)" >> "$OPT_LOG"
        fi
    done

    if [ $TIMEOUT -ge $MAX_TIMEOUT ]; then
        echo "  ⚠️ 超时，强制停止" >> "$OPT_LOG"
    fi

    # 停止训练
    kill $TRAIN_PID 2>/dev/null
    sleep 5
    kill -9 $TRAIN_PID 2>/dev/null

    # 提取性能数据（跳过 warmup）
    AVG_TIME=$(grep -oP 'time: \K[0-9.]+' "$LOG_FILE" | tail -n +$((WARMUP_SKIP + 1)) | head -$((TRAIN_STEPS - WARMUP_SKIP)) | awk '{sum+=$1} END {if(NR>0) printf "%.5f", sum/NR; else print "0"}')
    AVG_DATA=$(grep -oP 'data_time: \K[0-9.]+' "$LOG_FILE" | tail -n +$((WARMUP_SKIP + 1)) | head -$((TRAIN_STEPS - WARMUP_SKIP)) | awk '{sum+=$1} END {if(NR>0) printf "%.5f", sum/NR; else print "0"}')

    echo "  ✅ 完成时间: $(date)" >> "$OPT_LOG"
    echo "  平均 step_time ($((WARMUP_SKIP+1))-$TRAIN_STEPS): ${AVG_TIME}s" >> "$OPT_LOG"
    echo "  平均 data_time ($((WARMUP_SKIP+1))-$TRAIN_STEPS): ${AVG_DATA}s" >> "$OPT_LOG"
    echo "  日志文件: $LOG_FILE" >> "$OPT_LOG"

    # 保存结果
    echo "${scheme_name},${reserved},${npu},${dl},${python},${AVG_TIME},${AVG_DATA}" >> "$RESULTS_CSV"

    # 清理后返回
    cleanup_training
    return 0
}

# 函数：找出最优方案（从所有已测试方案中选择）
find_best() {
    # 修复：比较所有已测试方案（包括之前轮次的 baseline）
    # 不再限制行范围，而是从所有结果中选择 step_time 最小的
    tail -n +2 "$RESULTS_CSV" | sort -t',' -k6 -n | head -1
}

# ============================================================================
# 主流程：4 轮迭代优化
# ============================================================================

echo "========== 开始迭代优化 ==========" >> "$OPT_LOG"
echo "" >> "$OPT_LOG"

# ------------------------------------------------------------------
# 第 1 轮：DL ↔ Python 比例
# ------------------------------------------------------------------
echo "========== 第 1 轮：DL ↔ Python 比例 ==========" >> "$OPT_LOG"
run_scheme 1 baseline_A 4 4 6 6
run_scheme 1 scheme_B 4 4 4 8
run_scheme 1 scheme_C 4 4 8 4

# 找出第 1 轮最优（从所有已测试方案中选择）
BEST_ROUND1=$(find_best)
BEST_RESERVED=$(echo $BEST_ROUND1 | cut -d',' -f2)
BEST_NPU=$(echo $BEST_ROUND1 | cut -d',' -f3)
BEST_DL=$(echo $BEST_ROUND1 | cut -d',' -f4)
BEST_PY=$(echo $BEST_ROUND1 | cut -d',' -f5)
echo "" >> "$OPT_LOG"
echo "第 1 轮最优: $BEST_ROUND1" >> "$OPT_LOG"
echo "  预留: $BEST_RESERVED, NPU: $BEST_NPU, DL: $BEST_DL, Python: $BEST_PY" >> "$OPT_LOG"

# ------------------------------------------------------------------
# 第 2 轮：预留/enqueue 优化
# ------------------------------------------------------------------
echo "" >> "$OPT_LOG"
echo "========== 第 2 轮：预留/enqueue 优化 ==========" >> "$OPT_LOG"
run_scheme 2 scheme_D 2 4 $((BEST_DL + 2)) $BEST_PY
run_scheme 2 scheme_E 2 4 $BEST_DL $((BEST_PY + 2))

# 找出第 2 轮最优（从所有已测试方案中选择）
BEST_ROUND2=$(find_best)
BEST_RESERVED=$(echo $BEST_ROUND2 | cut -d',' -f2)
BEST_NPU=$(echo $BEST_ROUND2 | cut -d',' -f3)
BEST_DL=$(echo $BEST_ROUND2 | cut -d',' -f4)
BEST_PY=$(echo $BEST_ROUND2 | cut -d',' -f5)
echo "" >> "$OPT_LOG"
echo "第 2 轮最优: $BEST_ROUND2" >> "$OPT_LOG"
echo "  预留: $BEST_RESERVED, NPU: $BEST_NPU, DL: $BEST_DL, Python: $BEST_PY" >> "$OPT_LOG"

# ------------------------------------------------------------------
# 第 3 轮：NPU 核心数下调
# ------------------------------------------------------------------
echo "" >> "$OPT_LOG"
echo "========== 第 3 轮：NPU 核心数下调 ==========" >> "$OPT_LOG"
run_scheme 3 scheme_F $BEST_RESERVED 2 $((BEST_DL + 2)) $BEST_PY
run_scheme 3 scheme_G $BEST_RESERVED 2 $BEST_DL $((BEST_PY + 2))

# 找出第 3 轮最优（从所有已测试方案中选择）
BEST_ROUND3=$(find_best)
BEST_RESERVED=$(echo $BEST_ROUND3 | cut -d',' -f2)
BEST_NPU=$(echo $BEST_ROUND3 | cut -d',' -f3)
BEST_DL=$(echo $BEST_ROUND3 | cut -d',' -f4)
BEST_PY=$(echo $BEST_ROUND3 | cut -d',' -f5)
echo "" >> "$OPT_LOG"
echo "第 3 轮最优: $BEST_ROUND3" >> "$OPT_LOG"
echo "  预留: $BEST_RESERVED, NPU: $BEST_NPU, DL: $BEST_DL, Python: $BEST_PY" >> "$OPT_LOG"

# ------------------------------------------------------------------
# 第 4 轮：NPU 核心数上调
# ------------------------------------------------------------------
echo "" >> "$OPT_LOG"
echo "========== 第 4 轮：NPU 核心数上调 ==========" >> "$OPT_LOG"
run_scheme 4 scheme_H $BEST_RESERVED 6 $((BEST_DL - 2)) $BEST_PY
run_scheme 4 scheme_I $BEST_RESERVED 6 $BEST_DL $((BEST_PY - 2))

# ------------------------------------------------------------------
# 找出全局最优
# ------------------------------------------------------------------
BEST_OVERALL=$(tail -n +2 "$RESULTS_CSV" | sort -t',' -k6 -n | head -1)

echo "" >> "$OPT_LOG"
echo "============================================================" >> "$OPT_LOG"
echo "  迭代优化完成 - 结束时间: $(date)" >> "$OPT_LOG"
echo "============================================================" >> "$OPT_LOG"
echo "" >> "$OPT_LOG"
echo "全局最优方案: $BEST_OVERALL" >> "$OPT_LOG"

# ============================================================================
# 生成汇总报告
# ============================================================================

cat > "$REPORT_DIR/final_report.md" << ENDREPORT
# CPU 绑核迭代优化报告

**生成时间**: $(date)
**项目**: $(basename $CODE_PATH)
**测试环境**: Ascend NPU, CPU 拓扑: ${DIE_CPU_COUNT} 核/Rank × ${DIE_COUNT} Rank

## 全局最优方案

| 配置项 | 值 |
|--------|-----|
| 预留/enqueue 核心数 | $(echo $BEST_OVERALL | cut -d',' -f2) |
| NPU 亲和性核心数 | $(echo $BEST_OVERALL | cut -d',' -f3) |
| DataLoader worker 核心数 | $(echo $BEST_OVERALL | cut -d',' -f4) |
| Python 进程核心数 | $(echo $BEST_OVERALL | cut -d',' -f5) |
| **平均 step_time** | **$(echo $BEST_OVERALL | cut -d',' -f6)s** |
| **平均 data_time** | **$(echo $BEST_OVERALL | cut -d',' -f7)s** |

## 完整测试结果

| 方案 | 轮次 | 预留 | NPU | DL | Python | 平均 step_time | 平均 data_time |
|------|------|------|-----|---- |--------|----------------|----------------|
ENDREPORT

# 添加结果表格
tail -n +2 "$RESULTS_CSV" | while IFS=',' read scheme reserved npu dl python step_time data_time; do
    # 判断轮次
    round="-"
    case $scheme in
        baseline_A|scheme_B|scheme_C) round="1" ;;
        scheme_D|scheme_E) round="2" ;;
        scheme_F|scheme_G) round="3" ;;
        scheme_H|scheme_I) round="4" ;;
    esac
    echo "| $scheme | $round | $reserved | $npu | $dl | $python | ${step_time}s | ${data_time}s |" >> "$REPORT_DIR/final_report.md"
done

cat >> "$REPORT_DIR/final_report.md" << ENDREPORT

## 优化建议

对于本项目，推荐使用上述最优配置。如需调整，可修改以下环境变量：

\`\`\`bash
export RESERVED_CPU_COUNT=$(echo $BEST_OVERALL | cut -d',' -f2)
export NPU_CPU_COUNT=$(echo $BEST_OVERALL | cut -d',' -f3)
export DATA_WORKER_CPU_COUNT=$(echo $BEST_OVERALL | cut -d',' -f4)
export PYTHON_CPU_COUNT=$(echo $BEST_OVERALL | cut -d',' -f5)
\`\`\`

---

**报告生成**: CPU 绑核迭代优化自动化脚本
ENDREPORT

echo "" >> "$OPT_LOG"
echo "✅ 报告生成完成: $REPORT_DIR/final_report.md" >> "$OPT_LOG"

echo ""
echo "============================================================"
echo "  CPU 绑核迭代优化完成"
echo "============================================================"
echo "  结果文件: $RESULTS_CSV"
echo "  优化报告: $REPORT_DIR/final_report.md"
echo "  详细日志: $OPT_LOG"
echo "============================================================"
