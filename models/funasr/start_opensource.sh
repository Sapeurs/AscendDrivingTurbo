#!/bin/bash
# ASR + Speaker Diarization Service (开源版)
# 功能: SenseVoice(ASR) + Qwen3(热词偏置) + pyannote(diarization) + wespeaker(声纹)
# 架构: NPU 推理 (Ascend), 支持 mono/stereo, AI邀约/人工邀约/试驾

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# === NPU 配置 ===
export ASCEND_RT_VISIBLE_DEVICES=0          # 修改为你的 NPU 设备号
export NPU_DEVICE=npu:0                      # ASR + segmentation + wespeaker
export SPK_DEVICE=npu:1                      # ERes2NetV2 (如有第二卡)

# === 模型/ASR 配置 ===
export SPK_SUB_BATCH=16
export SV_SEG_DUR=1.5
export SV_SEG_SHIFT=0.5
export SPK_MIN_CHARS=50
export VAD_MAX_SEG=30000
export VAD_MIN_SILENCE=400
export USE_QWEN3=1                           # Qwen3 二次转写(热词偏置)
export USE_PYANNOTE=1                        # pyannote diarization (主方案)
export USE_NATIVE_DIAR=1                     # 原生 speaker-diarization-3.1 分块(试驾85%)

# === HuggingFace ===
# export HF_TOKEN=你的token                   # pyannote 模型需接受 license + token
export HF_ENDPOINT=https://hf-mirror.com     # 国内镜像
export HF_HOME=${HF_HOME:-$SCRIPT_DIR/hf_cache}  # 模型缓存路径(默认脚本目录下)
export PYTHONDONTWRITEBYTECODE=1

# === 热词/语言配置(可选, 缺省用代码默认值) ===
# export HOTWORDS_PATH=$SCRIPT_DIR/hotwords.json
# export LANG_PATH=$SCRIPT_DIR/lang_zh.json

# === Qwen3 vLLM 服务(可选, 二次转写) ===
# export VLLM_URL=http://localhost:8001/v1/audio/transcriptions
# export VLLM_MODEL=Qwen3-ASR-1.7B

nohup python3 -B -m gunicorn \
    --chdir "$SCRIPT_DIR" \
    --bind 0.0.0.0:8004 \
    --workers 1 \
    --timeout 600 \
    --worker-class uvicorn.workers.UvicornWorker \
    server_opensource:app \
    > "$SCRIPT_DIR/log_8004.log" 2>&1 &

echo "ASR + Speaker Diarization service starting on port 8004, PID=$!"
