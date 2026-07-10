# ASR + Speaker Diarization Service (开源版)

> 基于 SenseVoice + Qwen3-ASR + pyannote + wespeaker 的语音转写与说话人分离服务

## 功能

- **ASR**: SenseVoice (VAD 分段 → 语音识别 → 情感标签)
- **热词偏置**: Qwen3-ASR 二次转写, 模型级热词偏置 + 标点恢复
- **说话人分离**: pyannote speaker-diarization-3.1 (分块 + 跨块拼缝, NPU)
- **TTS/音乐过滤**: 关键词 + 音量检测, 过滤导航 TTS 和背景音乐
- **AI 邀约路由**: 8kHz mono 自动识别, bot 声纹锚定 + 塌缩修复
- **配置外置**: 热词/语言词表/阈值全部从 JSON 配置读取, 无硬编码品牌信息

## 文件清单

| 文件 | 说明 |
|------|------|
| `server_opensource.py` | 主服务 (FastAPI + gunicorn) |
| `hotwords_template.json` | 热词配置模板 (填入你的品牌/术语) |
| `lang_zh.json` | 通用中文语言词表 (filler/backchannel/标点等) |
| `start_opensource.sh` | 启动脚本 (NPU 配置 + 环境变量) |

## 快速开始

### 1. 环境要求

- Ascend NPU (Ascend910+) + CANN + torch_npu
- Python 3.9+
- 依赖: funasr, torch, torch_npu, pyannote.audio, soundfile, soxr, fastapi, gunicorn

### 2. 配置

```bash
# 拷贝热词模板并填入你的品牌信息
cp hotwords_template.json hotwords.json
# 编辑 hotwords.json: 填入你的品牌名/车型/术语/纠错对

# 编辑启动脚本: 改 NPU 设备号、模型路径
vim start_opensource.sh
```

### 3. 下载模型

```python
# pyannote (需 HuggingFace 接受 license)
from pyannote.audio import Pipeline
# Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token="你的HF_TOKEN")

# FunASR 模型
from funasr import AutoModel
# AutoModel(model="iic/SenseVoiceSmall", ...)
```

### 4. 启动

```bash
bash start_opensource.sh
```

### 5. 调用

```python
import requests
with open("audio.wav", "rb") as f:
    r = requests.post(
        "http://localhost:8004/v1/audio/transcriptions",
        files={"file": ("audio.wav", f, "audio/wav")},
        data={"enable_spk": "true"},  # 启用说话人分离
    )
print(r.json())
```

## 关键参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `enable_spk` | true | 启用说话人分离 |
| `speaker_count` | None | 显式指定说话人数 (如邀约传 2) |
| `channel_mode` | auto | auto/split/mono (立体声自动分轨) |
| `USE_NATIVE_DIAR` | 1 | 原生 pyannote 分块(长录音 85%); 0=自研集成(64%) |
| `NATIVE_DIAR_CHUNK_S` | 200 | 原生 diar 分块秒数(避免全长聚类过敏) |

## 支持的录音类型

| 类型 | 格式 | 自动路由 |
|------|------|---------|
| 立体声电话 | 8kHz stereo | L→Speaker_0, R→Speaker_1 (声道分离) |
| AI 邀约 | 8kHz mono | bot 声纹锚定 + 塌缩修复 (不传 speaker_count) |
| 试驾/座舱 | 16kHz mono | 原生 pyannote 分块 + 跨块拼缝 (85%) |

## 架构

```
音频输入
    │
    ├─ load_audio_channels (保留声道 + 返回原始 sr)
    │   ├─ stereo → use_ch=True (声道分离)
    │   └─ mono → use_ch=False (混音管线)
    │
    ├─ [stereo] 各声道独立 ASR → channel 直接当 spk
    │
    ├─ [mono] SenseVoice ASR (VAD + 识别 + 情感)
    │   └─ Qwen3-ASR 二次转写 (热词偏置 + 标点)
    │
    ├─ pyannote diarization
    │   ├─ 短(≤200s): speaker-diarization-3.1 单块
    │   └─ 长(>200s): 分块 + num_speakers=2 + 跨块 centroid 拼缝
    │       (串行, 不与 ASR 并发, 避免 NPU NaN)
    │
    ├─ _map_segments_by_overlap (native) / _map_segments_to_timeline (自研)
    │   (重叠多数映射, 保留 native 时间线质量)
    │
    ├─ skip merge/delete (native 路径, 时间线已干净)
    ├─ _detect_and_mark_tts (关键词 + 口语动词守卫)
    ├─ _filter_music
    ├─ _apply_hotword_fix (配置纠错)
    ├─ _normalize_numbers
    └─ _detect_gender
    │
    └─ 输出: segments (spk/spk_label/start/end/text/emotion) + speaker_summary
```

## 开源协议

MIT (代码) / 模型遵循各自协议 (pyannote MIT, FunASR MIT, Qwen3 Apache 2.0)
