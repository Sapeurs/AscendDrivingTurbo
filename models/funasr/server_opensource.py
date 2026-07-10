import os
import sys
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASE_DIR)
import torch_npu
import asyncio
import base64
import concurrent.futures
import io
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import requests as http_requests
import soundfile as sf
import soxr
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from funasr import AutoModel
from eres2net_dualchip_patch import patch_eres2net_dualchip

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [PID:%(process)d] - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEVICE = os.environ.get("NPU_DEVICE", "npu:0")
DIAG_SPK = os.environ.get("DIAG_SPK", "0") == "1"
SPK_MIN_CHARS = int(os.environ.get("SPK_MIN_CHARS", "50"))
if DIAG_SPK:
    import diag_campplus
    logger.info("DIAG_SPK=1, pipeline instrumentation enabled")

SENSEVOICE_MODEL = os.environ.get("SENSEVOICE_MODEL", "iic/SenseVoiceSmall")
SPK_MODEL = os.environ.get("SPK_MODEL", "iic/speech_eres2netv2_sv_zh-cn_16k-common")
VAD_MAX_SEG = int(os.environ.get("VAD_MAX_SEG", "30000"))
VAD_MIN_SILENCE = int(os.environ.get("VAD_MIN_SILENCE", "400"))

# 句级声纹归属 (方式A): 对每句音频直接提 embedding 匹配说话人中心,
# 取代 distribute_spk 的时间重叠投票
ATTR_MIN_SAMPLES = int(os.environ.get("ATTR_MIN_SAMPLES", "4800"))   # 0.3s, 低于此不重判
ATTR_CHUNK = int(os.environ.get("ATTR_CHUNK", "24000"))             # 1.5s@16k, 与 sv_chunk 一致
ATTR_BATCH = int(os.environ.get("ATTR_BATCH", "64"))
ATTR_MARGIN = float(os.environ.get("ATTR_MARGIN", "0.03"))          # 仅当新标签更优 >此值才改判
ATTR_DEBUG = os.environ.get("ATTR_DEBUG", "0") == "1"                # 逐句输出声纹相似度诊断
ATTR_PASSES = int(os.environ.get("ATTR_PASSES", "2"))               # 声纹归属迭代轮数: 每轮重建中心
ATTR_BACKCHANNEL_MS = int(os.environ.get("ATTR_BACKCHANNEL_MS", "1500"))  # 短于此且为应答词→按话轮重判

# 滑窗声纹时间线: 与 ASR 完全解耦, 直接在原始音频上滑窗提声纹。
# 1.5s 窗口(无零填充退化), 250ms 步长(说话人切换分辨率), AHC 聚类。
# 替代 _attribute_spk_by_embedding + _reattribute_backchannels 两步。
USE_SLIDING_WINDOW = os.environ.get("USE_SLIDING_WINDOW", "1") == "1"
SW_HOP_MS = int(os.environ.get("SW_HOP_MS", "250"))           # 滑窗步长
SW_DIST_THR = float(os.environ.get("SW_DIST_THR", "0.5"))     # AHC 初始聚类阈值
SW_MERGE_THR = float(os.environ.get("SW_MERGE_THR", "0.3"))   # AHC 簇间合并阈值(两阶段)
SW_ENERGY_THRESH = float(os.environ.get("SW_ENERGY_THRESH", "0.003"))  # 静音 RMS 阈值 ~-50dB
SW_MAX_WINDOWS = int(os.environ.get("SW_MAX_WINDOWS", "8000"))  # 超过则增大步长控内存

# pyannote segmentation-3.0 (MIT): 帧级说话人切换检测, 17ms 分辨率。
# 混合方案: pyannote 检测切换点 → ERes2NetV2 提声纹 → AHC 全局聚类。
# 解决滑窗 1.5s 窗口在短句/混合语音上的归属偏差。
USE_PYANNOTE = os.environ.get("USE_PYANNOTE", "1") == "1"
PYANNOTE_THRESH = float(os.environ.get("PYANNOTE_THRESH", "0.5"))   # 语音活动概率阈值
PYANNOTE_MIN_SEG_MS = int(os.environ.get("PYANNOTE_MIN_SEG_MS", "500"))  # 最短段时长
PN_DIST_THR = float(os.environ.get("PN_DIST_THR", "0.9"))   # wespeaker AHC 初始阈值
PN_MERGE_THR = float(os.environ.get("PN_MERGE_THR", "0.8"))  # wespeaker AHC 合并阈值
_pyannote_seg_model = None   # segmentation-3.0 (NPU)
_pyannote_emb_model = None   # wespeaker-voxceleb-resnet34-LM (CPU, aclnnAbs 不支持NPU)
# 原生 speaker-diarization-3.1 pipeline (分块跑, 85%): 长录音(>200s)分块避免全长聚类过敏
USE_NATIVE_DIAR = os.environ.get("USE_NATIVE_DIAR", "1") == "1"  # 默认开(重叠映射测试)
NATIVE_DIAR_CHUNK_S = int(os.environ.get("NATIVE_DIAR_CHUNK_S", "200"))  # 分块秒数
_native_diar_pipeline = None   # pyannote.audio Pipeline (speaker-diarization-3.1)
_native_diar_ws = None         # pipe._embedding.model_ (WeSpeakerResNet34, fbank patched)
_last_diar_native = False      # 最近一次 _pyannote_diarize 是否用了 native(跑通); 后处理据此跳过 merge/delete

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8001/v1/audio/transcriptions")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen3-ASR1")
USE_QWEN3 = os.environ.get("USE_QWEN3", "1") == "1"
# transcriptions 端点会忽略 instruction/prompt/hotwords 等所有额外参数;
# chat/completions 端点使用 chat_template.json, 支持 system 消息注入热词,
# 在解码阶段偏置模型输出(模型级热词), 而非依赖后处理文本替换。
_VLLM_BASE = VLLM_URL.rsplit("/v1/", 1)[0] if "/v1/" in VLLM_URL else "http://localhost:8001"
VLLM_CHAT_URL = os.environ.get("VLLM_CHAT_URL", _VLLM_BASE + "/v1/chat/completions")

LANG_MAP = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch",
}

PATTERN_SPECIAL = re.compile(r'<\s*\|\s*[a-zA-Z0-9_.\s]+\s*\|\s*>')
PATTERN_REPEAT = re.compile(r'(.)\1{1,}')
PATTERN_SPACE = re.compile(r'\s+')

EMOTION_PATTERN = re.compile(r'<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|EMOTIONAL)\|>')

asr_model = None
punc_model = None
_qwen3_sem = asyncio.Semaphore(6)


def clean_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: clean_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_numpy_types(elem) for elem in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _ms_to_timestamp(ms, fmt="srt"):
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    seconds = (ms % 60000) // 1000
    millis = ms % 1000
    sep = "," if fmt == "srt" else "."
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{millis:03d}"


HOTWORDS_PATH = os.environ.get("HOTWORDS_PATH", os.path.join(_BASE_DIR, "hotwords.json"))
LANG_PATH = os.environ.get("LANG_PATH", os.path.join(_BASE_DIR, "lang_zh.json"))

_TTS_KEYWORDS_DEFAULT = ["前方", "红绿灯", "直行", "右转", "左转", "限速", "车道", "路口",
                         "请走", "右前方", "左前方", "向右", "向左", "进入主路", "掉头",
                         "到达", "米处", "米后", "道口", "三车道", "右侧行驶", "铁路",
                         "即将", "安全带", "导航", "靠右", "汇入主路", "驶入",
                         "公里", "请提前", "减速", "违法拍照", "系安全带", "注意左侧",
                         "沿当前道路", "继续行驶", "目的地", "向右前方行驶"]


def _load_hotword_config(path):
    """从 JSON 配置文件加载热词/纠错/音乐/TTS关键词。文件缺失时用默认值。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        logger.info(f"Loaded hotword config from {path}: "
                    f"{len(cfg.get('corrections', []))} corrections, "
                    f"{len(cfg.get('tts_keywords', []))} TTS keywords, "
                    f"{len(cfg.get('music_patterns', []))} music patterns")
        return cfg
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning(f"hotword config load failed ({path}): {e}, using defaults")
        return {}


def _load_lang_config(path):
    """从 JSON 加载通用中文语言词表(filler/negative-markers/backchannel/标点/num_units)。
    非领域, 文件缺失时用默认值。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        logger.info(f"Loaded lang config from {path}: "
                    f"{len(cfg.get('filler_words', []))} fillers, "
                    f"{len(cfg.get('tts_negative_markers', []))} neg-markers, "
                    f"{len(cfg.get('backchannel_words', []))} backchannels")
        return cfg
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning(f"lang config load failed ({path}): {e}, using defaults")
        return {}


_HW_CFG = _load_hotword_config(HOTWORDS_PATH)
_LANG_CFG = _load_lang_config(LANG_PATH)


def _validate_configs():
    """启动时检查必填配置字段是否缺失/为空并打 WARNING。

    回退默认值会兜底(配置缺失仍能跑), 但配置不完整应被发现而非静默生效:
    TTS 关键词/负面标记/断句等为空会静默腐蚀分离与转写质量。
    """
    issues = []
    # hotwords.json 必填字段(空则用内置默认兜底, 但属配置不完整)
    for k in ("tts_keywords", "music_patterns", "voice_assistant_patterns",
              "corrections", "context_vocab"):
        if not _HW_CFG.get(k):
            issues.append(f"hotwords.json:{k} 缺失或为空, 用内置默认兜底")
    if not _HW_CFG.get("hotwords"):
        issues.append("hotwords.json:hotwords 缺失或为空, Qwen3 热词偏置与 context 守卫将退化")
    if not _HW_CFG.get("qwen3_prompt"):
        issues.append("hotwords.json:qwen3_prompt 缺失, 用内置默认兜底")
    if not _HW_CFG.get("thresholds"):
        issues.append("hotwords.json:thresholds 缺失, 用内置默认兜底")
    # lang_zh.json 必填字段
    for k in ("filler_words", "tts_negative_markers", "backchannel_words", "num_units"):
        if not _LANG_CFG.get(k):
            issues.append(f"lang_zh.json:{k} 缺失或为空, 用内置默认兜底")
    if not _LANG_CFG.get("sentence_split_chars"):
        issues.append("lang_zh.json:sentence_split_chars 缺失或为空, 用内置默认兜底")
    for msg in issues:
        logger.warning(f"[config] {msg}")
    if issues:
        logger.warning(f"[config] {len(issues)} 个必填字段缺失/为空(已用内置默认兜底), "
                       f"请检查 {HOTWORDS_PATH} / {LANG_PATH}")
    else:
        logger.warning(f"[config] hotwords.json + lang_zh.json 必填字段齐全")


_validate_configs()

TTS_KEYWORDS = _HW_CFG.get("tts_keywords", _TTS_KEYWORDS_DEFAULT)
MUSIC_PATTERNS = _HW_CFG.get("music_patterns", [])
# 语音助手回复句式: 优先于负面标记检测, 即使含"呢/啊"也判 TTS。
# 这些句式在真人对话中不会出现(祈使/确认/搜索结果格式)。
VOICE_ASSISTANT_PATTERNS = _HW_CFG.get("voice_assistant_patterns", [
    "请通过方向盘", "找到好几个", "这就带您去", "已为您", "正在为您",
    "已为您打开", "已为您关闭", "已切换至", "请说出", "请问需要",
])

# 阈值从 hotwords.json thresholds 段读(缺省回退硬编码默认)
_THRESH_CFG = _HW_CFG.get("thresholds", {})
TTS_MAX_CHARS = _THRESH_CFG.get("tts_max_chars", 40)
MUSIC_MAX_CHARS = _THRESH_CFG.get("music_max_chars", 25)
MUSIC_MIN_VOL_DB = _THRESH_CFG.get("music_min_vol_db", -30)

# 通用中文词表从 lang_zh.json 读(缺省回退硬编码默认)
FILLER_WORDS = set(_LANG_CFG.get("filler_words", [
    "嗯", "对", "是", "行", "哎", "哦", "呵", "啊", "是的", "对的",
    "不是", "没有", "好", "好的", "嗯嗯", "对对", "是吧", "不一定",
    "嗯哼", "噢", "诶", "唉", "呃", "嘛", "吧", "呢", "了", "的",
]))
# 口语标记: 人称代词/疑问/语气词/连接词/时间指示词。车载导航 TTS 为祈使句, 绝不含这些;
# 命中关键词但含口语标记的短句(如"我们就先系好安全带""然后就突然减速""还前面右转现在很多人")
# 是真人对话, 不判 TTS。
_TTS_NEGATIVE_MARKERS = tuple(_LANG_CFG.get("tts_negative_markers", [
    "我", "你", "他", "她", "我们", "你们", "他们", "咱们", "咱",
    "您", "人家", "？", "吗", "吧", "呢", "呀", "嘛", "呗", "啊",
    "然后", "其实", "感觉", "觉得",
    "现在", "这个", "那个", "比较", "应该",
]))


def _is_filler(text):
    return text.strip() in FILLER_WORDS


def _is_tts(text):
    # 语音助手句式优先(即使含"呢/啊"也判 TTS, 因为语音助手回复会用语气词)
    if any(p in text for p in VOICE_ASSISTANT_PATTERNS):
        return True
    if any(m in text for m in _TTS_NEGATIVE_MARKERS):
        return False
    # 口语动词("系上"/"挂上"等)是真人特征, 导航 TTS 用"请系好"/"请挂"——避免"安全带"等关键词误标
    if any(w in text for w in ("系上", "挂上", "摁一下", "踩一下")):
        return False
    return any(kw in text for kw in TTS_KEYWORDS)


def _is_music(text, vol_db=0):
    t = text.lower().strip()
    if any(p in t for p in MUSIC_PATTERNS):
        return True
    if len(t) < 5 and vol_db < MUSIC_MIN_VOL_DB:
        return True
    has_cn = any(ord(c) > 127 for c in t)
    has_en = any(c.isalpha() and ord(c) < 128 for c in t)
    if has_cn and has_en and len(t) < MUSIC_MAX_CHARS:
        return True
    return False


# 热词纠错表: 直接使用 corrections 列表(含可选 context 标记)。
# context=True 的纠错仅在段落含汽车领域词汇时触发, 见 _apply_hotword_fix。
_HOTWORD_CORRECTIONS = _HW_CFG.get("corrections", [])

# 从 hotwords 带权重表展平出汽车领域上下文词表, 用于 context 守卫。
# 权重本身不参与判断(仅频率统计), 所有词一律纳入; 另补通用汽车语境词。
_HOTWORD_VOCAB = set()
for _cat, _words in _HW_CFG.get("hotwords", {}).items():
    if isinstance(_words, dict):
        _HOTWORD_VOCAB.update(_words.keys())
_HOTWORD_VOCAB.update(_HW_CFG.get("context_vocab", ["汽车", "车", "试驾", "销售"]))


def _build_qwen3_system_prompt():
    """从 hotwords 权重表构建 Qwen3-ASR 系统提示词, 用于 chat 端点模型级热词偏置。

    使用自然语句以"和"连接热词(非"、"词表格式), 避免模型在弱信号段
    将提示词内容当作语音转写(幻觉实测确认: 、列表+类别标签会被模型
    直接读出, 而自然语句不会)。仅纳入品牌车型名和高频领域术语,
    排除导航常用词(绿灯/前方/右转等)以免膨胀提示词并诱发幻觉。
    """
    hw = _HW_CFG.get("hotwords", {})
    pcfg = _HW_CFG.get("qwen3_prompt", {})

    def _top(cat, n=3, skip=None):
        skip = skip or set()
        words = hw.get(cat, {})
        if not isinstance(words, dict):
            return []
        return [w for w, _ in sorted(words.items(), key=lambda x: -x[1])
                if w not in skip][:n]

    def _join(words):
        """自然连接: 2词用'和', 3词用'、…和'"""
        if len(words) <= 1:
            return words[0] if words else ""
        if len(words) == 2:
            return f"{words[0]}和{words[1]}"
        return "、".join(words[:-1]) + f"和{words[-1]}"

    # prompt 文本/标签/skip-sets/categories 从 hotwords.json qwen3_prompt 段读(带回退)
    _preamble = pcfg.get("preamble", "请准确转写听到的语音，只转写实际出现的语音内容。")
    _scenario = pcfg.get("scenario", "这是汽车销售试驾录音")
    _voice_asst = pcfg.get("voice_assistant", "语音助手名称由配置指定。")
    _tech_label = pcfg.get("tech_label", "领域术语包括")
    _competitor_label = pcfg.get("competitor_label", "竞品有")
    _location_label = pcfg.get("location_label", "地点在")
    _prompt_categories = set(pcfg.get("prompt_categories",
        ["品牌与车型", "地域", "竞品对比", "语音交互", "销售与购车"]))
    _brand_skip = set(pcfg.get("brand_skip", []))  # 从 hotwords.json 读
    _tech_skip = set(pcfg.get("tech_skip", []))  # 从 hotwords.json 读

    parts = [_preamble, _scenario]
    # 品牌车型(排除品牌本身和非车型词)
    models = _top("品牌与车型", n=3, skip=_brand_skip)
    if models:
        parts.append(f"，车型{_join(models)}")
    parts.append("。")
    # 语音助手(高频纠错目标)
    parts.append(_voice_asst)
    # 领域专有术语(排除模型已能正确识别的常用词, 仅保留需偏置的术语)
    tech = []
    for _cat, _words in hw.items():
        if _cat in _prompt_categories:
            continue
        if isinstance(_words, dict):
            for _w, _wt in _words.items():
                if _wt >= 4 and _w not in _tech_skip:
                    tech.append((_w, _wt))
    tech.sort(key=lambda x: -x[1])
    if tech:
        parts.append(f"{_tech_label}{_join([w for w, _ in tech[:3]])}。")
    # 竞品
    competitors = _top("竞品对比", n=3)
    if competitors:
        parts.append(f"{_competitor_label}{_join(competitors)}。")
    # 地域
    locs = _top("地域", n=2)
    if locs:
        parts.append(f"{_location_label}{_join(locs)}。")

    return "".join(parts)


_QWEN3_SYSTEM_PROMPT = _build_qwen3_system_prompt()
logger.info(f"Qwen3 system prompt: {len(_QWEN3_SYSTEM_PROMPT)} chars, "
            f"chat endpoint={VLLM_CHAT_URL}")

# 幻觉指纹: 从 hotwords.json qwen3_prompt.fingerprints 读(带回退), 仅保留实际出现在提示词中的。
# 若出现在转写结果中, 说明模型在弱信号段将提示词内容当作语音输出, 应丢弃回退 SenseVoice。
_QWEN3_PROMPT_FINGERPRINTS = [
    _p for _p in _HW_CFG.get("qwen3_prompt", {}).get("fingerprints",
        ["领域术语包括", "语音助手名为", "销售试驾录音", "只转写实际出现",
         "品牌汽车的销售", "请准确转写听到", "竞品有", "地点在"])
    if _p in _QWEN3_SYSTEM_PROMPT
]

# 中文数字系统(语言固有属性, 留代码): 字符集与数字映射
NUM_CN_SET = "零一二三四五六七八九十百千万点两幺"
CN_DIGIT = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '幺': 1}
# 数字归一化正则: 中文数字字符类(留代码) + 单位前瞻(从 lang_zh.json num_units 读, 带回退) + "十(?=个)"
_NUM_UNITS = _LANG_CFG.get("num_units",
    ["公里", "千米", "米", "升", "度电", "度", "吨", "块", "个油", "秒", "分钟", "小时", "续航", "左右"])
NUM_RE = re.compile(
    r'[零一二三四五六七八九十百千万点两幺]{2,}'
    rf'|[零一二三四五六七八九两幺](?={"|".join(_NUM_UNITS)})'
    r'|十(?=个)')


def _cn2arab_int(s):
    """中文整数→阿拉伯, 处理十百千及口语省略(一百四→140)"""
    if not s:
        return ''
    s = re.sub(r'([百千])([一二三四五六七八九])$', r'\1\2十', s)
    if not any(u in s for u in '十百千万'):
        return ''.join(str(CN_DIGIT[c]) if c in CN_DIGIT else c for c in s)
    total, cur = 0, 0
    for c in s:
        if c in CN_DIGIT:
            cur = CN_DIGIT[c]
        elif c == '十':
            total += (cur or 1) * 10
            cur = 0
        elif c == '百':
            total += (cur or 1) * 100
            cur = 0
        elif c == '千':
            total += (cur or 1) * 1000
            cur = 0
        elif c == '万':
            total = (total + cur) * 10000
            cur = 0
    total += cur
    return str(total)


def _cn2arab(s):
    """中文数字串→阿拉伯, 对齐豆包风格(万位保留万字, 幺→1)"""
    if s in ('千万',):
        return s
    if '万' in s:
        left, _, right = s.partition('万')
        return (_cn2arab_int(left) if left else '1') + '万' + (_cn2arab_int(right) if right else '')
    if '点' in s:
        left, _, right = s.partition('点')
        return _cn2arab_int(left) + '.' + ''.join(str(CN_DIGIT[c]) for c in right if c in CN_DIGIT)
    return _cn2arab_int(s)


def _apply_hotword_fix(segments):
    """热词纠错后处理: 修正 ASR 常见听错(不依赖模型热词, 因 Qwen3 重转写会覆盖)。

    corrections 配置项可选 "context": true —— 仅在段落含汽车领域词汇
    (来自 hotwords 权重表)时才触发, 避免 "二元"→"达尔能源" 等常见词
    在非汽车语境下误判(如 "二元一次方程")。上下文检查基于纠错前的原文,
    且排除纠错词自身, 确保 示例词不因含子串 而通过守卫。
    """
    for seg in segments:
        t = seg.get('text', '')
        orig = t
        for c in _HOTWORD_CORRECTIONS:
            wrong, right = c["wrong"], c["right"]
            if wrong not in t:
                continue
            if c.get("context"):
                has_ctx = any(w in orig for w in _HOTWORD_VOCAB if w != wrong)
                if not has_ctx:
                    continue
            t = t.replace(wrong, right)
        seg['text'] = t
    return segments


def _normalize_numbers(segments):
    """中文数字→阿拉伯, 对齐豆包输出格式(导航距离/车数据/价格/型号)"""
    for seg in segments:
        t = seg.get('text', '')
        if any(c in t for c in NUM_CN_SET):
            seg['text'] = NUM_RE.sub(lambda m: _cn2arab(m.group(0)), t)
    return segments


def _calc_volume_db(segments, audio_data):
    for seg in segments:
        s = int(seg.get("start", 0) * 16)
        e = int(seg.get("end", 0) * 16)
        sl = audio_data[s:e] if e > s and e <= len(audio_data) else np.zeros(1, dtype=np.float32)
        rms = float(np.sqrt(np.mean(sl ** 2))) if len(sl) > 0 else 0.0
        seg["volume_db"] = round(20 * np.log10(max(rms, 1e-10)), 1)


def _detect_and_mark_tts(segments):
    """标记车载导航 TTS 段为 spk=-1。

    仅当短句本身命中导航关键词且不含口语标记(人称/疑问/语气词)时判为 TTS。
    不再做"说话人多数派"批量标记——那会把混入 TTS 聚类的真人短句误判为 TTS。
    """
    if not segments:
        return segments
    marked = 0
    for seg in segments:
        text = seg.get("text", "")
        if len(text) < TTS_MAX_CHARS and _is_tts(text):
            seg["spk"] = -1
            seg["spk_label"] = "TTS"
            marked += 1
    if marked:
        logger.warning(f"[tts] marked {marked} segments as TTS (keyword match)")
    return segments


def _filter_music(segments):
    if not segments:
        return segments
    kept = []
    removed = 0
    for seg in segments:
        text = seg.get("text", "")
        vol = seg.get("volume_db", -20)
        if _is_music(text, vol):
            removed += 1
        else:
            kept.append(seg)
    if removed:
        logger.info(f"Music filtered: {removed} segments removed")
    return kept


def _extract_emotion(raw_text):
    m = EMOTION_PATTERN.search(raw_text)
    return m.group(1).lower() if m else "neutral"


def _add_punc(text):
    if not text or len(text.strip()) < 2 or punc_model is None:
        return text
    try:
        res = punc_model.generate(input=text)
        if res and res[0].get("text"):
            return res[0]["text"].strip()
    except Exception as e:
        logger.warning(f"Punc failed: {e}")
    return text


def _qwen3_transcribe_sync(audio_slice):
    """通过 vLLM chat/completions 端点转写音频, 注入热词系统提示词实现模型级偏置。

    transcriptions 端点会忽略所有额外参数; chat 端点使用 chat_template.json,
    可将 system 消息注入模型上下文, 引导解码阶段输出正确专有名词。
    音频以 base64 data-URL 形式作为 user 消息的 audio_url 发送。
    """
    if len(audio_slice) < 3200:
        return None
    try:
        buf = io.BytesIO()
        sf.write(buf, audio_slice, 16000, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode()
        data_url = f"data:audio/wav;base64,{b64}"

        messages = []
        if _QWEN3_SYSTEM_PROMPT:
            messages.append({"role": "system", "content": _QWEN3_SYSTEM_PROMPT})
        messages.append({
            "role": "user",
            "content": [{"type": "audio_url", "audio_url": {"url": data_url}}],
        })

        r = http_requests.post(
            VLLM_CHAT_URL,
            json={
                "model": VLLM_MODEL,
                "messages": messages,
                "max_tokens": 1024,
                "temperature": 0,
            },
            timeout=60,
        )
        if r.status_code == 200:
            content = r.json()["choices"][0]["message"]["content"]
            # Qwen3-ASR 输出格式: "language Chinese<asr_text>实际文本"
            if "<asr_text>" in content:
                text = content.split("<asr_text>", 1)[1].strip()
            else:
                # 兜底: 去除可能的 "language X" 前缀
                m = re.match(r"language\s+\S+\s*", content)
                text = (content[m.end():] if m else content).strip()
            # 幻觉检测: 弱信号段模型可能将系统提示词内容当作语音输出,
            # 丢弃此类结果回退 SenseVoice 文本(由 _replace_one 保留原文)。
            for _fp in _QWEN3_PROMPT_FINGERPRINTS:
                if _fp in text:
                    logger.warning(f"vLLM hallucination (prompt leak): {text[:80]}")
                    return None
            return text
        logger.warning(f"vLLM HTTP {r.status_code}: {r.text[:200]}")
        return None
    except Exception as e:
        logger.warning(f"vLLM API failed: {e}")
        return None


def _merge_for_qwen3(segments, max_gap_ms=3000, max_dur_ms=60000):
    if not segments:
        return segments
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        same_spk = seg.get("spk") == prev.get("spk")
        gap = seg.get("start", 0) - prev.get("end", 0)
        prev_dur = prev.get("end", 0) - prev.get("start", 0)
        seg_dur = seg.get("end", 0) - seg.get("start", 0)
        if same_spk and gap < max_gap_ms and prev_dur + seg_dur < max_dur_ms:
            prev["text"] = prev.get("text", "") + seg.get("text", "")
            prev["end"] = max(prev.get("end", 0), seg.get("end", 0))
        else:
            merged.append(dict(seg))
    return merged


async def _replace_texts_with_qwen3(segments, audio_data):
    segments = _merge_for_qwen3(segments)
    logger.info(f"After qwen3 merge: {len(segments)} segments")

    async def _replace_one(seg):
        start_sample = int(seg.get("start", 0) * 16)
        end_sample = int(seg.get("end", 0) * 16)
        if end_sample <= start_sample or end_sample > len(audio_data):
            return
        audio_slice = audio_data[start_sample:end_sample]
        if len(audio_slice) < 3200:
            return
        async with _qwen3_sem:
            qwen_text = await run_in_threadpool(_qwen3_transcribe_sync, audio_slice)
        if qwen_text:
            seg["text"] = qwen_text

    await asyncio.gather(*[_replace_one(seg) for seg in segments])
    return segments


def _merge_short_segments(segments):
    if not segments:
        return segments
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        same_spk = seg.get("spk") == prev.get("spk")
        gap = seg.get("start", 0) - prev.get("end", 0)
        text = seg.get("text", "")
        dur = seg.get("end", 0) - seg.get("start", 0)
        is_short = dur < 1000 or len(text) < 3
        if same_spk and (_is_filler(text) or is_short or gap < 500):
            prev["text"] = prev.get("text", "") + text
            prev["end"] = max(prev.get("end", 0), seg.get("end", 0))
        else:
            merged.append(dict(seg))
    return merged


def _merge_small_speakers(segments, min_chars=None, min_speakers=None):
    if min_chars is None:
        min_chars = SPK_MIN_CHARS
    if not segments or len(segments) < 2:
        return segments

    spk_chars = {}
    spk_segs = {}
    spk_vols = {}
    for seg in segments:
        spk = seg["spk"]
        if spk < 0:
            continue
        spk_chars[spk] = spk_chars.get(spk, 0) + len(seg["text"])
        spk_segs[spk] = spk_segs.get(spk, 0) + 1
        spk_vols.setdefault(spk, []).append(seg.get("volume_db", -20))

    real_spks = {spk for spk in spk_chars if spk >= 0}
    small_spks = set()
    for spk in real_spks:
        chars = spk_chars[spk]
        segs = spk_segs[spk]
        avg_vol = sum(spk_vols[spk]) / len(spk_vols[spk]) if spk_vols[spk] else -20
        is_small = chars < min_chars
        is_fragmented = segs > 8 and chars / max(segs, 1) < 10
        is_quiet = avg_vol < -28
        if is_small or is_fragmented or (is_quiet and chars < 100):
            small_spks.add(spk)

    if not small_spks:
        return segments

    if len(small_spks) == len(real_spks):
        largest_spk = max(real_spks, key=lambda k: spk_chars[k])
        small_spks = {spk for spk in real_spks if spk != largest_spk}
        if not small_spks:
            return segments

    # min_speakers 下限: 合并后剩余说话人不得低于此数, 防止 mono 2人通话塌成1人。
    # 超量时只合并字数最少(最碎)的若干, 保留较大的使其不破下限。
    if min_speakers is not None:
        max_merge = max(0, len(real_spks) - min_speakers)
        if len(small_spks) > max_merge:
            keep_n = len(small_spks) - max_merge
            ordered = sorted(small_spks, key=lambda k: spk_chars[k], reverse=True)
            small_spks = set(ordered[keep_n:])
            if not small_spks:
                return segments

    for seg in segments:
        if seg.get("spk", 0) not in small_spks:
            continue
        seg_mid = (seg["start"] + seg["end"]) / 2
        best_target = None
        best_dist = float('inf')
        for other in segments:
            if other.get("spk", 0) == seg["spk"] or other.get("spk", 0) in small_spks or other.get("spk", 0) < 0:
                continue
            other_mid = (other["start"] + other["end"]) / 2
            dist = abs(seg_mid - other_mid)
            if dist < best_dist:
                best_dist = dist
                best_target = other["spk"]
        if best_target is not None:
            seg["spk"] = best_target
            seg["spk_label"] = f"Speaker_{best_target}"

    spk_map = {}
    next_id = 0
    for seg in segments:
        spk = seg.get("spk", 0)
        if spk < 0:
            continue
        if spk not in spk_map:
            spk_map[spk] = next_id
            next_id += 1
    for seg in segments:
        spk = seg.get("spk", 0)
        if spk >= 0:
            seg["spk"] = spk_map[spk]
            seg["spk_label"] = f"Speaker_{seg['spk']}"

    logger.info(f"merge_small_speakers: min_chars={min_chars}, min_spk={min_speakers}, "
                f"merged {len(small_spks)} small speakers, "
                f"final {next_id} speakers (was {len(real_spks)})")
    return segments


def _delete_fragmented_speakers(segments, min_segs=8, max_avg_chars=8, max_total_chars=200,
                                min_speakers=None):
    """删除碎片化背景音乐说话人(段多/每段极短/总字数少, 典型背景歌词)。
    与 _merge_small_speakers 不同: 直接删除而非合并, 避免歌词污染真实说话人文本。

    min_speakers: 删除后剩余说话人下限。非空时超量只删字数最少(最碎)的若干,
    防止 mono 2人通话的客户侧(常碎片化)被整段删除。None 时沿用"全碎不删"保护。
    """
    if not segments or len(segments) < 2:
        return segments
    spk_chars = {}
    spk_segs = {}
    for seg in segments:
        spk = seg.get("spk", 0)
        if spk < 0:
            continue
        spk_chars[spk] = spk_chars.get(spk, 0) + len(seg.get("text", ""))
        spk_segs[spk] = spk_segs.get(spk, 0) + 1
    real_spks = {spk for spk in spk_chars if spk >= 0}
    music_spks = set()
    for spk in real_spks:
        chars = spk_chars[spk]
        segs = spk_segs[spk]
        avg = chars / max(segs, 1)
        if segs >= min_segs and avg < max_avg_chars and chars < max_total_chars:
            music_spks.add(spk)
    # min_speakers 下限: 删除后剩余说话人不得低于此数。超量时只删字数最少(最碎)的若干。
    if min_speakers is not None:
        max_delete = max(0, len(real_spks) - min_speakers)
        if len(music_spks) > max_delete:
            ordered = sorted(music_spks, key=lambda k: spk_chars[k])  # 字数少→多
            music_spks = set(ordered[:max_delete])
    elif music_spks and len(music_spks) >= len(real_spks):
        # 原保护: 全碎则不删 (min_speakers=None 时沿用)
        music_spks = set()
    if not music_spks:
        return segments
    deleted = sum(1 for s in segments if s.get("spk", 0) in music_spks)
    logger.info(f"delete_fragmented_speakers: removed {deleted} segments from speakers {music_spks} "
                f"(fragmented background music)")
    return [s for s in segments if s.get("spk", 0) not in music_spks]


def _segment_embedding_slice(audio_data, seg, chunk=ATTR_CHUNK, min_samples=ATTR_MIN_SAMPLES):
    """取句子音频的定长窗口: 短则右侧零填, 长则取中段, 与 sv_chunk 输入一致。"""
    s = int(seg.get("start", 0) * 16)
    e = int(seg.get("end", 0) * 16)
    if e <= s or s < 0 or e > len(audio_data):
        return None
    sl = audio_data[s:e]
    if len(sl) < min_samples:
        return None
    if len(sl) >= chunk:
        mid = len(sl) // 2
        sl = sl[mid - chunk // 2: mid + chunk // 2]
    else:
        sl = np.pad(sl, (0, chunk - len(sl)), "constant")
    return np.ascontiguousarray(sl, dtype=np.float32)


def _sliding_window_diarize(audio_data):
    """滑窗声纹时间线: 1.5s窗口, 250ms步长 → ERes2NetV2 embedding → AHC聚类。

    与 ASR 完全解耦, 直接在原始音频上滑窗提声纹。每个窗口固定1.5s真实音频
    (无零填充退化), 250ms分辨率检测说话人切换。低能量窗口(静音)跳过。
    返回 [(start_ms, end_ms, spk_id), ...] 说话人时间线。
    """
    has_spk = getattr(asr_model, "spk_model", None) is not None
    if not has_spk or len(audio_data) < ATTR_CHUNK:
        logger.warning("[sliding_window] no spk_model or audio too short")
        return []

    WINDOW = ATTR_CHUNK                              # 24000 samples = 1.5s
    HOP = int(SW_HOP_MS * 16)                        # 250ms @ 16kHz
    ENERGY_THRESH = SW_ENERGY_THRESH

    # 自适应步长: 超长音频增大步长避免距离矩阵过大
    n_raw = max(0, (len(audio_data) - WINDOW) // HOP + 1)
    if n_raw > SW_MAX_WINDOWS:
        HOP = max(HOP, int(len(audio_data) / SW_MAX_WINDOWS))
        logger.info(f"[sliding_window] audio long, hop→{HOP / 16:.0f}ms ({n_raw}→"
                    f"{max(0, (len(audio_data) - WINDOW) // HOP + 1)} windows)")

    # 1. 滑窗切片 + 能量过滤(跳过静音)
    slices, offsets, skipped = [], [], 0
    for start in range(0, len(audio_data) - WINDOW + 1, HOP):
        sl = audio_data[start:start + WINDOW]
        rms = float(np.sqrt(np.mean(sl ** 2)))
        if rms < ENERGY_THRESH:
            skipped += 1
            continue
        slices.append(np.ascontiguousarray(sl, dtype=np.float32))
        offsets.append((start, start + WINDOW))

    if len(slices) < 4:
        logger.warning(f"[sliding_window] too few windows: {len(slices)} (skipped {skipped} silence)")
        return []
    logger.info(f"[sliding_window] {len(slices)} windows (skipped {skipped} silence), "
                f"hop={HOP / 16:.0f}ms")

    # 2. 批量提取 embedding
    all_embs = []
    for b in range(0, len(slices), ATTR_BATCH):
        batch = slices[b:b + ATTR_BATCH]
        try:
            res, _ = asr_model.spk_model.inference(
                data_in=batch,
                key=[f"sw_{b + j}" for j in range(len(batch))],
                fs=16000,
            )
            all_embs.append(np.asarray(res[0]["spk_embedding"]))
        except Exception as e:
            logger.warning(f"[sliding_window] embedding batch {b} failed: {e}")
            return []

    embs = np.concatenate(all_embs, axis=0)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)

    # 3. 两阶段 AHC 聚类: 先细粒度聚类(dist_thr), 再合并相近簇(merge_thr)
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist

    dist = pdist(embs, metric='cosine')
    Z = linkage(dist, method='average')
    labels = fcluster(Z, t=SW_DIST_THR, criterion='distance') - 1  # 0-indexed
    n_init = len(set(labels))

    # 阶段二: 簇中心间再聚类, 合并过细的簇
    unique_labels = sorted(set(labels))
    if n_init > 2:
        centers = np.stack([embs[labels == l].mean(0) for l in unique_labels])
        centers = centers / np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8, None)
        cd = pdist(centers, metric='cosine')
        if len(cd) > 0:
            Z2 = linkage(cd, method='average')
            merge_labels = fcluster(Z2, t=SW_MERGE_THR, criterion='distance') - 1
            label_map = {old: new for old, new in zip(unique_labels, merge_labels)}
            labels = np.array([label_map[l] for l in labels])
    n_spks = len(set(labels))

    # 4. 构建时间线
    timeline = [(s / 16.0, e / 16.0, int(labels[i])) for i, (s, e) in enumerate(offsets)]

    logger.warning(f"[sliding_window] DONE: {len(slices)} windows, {n_spks} speakers, "
                   f"{len(timeline)} timeline frames")
    if ATTR_DEBUG and n_spks <= 6:
        from collections import Counter
        spk_counts = Counter(labels)
        for sid, cnt in sorted(spk_counts.items()):
            logger.warning(f"[sliding_window] speaker {sid}: {cnt} windows "
                           f"({cnt * HOP / 16 / 1000:.1f}s speech)")
    return timeline


# 强制重聚类 k=2 时的可分性门槛: 两簇声纹中心余弦距离低于此值视为"同一声音被硬切",
# 放弃强分(保护单人/bot 独白)。bot(TTS) vs 真人 通常 >0.5, 同人切两半 <0.3。
FORCE_MIN_SEP = 0.35


def _force_recluster(segments, audio_data, n_spk, req_id=""):
    """兜底: 当后处理把说话人塌缩到 < n_spk 时, 用句级声纹强制 n_clusters 重聚类。

    绕过可能退化的 pyannote 时间线, 直接对每个句段提 ERes2NetV2 embedding,
    按 cosine 距离做 AgglomerativeClustering(n_clusters=n_spk) 强制分簇。
    仅在塌缩时由调用方触发, 正常录音零开销。窄带8kHz下声纹本身也退化, 但
    强制k能保证"出k人", 比塌成1人严格好。
    """
    if asr_model is None or getattr(asr_model, "spk_model", None) is None:
        logger.warning(f"[recluster][{req_id}] no spk_model, skip")
        return segments
    n_spk = max(2, int(n_spk))

    # 1. 取每个有效句段的定长音频切片
    items = []  # [(seg_index, slice), ...]
    for i, seg in enumerate(segments):
        if seg.get("spk", -1) < 0:
            continue
        sl = _segment_embedding_slice(audio_data, seg)
        if sl is not None:
            items.append((i, sl))
    if len(items) < n_spk:
        logger.warning(f"[recluster][{req_id}] too few embeddable segs {len(items)} < {n_spk}, skip")
        return segments

    # 2. 批量提 embedding (同 _sliding_window_diarize 的写法)
    slices = [np.ascontiguousarray(sl, dtype=np.float32) for _, sl in items]
    all_embs = []
    for b in range(0, len(slices), ATTR_BATCH):
        batch = slices[b:b + ATTR_BATCH]
        try:
            res, _ = asr_model.spk_model.inference(
                data_in=batch,
                key=[f"rc_{b + j}" for j in range(len(batch))],
                fs=16000,
            )
            all_embs.append(np.asarray(res[0]["spk_embedding"]))
        except Exception as e:
            logger.warning(f"[recluster][{req_id}] embedding batch {b} failed: {e}")
            return segments
    embs = np.concatenate(all_embs, axis=0)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)

    # 3. 强制 n_clusters 聚类 (cosine 距离, average linkage, 同 AHCCluster oracle 路径)
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics.pairwise import cosine_similarity
    dist = 1.0 - cosine_similarity(embs, embs)
    np.fill_diagonal(dist, 0.0)
    k = min(n_spk, embs.shape[0])
    model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    labels = model.fit_predict(dist)

    # 可分性守门: k=2 时若两簇声纹中心过近(同一声音被硬切), 放弃强分,
    # 避免把单人/bot 独白硬切成两人。
    if k == 2 and len(items) >= 2:
        mask0, mask1 = labels == 0, labels == 1
        if mask0.any() and mask1.any():
            c0 = embs[mask0].mean(0); c1 = embs[mask1].mean(0)
            c0 = c0 / (np.linalg.norm(c0) + 1e-8); c1 = c1 / (np.linalg.norm(c1) + 1e-8)
            sep = 1.0 - float(c0 @ c1)   # 簇中心余弦距离
            if sep < FORCE_MIN_SEP:
                logger.warning(f"[recluster][{req_id}] forced k=2 but centroid sep={sep:.3f} "
                               f"< {FORCE_MIN_SEP}, likely single voice, skip to avoid wrong split")
                return segments

    # 4. 写回 spk 并重编号 (spk<0 的 TTS/音乐段保持不变)
    for (i, _), lab in zip(items, labels):
        segments[i]["spk"] = int(lab)
    segments = _renumber_speakers(segments)
    from collections import Counter
    cnt = Counter(s["spk"] for s in segments if s.get("spk", -1) >= 0)
    logger.warning(f"[recluster][{req_id}] forced k={k} on {len(items)} segs, "
                   f"final speakers={len(cnt)}, dist={dict(cnt)}")
    return segments


# bot 锚定重判参数 (AI 邀约专用, 8kHz mono 短段声纹退化导致客户并进bot/短句翻转的修复)
BOT_NEAR_DIST = 0.30     # bot 核心邻域: 距离<此值的段同属 bot 稠密核心(TTS 最一致最频繁)
BOT_MIN_GAP = 0.12       # bot/非bot 切分的最小间隙, <此值视为无清晰边界 → 回退(守门)
BOT_NOTBOT_SEP = 0.50    # 非bot force-2 时两簇中心最小余弦距离, ≥此值才分系统IVR+客户, 否则1簇


def _bot_anchored_reassign(segments, audio_data, req_id=""):
    """AI 邀约专用: 识别 bot(最稠密一致的声纹核心)作锚, 按到 bot 中心的距离重判所有段,
    修两类错: (1)客户整片并进bot (2)短/套话句翻转。无清晰间距则回退原结果(守门)。

    思路: bot 是 TTS/固定人声, 段最多最一致 → embedding 空间最稠密。找稠密核心作锚,
    按到 bot 中心的距离排序取最大间隙切分 bot/非bot; 非bot 再聚 1~2 簇(客户/系统IVR)。
    仅 ai_invite 调用; 回退时返回原 segments, 由塌缩安全网兜底。
    """
    if asr_model is None or getattr(asr_model, "spk_model", None) is None:
        return segments

    # 1. 提所有 spk≥0 段的 embedding (同 _force_recluster)
    items = []  # [(seg_index, slice), ...]
    for i, seg in enumerate(segments):
        if seg.get("spk", -1) < 0:
            continue
        sl = _segment_embedding_slice(audio_data, seg)
        if sl is not None:
            items.append((i, sl))
    if len(items) < 3:
        logger.info(f"[botanchor][{req_id}] too few segs {len(items)}<3, skip")
        return segments

    slices = [np.ascontiguousarray(sl, dtype=np.float32) for _, sl in items]
    all_embs = []
    for b in range(0, len(slices), ATTR_BATCH):
        batch = slices[b:b + ATTR_BATCH]
        try:
            res, _ = asr_model.spk_model.inference(
                data_in=batch,
                key=[f"ba_{b + j}" for j in range(len(batch))],
                fs=16000,
            )
            all_embs.append(np.asarray(res[0]["spk_embedding"]))
        except Exception as e:
            logger.warning(f"[botanchor][{req_id}] embedding batch {b} failed: {e}")
            return segments
    embs = np.concatenate(all_embs, axis=0)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)

    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(embs, embs)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)

    # 2. 找 bot 锚: 邻居数(距离<BOT_NEAR_DIST)最多的段 = 稠密核心(TTS)
    neigh = (dist < BOT_NEAR_DIST).sum(axis=1)
    anchor = int(np.argmax(neigh))
    bot_core_mask = dist[anchor] < BOT_NEAR_DIST
    bot_core_n = int(bot_core_mask.sum())
    if bot_core_n < 2:
        logger.info(f"[botanchor][{req_id}] bot core too small ({bot_core_n}), skip")
        return segments
    bot_centroid = embs[bot_core_mask].mean(0)
    bot_centroid = bot_centroid / (np.linalg.norm(bot_centroid) + 1e-8)

    # 3. 所有点到 bot 中心的距离, 排序找最大间隙切分 bot/非bot
    d_to_bot = np.clip(1.0 - embs @ bot_centroid, 0.0, 2.0)
    order = np.argsort(d_to_bot)
    sorted_d = d_to_bot[order]
    gaps = np.diff(sorted_d)
    if len(gaps) == 0:
        return segments
    # 切分点必须把整个 bot 核心留在 bot 侧 (gap_idx+1 ≥ bot_core_n)
    gap_idx = int(np.argmax(gaps))
    max_gap = float(gaps[gap_idx])
    if gap_idx + 1 < bot_core_n:
        logger.warning(f"[botanchor][{req_id}] max gap splits bot core (pos{gap_idx}<{bot_core_n}), skip")
        return segments
    if max_gap < BOT_MIN_GAP:
        logger.warning(f"[botanchor][{req_id}] no clear gap max={max_gap:.3f}<{BOT_MIN_GAP}, "
                       f"dist range={sorted_d[0]:.3f}~{sorted_d[-1]:.3f}, skip")
        return segments
    bot_set = set(order[:gap_idx + 1].tolist())
    notbot_pos = [i for i in range(len(items)) if i not in bot_set]
    if len(notbot_pos) < 1:
        logger.info(f"[botanchor][{req_id}] all bot, no customer, skip")
        return segments

    # 4. 非bot 段: 默认 1 簇(客户); ≥4 段且 force-2 簇中心清晰可分(≥BOT_NOTBOT_SEP)
    #    且小子簇≥max(2,30%n)(平衡, 挡掉离群 bot 短句被切单例)才分2(系统IVR+客户)
    nb_embs = embs[notbot_pos]
    nb_labels = np.zeros(len(notbot_pos), dtype=int)
    if len(notbot_pos) >= 4:
        nb_dist = 1.0 - cosine_similarity(nb_embs, nb_embs)
        np.fill_diagonal(nb_dist, 0.0)
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        try:
            Z = linkage(squareform(nb_dist, checks=False), method='average')
            lab2 = fcluster(Z, t=2, criterion='maxclust') - 1
            m0, m1 = lab2 == 0, lab2 == 1
            if m0.any() and m1.any():
                c0 = nb_embs[m0].mean(0); c1 = nb_embs[m1].mean(0)
                c0 = c0 / (np.linalg.norm(c0) + 1e-8); c1 = c1 / (np.linalg.norm(c1) + 1e-8)
                smaller = min(int(m0.sum()), int(m1.sum()))
                if 1.0 - float(c0 @ c1) >= BOT_NOTBOT_SEP and smaller >= max(2, int(0.30 * len(notbot_pos))):
                    nb_labels = lab2
        except Exception:
            pass

    # 5. 写回: bot=0, 非bot 簇=1,2,... (spk<0 的 TTS/音乐段不动)
    for pos, i in enumerate(notbot_pos):
        segments[items[i][0]]["spk"] = int(nb_labels[pos]) + 1
    for i in bot_set:
        segments[items[i][0]]["spk"] = 0
    segments = _renumber_speakers(segments)

    from collections import Counter
    cnt = Counter(s["spk"] for s in segments if s.get("spk", -1) >= 0)
    dbot = sorted(round(float(x), 2) for x in d_to_bot)
    logger.warning(f"[botanchor][{req_id}] bot_core={bot_core_n} gap={max_gap:.3f}@pos{gap_idx} "
                   f"notbot={len(notbot_pos)} final={len(cnt)}spk dist={dict(cnt)} "
                   f"d_to_bot={dbot}")
    return segments


def _map_segments_by_overlap(segments, timeline):
    """native 路径: 每个 ASR 段取时间重叠最大的 native turn 的 spk。

    比 _map_segments_to_timeline 的中心投票更适于细 native 时间线(635 turns):
    中心投票在跨 turn 边界的粗 ASR 段会平手取错; 重叠多数与"native 直接对 manual"同方法(85%)。
    """
    if not timeline:
        return segments
    for seg in segments:
        if seg.get("spk", -1) < 0:
            continue
        s, e = seg["start"], seg["end"]
        best_spk, best_ov = seg.get("spk", -1), 0.0
        for ts, te, tl in timeline:
            ov = min(e, te) - max(s, ts)
            if ov > best_ov:
                best_ov, best_spk = ov, tl
        if best_ov > 0:
            seg["spk"] = int(best_spk)
            seg["spk_label"] = f"Speaker_{seg['spk']}"
    return segments


def _map_segments_to_timeline(segments, timeline):
    """将句级 segment 映射到滑窗说话人时间线, 取多数票。

    投票策略: 优先用窗口中心落在句时间范围内的窗口(中心投票),
    避免相邻说话人的 1.5s 窗口边缘泄漏污染短句归属。
    中心投票不足时回退到重叠投票, 仍不足则取最近窗口。
    TTS/音乐段 (spk<0) 不参与映射。映射后重编号说话人。
    """
    if not timeline:
        return segments

    from collections import Counter

    for seg in segments:
        if seg.get("spk", -1) < 0:
            continue  # TTS/音乐保持不变

        seg_start = seg.get("start", 0)
        seg_end = seg.get("end", 0)
        seg_mid = (seg_start + seg_end) / 2

        # 优先: 窗口中心落在句时间范围内(排除相邻说话人窗口边缘)
        center_votes = [spk_id for t_s, t_e, spk_id in timeline
                        if seg_start <= (t_s + t_e) / 2 <= seg_end]

        if len(center_votes) >= 2:
            winner = Counter(center_votes).most_common(1)[0][0]
        else:
            # 回退: 重叠投票(短句可能中心窗口不足)
            overlap_votes = [spk_id for t_s, t_e, spk_id in timeline
                             if t_e > seg_start and t_s < seg_end]
            if overlap_votes:
                winner = Counter(overlap_votes).most_common(1)[0][0]
            else:
                # 最后回退: 取时间最近的窗口
                nearest = min(timeline, key=lambda t: abs((t[0] + t[1]) / 2 - seg_mid))
                winner = nearest[2]

        seg["spk"] = winner
        seg["spk_label"] = f"Speaker_{winner}"

    _renumber_speakers(segments)
    return segments


def _get_pyannote_models():
    """懒加载 pyannote segmentation-3.0 (NPU) + wespeaker embedding (NPU)。

    wespeaker 的 compute_fbank 使用 kaldi fbank (FFT→复数 abs), NPU 的 aclnnAbs
    不支持 DT_COMPLEX64 (报错 161002)。解法: monkey-patch compute_fbank 在 CPU
    跑 FFT, 输出转回 NPU 跑 ResNet, 实现 44x 加速。
    """
    global _pyannote_seg_model, _pyannote_emb_model
    if _pyannote_seg_model is not None:
        return _pyannote_seg_model, _pyannote_emb_model
    try:
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        # HF_HOME 由启动脚本环境变量设置, 此处不硬编码路径
        import torch as _torch
        from pyannote.audio import Model as _PnModel
        _pyannote_seg_model = _PnModel.from_pretrained(
            "pyannote/segmentation-3.0",
            token=os.environ.get("HF_TOKEN", ""),
        )
        _pyannote_seg_model.eval()
        _pyannote_seg_model.to(DEVICE)
        _pyannote_emb_model = _PnModel.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM",
            token=os.environ.get("HF_TOKEN", ""),
        )
        _pyannote_emb_model.eval()
        # Monkey-patch: fbank 在 CPU 跑(FFT 产生复数, NPU aclnnAbs 不支持),
        # ResNet 在 NPU 跑(44x 加速)
        _orig_fbank = _pyannote_emb_model.compute_fbank
        def _cpu_fbank(waveform):
            dev = waveform.device
            return _orig_fbank(waveform.cpu()).to(dev)
        _pyannote_emb_model.compute_fbank = _cpu_fbank
        _pyannote_emb_model.to(DEVICE)
        logger.warning(f"[pyannote] seg-3.0 ({sum(p.numel() for p in _pyannote_seg_model.parameters())/1e6:.1f}M "
                       f"on {DEVICE}) + wespeaker ({sum(p.numel() for p in _pyannote_emb_model.parameters())/1e6:.1f}M "
                       f"on {DEVICE}, fbank→CPU patch) loaded")
    except Exception as e:
        logger.warning(f"[pyannote] model load failed: {e}")
        _pyannote_seg_model = None
        _pyannote_emb_model = None
    return _pyannote_seg_model, _pyannote_emb_model


def _get_native_diar_pipeline():
    """懒加载原生 speaker-diarization-3.1 pipeline (NPU + fbank 补丁)。
    分块跑避免全长聚类对 NPU 1e-6 数值差过敏(全长68%→分块85%)。
    """
    global _native_diar_pipeline, _native_diar_ws
    if _native_diar_pipeline is not None:
        return _native_diar_pipeline, _native_diar_ws
    try:
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        # HF_HOME 由启动脚本环境变量设置, 此处不硬编码路径
        import torch as _torch
        from pyannote.audio import Pipeline as _PnPipeline
        _native_diar_pipeline = _PnPipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=os.environ.get("HF_TOKEN", ""),
        )
        _native_diar_ws = _native_diar_pipeline._embedding.model_
        _dev = _torch.device(DEVICE)
        _native_diar_pipeline.to(_dev)
        _native_diar_ws.to(_dev)
        _orig_fbank = _native_diar_ws.compute_fbank
        def _cpu_fbank(waveform):
            dev = waveform.device
            return _orig_fbank(waveform.cpu()).to(dev)
        _native_diar_ws.compute_fbank = _cpu_fbank
        try:
            _native_diar_pipeline._embedding.device = _torch.device(DEVICE)
        except Exception:
            pass
        logger.warning(f"[native-diar] speaker-diarization-3.1 loaded on {DEVICE} "
                       f"(fbank→CPU patch, chunk={NATIVE_DIAR_CHUNK_S}s)")
    except Exception as e:
        logger.warning(f"[native-diar] load failed: {e}, will fallback to custom diar")
        _native_diar_pipeline = None
        _native_diar_ws = None
    return _native_diar_pipeline, _native_diar_ws


def _native_embed_turns(pipe, chunk_audio, turns_sec, sr):
    """对一块内的 turns 提 wespeaker 声纹(中段1.5s, fbank已patch)。返回归一化 (n,256)。"""
    import torch as _torch
    chunk = sr * 3 // 2
    slices = []
    for ts, te, lab in turns_sec:
        mid = (ts + te) / 2
        s = int(max(0, mid * sr - chunk // 2))
        sl = chunk_audio[s:s + chunk]
        if len(sl) < chunk:
            sl = np.pad(sl, (0, chunk - len(sl)))
        slices.append(np.ascontiguousarray(sl, dtype=np.float32))
    if not slices:
        return np.zeros((0, 256))
    embs = []
    for b in range(0, len(slices), ATTR_BATCH):
        batch = slices[b:b + ATTR_BATCH]
        wf = _torch.from_numpy(np.stack(batch)).unsqueeze(1).float().to(DEVICE)
        with _torch.no_grad():
            e = pipe._embedding(wf)
            e = e.cpu().numpy() if hasattr(e, 'cpu') else np.asarray(e)
        embs.append(e)
    embs = np.concatenate(embs, axis=0)
    return embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)


def _pyannote_diarize_native(audio_data, oracle_num=None):
    """原生 speaker-diarization-3.1 (分块+跨块拼缝)。长录音(>chunk)分块跑(每块85%),
    跨块用 wespeaker centroid 余弦 2x2 最优匹配对齐全局说话人。返回 [(start_ms,end_ms,spk_id)]。
    全长单跑因 NPU 聚类过敏仅68%; 分块达85%。短录音(<=chunk)直接跑。
    """
    pipe, ws = _get_native_diar_pipeline()
    if pipe is None or len(audio_data) < 160000:
        return []
    import torch as _torch
    sr = 16000
    n = len(audio_data)
    chunk_len = NATIVE_DIAR_CHUNK_S * sr
    n_spk = max(2, min(int(oracle_num), 4)) if oracle_num is not None else 2

    if n <= chunk_len:
        wf = _torch.from_numpy(np.ascontiguousarray(audio_data, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        ann = pipe({"waveform": wf, "sample_rate": sr}, num_speakers=n_spk)
        turns = [(tr.start, tr.end, lab) for tr, _, lab in ann.speaker_diarization.itertracks(yield_label=True)]
        labs = sorted({t[2] for t in turns})
        lab_map = {l: i for i, l in enumerate(labs)}
        logger.warning(f"[native-diar] single chunk: {len(turns)} turns, {len(labs)} speakers")
        return [(t[0] * 1000, t[1] * 1000, lab_map[t[2]]) for t in turns]

    nchunk = int(np.ceil(n / chunk_len))
    all_turns = []
    for ci in range(nchunk):
        cs_sec = ci * NATIVE_DIAR_CHUNK_S
        cs = ci * chunk_len
        ce = min((ci + 1) * chunk_len, n)
        a = np.ascontiguousarray(audio_data[cs:ce], dtype=np.float32)
        wf = _torch.from_numpy(a).unsqueeze(0).to(DEVICE)
        ann = pipe({"waveform": wf, "sample_rate": sr}, num_speakers=2)
        ctrs = [(tr.start, tr.end, lab) for tr, _, lab in ann.speaker_diarization.itertracks(yield_label=True)]
        embs = _native_embed_turns(pipe, a, ctrs, sr)
        for j, (ts, te, lab) in enumerate(ctrs):
            all_turns.append({"s": (cs_sec + ts) * 1000, "e": (cs_sec + te) * 1000,
                              "ci": ci, "lab": lab,
                              "emb": embs[j] if j < len(embs) else np.zeros(256)})

    chunk_labs = {ci: sorted({t["lab"] for t in all_turns if t["ci"] == ci}) for ci in range(nchunk)}
    glob_cent = {}
    lab_map = {}
    def cents_of(ci, lab):
        c = np.mean([t["emb"] for t in all_turns if t["ci"] == ci and t["lab"] == lab], axis=0)
        return c / (np.linalg.norm(c) + 1e-8)
    for j, lab in enumerate(chunk_labs[0][:2]):
        lab_map[(0, lab)] = j
        glob_cent[j] = cents_of(0, lab)
    for ci in range(1, nchunk):
        labs = chunk_labs[ci]
        g = list(glob_cent.keys())[:2]
        if len(labs) >= 2:
            o1 = float(cents_of(ci, labs[0]) @ glob_cent[g[0]] + cents_of(ci, labs[1]) @ glob_cent[g[1]])
            o2 = float(cents_of(ci, labs[0]) @ glob_cent[g[1]] + cents_of(ci, labs[1]) @ glob_cent[g[0]])
            if o1 >= o2:
                lab_map[(ci, labs[0])] = g[0]; lab_map[(ci, labs[1])] = g[1]
            else:
                lab_map[(ci, labs[0])] = g[1]; lab_map[(ci, labs[1])] = g[0]
        elif len(labs) == 1:
            lab_map[(ci, labs[0])] = max(glob_cent, key=lambda k: float(cents_of(ci, labs[0]) @ glob_cent[k]))
        for gx in glob_cent:
            ae = [t["emb"] for t in all_turns if lab_map.get((t["ci"], t["lab"])) == gx]
            if ae:
                glob_cent[gx] = np.mean(ae, axis=0)
                glob_cent[gx] /= (np.linalg.norm(glob_cent[gx]) + 1e-8)

    timeline = [(t["s"], t["e"], lab_map.get((t["ci"], t["lab"]), 0)) for t in all_turns]
    n_spks = len(set(lab_map.values())) if lab_map else 1
    logger.warning(f"[native-diar] DONE: {len(timeline)} turns, {n_spks} speakers "
                   f"({nchunk} chunks stitched)")
    return timeline


def _pyannote_diarize(audio_data, oracle_num=None):
    """路由: 优先原生 pipeline(分块,85%), 失败/空回退自研集成(64%)。"""
    global _last_diar_native
    if USE_NATIVE_DIAR:
        try:
            tl = _pyannote_diarize_native(audio_data, oracle_num)
            if tl:
                _last_diar_native = True
                return tl
            logger.warning("[pyannote] native returned empty, fallback to custom")
        except Exception as e:
            logger.warning(f"[pyannote] native failed: {e}, fallback to custom")
    _last_diar_native = False
    return _pyannote_diarize_custom(audio_data, oracle_num)


def _pyannote_diarize_custom(audio_data, oracle_num=None):
    """混合 diarization: pyannote 帧级切换检测 (NPU) + wespeaker 声纹 (CPU) + AHC。

    1. segmentation-3.0 在 NPU 上推理 10s 非重叠块 → 17ms 帧级说话人概率
    2. 块内平滑 + argmax → 说话人切换点 → 切分段
    3. wespeaker 在 CPU 上批量提取 embedding (256维, 与 segmentation 联合训练)
    4. 两阶段 AHC 聚类 (wespeaker 距离分布与 ERes2NetV2 不同, 用更高阈值)
    5. 返回 [(start_ms, end_ms, spk_id), ...] 时间线

    oracle_num: 调用方显式指定说话人数(如邀约2人)。非空时直接以此值做
    maxclust 强制聚类, 不走特征值间隙自适应——修复 speaker_count 对 ≥10s
    mono 录音不生效的问题。
    """
    seg_model, emb_model = _get_pyannote_models()
    if seg_model is None or emb_model is None or len(audio_data) < 160000:
        logger.warning("[pyannote] model unavailable, falling back to empty timeline")
        return []

    import torch as _torch
    CHUNK = 160000
    BATCH = 8
    FRAME_MS = 10000.0 / 589
    THRESH = PYANNOTE_THRESH
    MIN_SEG = PYANNOTE_MIN_SEG_MS

    # 1. segmentation 推理 (NPU, 批量)
    chunks = []
    for i in range(0, len(audio_data) - CHUNK + 1, CHUNK):
        chunks.append(np.ascontiguousarray(audio_data[i:i + CHUNK], dtype=np.float32))
    if not chunks:
        return []
    if len(chunks[-1]) < CHUNK:
        chunks[-1] = np.pad(chunks[-1], (0, CHUNK - len(chunks[-1])))

    all_probs = []
    with _torch.no_grad():
        for b in range(0, len(chunks), BATCH):
            batch = chunks[b:b + BATCH]
            x = _torch.from_numpy(np.stack(batch)).unsqueeze(1).float().to(DEVICE)
            out = seg_model(x)
            probs = _torch.softmax(out, dim=-1)
            spk = _torch.zeros(probs.shape[0], probs.shape[1], 3)
            spk[:, :, 0] = probs[:, :, 1] + probs[:, :, 4] + probs[:, :, 5]
            spk[:, :, 1] = probs[:, :, 2] + probs[:, :, 4] + probs[:, :, 6]
            spk[:, :, 2] = probs[:, :, 3] + probs[:, :, 5] + probs[:, :, 6]
            all_probs.append(spk.cpu().numpy())
    all_probs = np.concatenate(all_probs, axis=0)
    logger.info(f"[pyannote] seg inference: {all_probs.shape[0]} chunks, {all_probs.shape}")

    # 2. 块内平滑 + 说话人切换检测 → 段
    segments = []
    for c in range(all_probs.shape[0]):
        pc = all_probs[c].copy()
        for s in range(3):
            pc[:, s] = np.convolve(pc[:, s], np.ones(20) / 20, mode='same')
        dom = np.argmax(pc, axis=1)
        mx = pc.max(axis=1)
        act = mx > THRESH
        seg_start = seg_spk = None
        for f in range(589):
            if act[f]:
                spk_id = dom[f]
                if seg_start is None:
                    seg_start, seg_spk = f, spk_id
                elif spk_id != seg_spk:
                    ms_s = c * 10000 + seg_start * FRAME_MS
                    ms_e = c * 10000 + f * FRAME_MS
                    if ms_e - ms_s >= MIN_SEG:
                        segments.append((ms_s, ms_e))
                    seg_start, seg_spk = f, spk_id
            else:
                if seg_start is not None:
                    ms_s = c * 10000 + seg_start * FRAME_MS
                    ms_e = c * 10000 + f * FRAME_MS
                    if ms_e - ms_s >= MIN_SEG:
                        segments.append((ms_s, ms_e))
                    seg_start = seg_spk = None
        if seg_start is not None:
            ms_s = c * 10000 + seg_start * FRAME_MS
            ms_e = c * 10000 + 589 * FRAME_MS
            if ms_e - ms_s >= MIN_SEG:
                segments.append((ms_s, ms_e))
    logger.info(f"[pyannote] {len(segments)} segments from change detection")

    if len(segments) < 4:
        return []

    # 3. wespeaker embedding (CPU, 批量)
    WINDOW = ATTR_CHUNK
    valid_segs, slices = [], []
    for ms_s, ms_e in segments:
        s = int(ms_s * 16)
        e = int(ms_e * 16)
        sl = audio_data[s:e]
        if len(sl) < ATTR_MIN_SAMPLES:
            continue
        if len(sl) >= WINDOW:
            mid = len(sl) // 2
            sl = sl[mid - WINDOW // 2: mid + WINDOW // 2]
        else:
            sl = np.pad(sl, (0, WINDOW - len(sl)))
        slices.append(np.ascontiguousarray(sl, dtype=np.float32))
        valid_segs.append((ms_s, ms_e))

    if len(slices) < 4:
        return []

    all_embs = []
    with _torch.no_grad():
        for b in range(0, len(slices), ATTR_BATCH):
            batch = slices[b:b + ATTR_BATCH]
            x = _torch.from_numpy(np.stack(batch)).unsqueeze(1).float().to(DEVICE)
            emb = emb_model(x)
            all_embs.append(emb.cpu().numpy())
    embs = np.concatenate(all_embs, axis=0)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)
    logger.info(f"[pyannote] embeddings: {embs.shape}")

    # 4. AHC 聚类: 特征值间隙法自适应说话人数量 (2~4人)。
    # cosine 相似度矩阵的大特征值数量 = 说话人数量, 无需预设。
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist

    embs_norm = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)
    sim = embs_norm @ embs_norm.T
    eigvals = np.sort(np.linalg.eigvalsh(sim))[::-1]
    if oracle_num is not None:
        # 调用方显式指定人数(如邀约2人): 直接强制, 不走特征值间隙自适应
        n_spk = max(2, min(int(oracle_num), 4))
        src = "oracle"
    elif len(eigvals) >= 5:
        ratios = eigvals[:5] / (eigvals[1:6] + 1e-8)
        n_spk = max(2, min(int(np.argmax(ratios[:4])) + 1, 4))
        src = "eigen"
    else:
        n_spk = 2
        src = "default"
    logger.info(f"[pyannote] eigenvalues: {eigvals[:6].round(2)}, n_spk={n_spk} ({src})")

    dist = pdist(embs_norm, metric='cosine')
    Z = linkage(dist, method='average')
    labels = fcluster(Z, t=n_spk, criterion='maxclust') - 1
    # 5. 构建时间线
    timeline = [(valid_segs[i][0], valid_segs[i][1], int(labels[i]))
                for i in range(len(valid_segs))]
    n_spks = len(set(labels))
    logger.warning(f"[pyannote] DONE: {len(timeline)} segments, {n_spks} speakers")
    return timeline
    """句级声纹归属: 对每个句子的实际音频提 embedding, 余弦匹配说话人中心重判 spk。

    取代 distribute_spk 的时间重叠投票——直接用句子音频声纹匹配聚类中心,
    修复短句/说话人切换点被时间投票误判的问题。仅重判 spk>=0 的真人段,
    TTS/音乐(spk<0)保持不变; embedding 提取失败则保留原标签。
    """
    has_spk = getattr(asr_model, "spk_model", None) is not None
    logger.warning(f"[attr] ENTER segments={len(segments)} has_spk_model={has_spk}")
    if asr_model is None or not has_spk:
        logger.warning("[attr] early-return: no asr_model/spk_model")
        return segments
    real_idx = [i for i, s in enumerate(segments) if s.get("spk", -1) >= 0]
    if len(real_idx) < 2:
        logger.warning(f"[attr] early-return: real_idx={len(real_idx)}<2")
        return segments

    slices, idx2row = [], {}
    for i in real_idx:
        sl = _segment_embedding_slice(audio_data, segments[i])
        if sl is None:
            continue
        idx2row[i] = len(slices)
        slices.append(sl)
    if len(slices) < 2:
        logger.warning(f"[attr] early-return: slices={len(slices)}<2 (min_samples filter)")
        return segments

    all_embs = []
    for b in range(0, len(slices), ATTR_BATCH):
        batch = slices[b:b + ATTR_BATCH]
        try:
            res, _ = asr_model.spk_model.inference(
                data_in=batch,
                key=[f"attr_{b + j}" for j in range(len(batch))],
                fs=16000,
            )
            emb = res[0]["spk_embedding"]
            all_embs.append(np.asarray(emb))
        except Exception as e:
            logger.warning(f"[attr] early-return: embedding 提取失败(batch {b}): {e}")
            return segments
    embs = np.concatenate(all_embs, axis=0)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)

    # 迭代归属: 每轮用当前标签重建说话人中心再重判, 逐步净化被时间投票污染的中心。
    # distribute_spk 按时间重叠投票会把对方短插话塞进主导说话人, 污染其中心,
    # 使对方短句声纹反而更接近污染中心; 多轮重建让中心逐步回归纯嗓音均值。
    init_spks = sorted({segments[i]["spk"] for i in idx2row})
    total_changed = 0
    pass_idx = 0
    for pass_idx in range(ATTR_PASSES):
        spk_ids = sorted({segments[i]["spk"] for i in idx2row})
        centers = {}
        for sid in spk_ids:
            rows = [idx2row[i] for i in idx2row if segments[i]["spk"] == sid]
            if rows:
                centers[sid] = embs[rows].mean(0)
        if len(centers) < 2:
            logger.warning(f"[attr] early-return: centers={len(centers)}<2 (pass {pass_idx})")
            return segments
        center_ids = sorted(centers.keys())
        center_mat = np.stack([centers[s] for s in center_ids])
        center_mat = center_mat / np.clip(np.linalg.norm(center_mat, axis=1, keepdims=True), 1e-8, None)
        if ATTR_DEBUG:
            for sid in center_ids:
                rows = [idx2row[i] for i in idx2row if segments[i]["spk"] == sid]
                logger.warning(f"[attr-debug] p{pass_idx} center s{sid} n={len(rows)} segs={rows}")

        changed = 0
        flips = []
        for i in idx2row:
            sims = center_mat @ embs[idx2row[i]]
            best = int(np.argmax(sims))
            cur_spk = segments[i]["spk"]
            cur_row = center_ids.index(cur_spk) if cur_spk in center_ids else -1
            cur_sim = float(sims[cur_row]) if cur_row >= 0 else -1.0
            if ATTR_DEBUG:
                sim_str = " ".join(f"s{center_ids[k]}={float(sims[k]):.3f}" for k in range(len(center_ids)))
                txt = (segments[i].get("text", "") or "")[:12]
                st = int(segments[i].get("start", 0))
                dur = int(segments[i].get("end", 0)) - st
                logger.warning(f"[attr-debug] p{pass_idx} seg{i} t={st}ms dur={dur}ms spk={cur_spk} "
                               f"txt='{txt}' {sim_str} best=s{center_ids[best]} "
                               f"diff={float(sims[best]) - cur_sim:+.3f}")
            if center_ids[best] != cur_spk and float(sims[best]) - cur_sim > ATTR_MARGIN:
                segments[i]["spk"] = center_ids[best]
                segments[i]["spk_label"] = f"Speaker_{center_ids[best]}"
                changed += 1
                flips.append(f"seg{i}:{cur_spk}->{center_ids[best]}(d={float(sims[best]) - cur_sim:.3f})")
        total_changed += changed
        logger.warning(f"[attr] pass{pass_idx}: centers={len(centers)} spks={spk_ids} "
                       f"changed={changed} flips=[{', '.join(flips)}]")
        if changed == 0:
            break  # 收敛, 提前退出

    spk_map, nid = {}, 0
    for seg in segments:
        spk = seg.get("spk", -1)
        if spk >= 0 and spk not in spk_map:
            spk_map[spk] = nid
            nid += 1
    for seg in segments:
        spk = seg.get("spk", -1)
        if spk >= 0:
            seg["spk"] = spk_map[spk]
            seg["spk_label"] = f"Speaker_{seg['spk']}"

    logger.warning(f"[attr] DONE: real_idx={len(real_idx)} slices={len(slices)} "
                   f"passes={pass_idx + 1} init_spks={init_spks} "
                   f"total_changed={total_changed} final_spks={nid} margin={ATTR_MARGIN}")
    return segments


# 句子切分标点: 从 lang_zh.json sentence_split_chars 读(带回退)。SENT_SPLIT_CHARS 供 _split_by_punctuation 复用。
SENT_SPLIT_CHARS = _LANG_CFG.get("sentence_split_chars", "。！？；\n")
_SENT_SPLIT_RE = re.compile(r'([' + re.escape(SENT_SPLIT_CHARS) + r'])')

# 应答词: 听者短促反馈(对/嗯/好/真的/可以的…)。声纹因过短+零填充而退化,
# 常被误判为主讲人; 这类词按话轮归属 = 与最近长句说话人不同的另一方。
# backchannel_words 从 lang_zh.json 读(带回退), 拼成正则交替分支。
_BC_WORDS = _LANG_CFG.get("backchannel_words",
    ["对", "嗯", "呃", "好", "哦", "啊", "嘿", "哈", "哎", "噢", "嗯哼", "好嘞", "好的",
     "对呀", "对对", "嗯嗯", "嗯好", "是的", "是啊", "真的", "可以", "可以呀", "行的",
     "行呀", "没问题", "对的", "可以的"])
_BACKCHANNEL_RE = re.compile(
    r'^(?:(?:' + "|".join(map(re.escape, _BC_WORDS)) + r')[，。！？、；\s]*)+$'
)


def _reattribute_backchannels(segments):
    """短促应答词按话轮重判 spk。

    应答词(对/嗯/好/真的/可以的…)是听者反馈, 其 1.5s 零填充声纹常被误判为
    当前主讲人。仅当恰好 2 个真人说话人时, 把这类短句改判为与最近长句(≥阈值)
    说话人不同的另一方——即听者。长句与非应答词不受影响。
    """
    real_spks = sorted({s.get("spk", -1) for s in segments if s.get("spk", -1) >= 0})
    if len(real_spks) != 2:
        return segments  # 仅 2 人对话场景适用
    other = {real_spks[0]: real_spks[1], real_spks[1]: real_spks[0]}

    def _is_long_content(j):
        s = segments[j]
        if s.get("spk", -1) < 0:
            return False
        d = s.get("end", 0) - s.get("start", 0)
        return d >= ATTR_BACKCHANNEL_MS

    changed = []
    for i, seg in enumerate(segments):
        spk = seg.get("spk", -1)
        if spk < 0:
            continue
        dur = seg.get("end", 0) - seg.get("start", 0)
        text = (seg.get("text", "") or "").strip()
        if dur >= ATTR_BACKCHANNEL_MS or not _BACKCHANNEL_RE.match(text):
            continue
        # 最近的较长内容句: 前向优先, 不足再后向
        anchor_spk = None
        for j in range(i - 1, -1, -1):
            if _is_long_content(j):
                anchor_spk = segments[j]["spk"]
                break
        if anchor_spk is None:
            for j in range(i + 1, len(segments)):
                if _is_long_content(j):
                    anchor_spk = segments[j]["spk"]
                    break
        if anchor_spk is None:
            continue
        new_spk = other.get(anchor_spk)
        if new_spk is not None and new_spk != spk:
            seg["spk"] = new_spk
            seg["spk_label"] = f"Speaker_{new_spk}"
            changed.append(f"seg{i}'{text[:8]}'{spk}->{new_spk}")
    if changed:
        logger.warning(f"[backchannel] reattributed {len(changed)} to listener: "
                       f"[{', '.join(changed)}]")
    return segments


def _split_by_punctuation(segments):
    result = []
    for seg in segments:
        text = seg.get("text", "")
        parts = _SENT_SPLIT_RE.split(text)
        sentences = []
        i = 0
        while i < len(parts):
            s = parts[i]
            if i + 1 < len(parts) and parts[i + 1] in SENT_SPLIT_CHARS:
                s += parts[i + 1]
                i += 2
            else:
                i += 1
            s = s.strip()
            if s:
                sentences.append(s)
        if len(sentences) <= 1:
            result.append(seg)
            continue
        start = seg.get("start", 0)
        end = seg.get("end", 0)
        dur = end - start
        total_chars = sum(len(s) for s in sentences)
        for sent in sentences:
            ratio = len(sent) / total_chars if total_chars > 0 else 1
            part_dur = int(dur * ratio)
            new_seg = dict(seg)
            new_seg["text"] = sent
            new_seg["start"] = start
            new_seg["end"] = start + part_dur
            start = start + part_dur
            result.append(new_seg)
    logger.info(f"split_by_punctuation: {len(segments)} -> {len(result)} segments")
    return result


gender_model = None


def _detect_gender(segments, audio_data):
    if gender_model is None:
        return segments
    for seg in segments:
        if seg.get("spk", 0) < 0:
            seg["gender"] = "unknown"
            continue
        s = int(seg.get("start", 0) * 16)
        e = int(seg.get("end", 0) * 16)
        sl = audio_data[s:e] if e > s and e <= len(audio_data) else None
        if sl is None or len(sl) < 3200:
            seg["gender"] = "unknown"
            continue
        try:
            res = gender_model.generate(input=sl, cache={})
            if res and res[0].get("text"):
                label = res[0]["text"].strip().lower()
                seg["gender"] = label if label in ("male", "female") else "unknown"
            else:
                seg["gender"] = "unknown"
        except Exception:
            seg["gender"] = "unknown"
    return segments


def parse_asr_result_with_spk(res_list):
    full_text = ""
    segments = []

    for item in res_list:
        sentence_info = item.get("sentence_info", [])
        if sentence_info:
            for sent in sentence_info:
                raw_sentence = sent.get("sentence", "").strip()
                emotion = _extract_emotion(raw_sentence)
                text = PATTERN_SPECIAL.sub("", raw_sentence)
                text = PATTERN_REPEAT.sub(r"\1", text)
                text = PATTERN_SPACE.sub("", text)

                spk_id = sent.get("spk", -1)
                start_ms = sent.get("start", 0)
                end_ms = sent.get("end", 0)

                spk_label = f"Speaker_{spk_id}"

                if text:
                    segments.append({
                        "spk": spk_id,
                        "spk_label": spk_label,
                        "start": start_ms,
                        "end": end_ms,
                        "text": text,
                        "emotion": emotion,
                    })
            item_text = item.get("text", "").strip()
            item_text = PATTERN_SPECIAL.sub("", item_text)
            item_text = PATTERN_REPEAT.sub(r"\1", item_text)
            item_text = PATTERN_SPACE.sub("", item_text)
            full_text += item_text
        else:
            raw_text = item.get("text", "").strip()
            raw_text = PATTERN_SPECIAL.sub("", raw_text)
            raw_text = PATTERN_REPEAT.sub(r"\1", raw_text)
            raw_text = PATTERN_SPACE.sub("", raw_text)
            full_text += raw_text

    full_text = full_text.strip()

    spk_texts = {}
    for seg in segments:
        label = seg["spk_label"]
        if label not in spk_texts:
            spk_texts[label] = []
        spk_texts[label].append(seg["text"])

    speaker_summary = {}
    for label, texts in spk_texts.items():
        speaker_summary[label] = "".join(texts)

    return full_text, segments, speaker_summary


def parse_asr_result(res_list):
    full_text = ""
    for item in res_list:
        sentence_info = item.get("sentence_info", [])
        if sentence_info:
            for sent in sentence_info:
                text = sent.get("sentence", "").strip()
                text = PATTERN_SPECIAL.sub("", text)
                if text:
                    full_text += text
        else:
            raw_text = item.get("text", "").strip()
            raw_text = PATTERN_SPECIAL.sub("", raw_text)
            full_text += raw_text
    full_text = PATTERN_REPEAT.sub(r"\1", full_text)
    full_text = PATTERN_SPACE.sub("", full_text)
    return full_text.strip()


def _renumber_speakers(segments):
    """真人 spk 按升序重编号为 0..N-1; spk<0 (TTS/音乐) 保持不变。保留 channel 字段溯源。"""
    spk_map, nid = {}, 0
    for seg in segments:
        spk = seg.get("spk", -1)
        if spk >= 0 and spk not in spk_map:
            spk_map[spk] = nid
            nid += 1
    for seg in segments:
        spk = seg.get("spk", -1)
        if spk >= 0:
            seg["spk"] = spk_map[spk]
            seg["spk_label"] = f"Speaker_{seg['spk']}"
    return segments


async def _postprocess_segments(segments, audio_data, do_qwen3, channel_mode=False, req_id="",
                               timeline_task=None, min_speakers=None, force_oracle=None):
    """运行句子级后处理(原 enable_spk 分支 887-912 序列)。

    channel_mode=True 时跳过说话人归因/合并/删除三步: 声道已直接赋值 spk,
    无需 _attribute_spk_by_embedding / _merge_small_speakers / _delete_fragmented_speakers
    (它们会误合并/删除按声道区分的说话人)。

    timeline_task: 外部预启动的 pyannote diarization asyncio.Task, 与 ASR 并行执行。
    pyannote 只读 audio_data, 不依赖 ASR 输出, 可安全并行。传 None 则在此处串行启动。

    min_speakers: 说话人下限(floor)。非空时 _merge_small/_delete_fragmented 合并/删除
    不得低于此数, 且最终若塌缩到此数以下会触发 _force_recluster 兜底。可由 caller
    (speaker_count) 或自动路由(AI 邀约=8k+mono)设置, 不强制 pyannote 聚类数。
    force_oracle: 仅 caller 显式指定时(speaker_count)才强制 _pyannote_diarize 的
    maxclust 聚类数。自动路由不传此值, 避免单句/单人录音被硬切两人。None 时行为不变。
    """
    segments = _merge_short_segments(segments)
    _calc_volume_db(segments, audio_data)
    # TTS 推迟到 Qwen3 断句后统一标记(见下方): 此处 raw ASR 文本常含误识别关键词
    # (如把"更稳吧"听成"右转"), 提前标记会误判, 且第二次 _detect_and_mark_tts 只增不删,
    # 误判会残留到最后。仅凭 Qwen3 校正后文本判定可消除这类假阳性。
    segments = _filter_music(segments)
    if not channel_mode:
        # 仅清理过小 AHC 聚类; 声纹归属推迟到 _split_by_punctuation 之后,
        # 避免对跨说话人的长合并段取 1.5s 中切片导致整段误判。
        segments = _merge_small_speakers(segments, min_speakers=min_speakers)
    segments = _merge_short_segments(segments)

    if do_qwen3:
        _qt0 = time.perf_counter()
        segments = await _replace_texts_with_qwen3(segments, audio_data)
        _qdt = time.perf_counter() - _qt0
        logger.info(f"[{req_id}] Qwen3-ASR replaced {len(segments)} segments in {_qdt:.2f}s")
    else:
        for seg in segments:
            seg["text"] = _add_punc(seg.get("text", ""))

    segments = _split_by_punctuation(segments)
    _calc_volume_db(segments, audio_data)
    segments = _filter_music(segments)
    segments = _detect_and_mark_tts(segments)
    if not channel_mode:
        if USE_PYANNOTE:
            # pyannote 帧级切换检测 + wespeaker 声纹 + AHC (混合方案)。
            # timeline_task 由 transcribe 端点在 ASR 前预启动, 与 ASR+Qwen3 并行执行。
            if timeline_task is not None:
                try:
                    timeline = await timeline_task
                except Exception as e:
                    logger.warning(f"[{req_id}] pyannote parallel task failed: {e}")
                    timeline = []
            else:
                timeline = await run_in_threadpool(_pyannote_diarize, audio_data, force_oracle)
            segments = _map_segments_by_overlap(segments, timeline) if _last_diar_native \
                else _map_segments_to_timeline(segments, timeline)
        elif USE_SLIDING_WINDOW:
            # 滑窗声纹时间线: 与 ASR 解耦, 1.5s窗口250ms步长 → AHC → 多数票映射。
            timeline = await run_in_threadpool(_sliding_window_diarize, audio_data)
            segments = _map_segments_to_timeline(segments, timeline)
        else:
            # 旧方案(保留可回退): 句级声纹重判 + 应答词话轮修正
            segments = await run_in_threadpool(_attribute_spk_by_embedding, segments, audio_data)
            segments = _reattribute_backchannels(segments)
        if _last_diar_native:
            # native 时间线已干净(分块85%), 跳过 merge/delete 避免把短客户 turn 吞回销售
            logger.info(f"[{req_id}] native diar timeline clean, skip merge/delete_fragmented")
        else:
            segments = _delete_fragmented_speakers(segments, min_speakers=min_speakers)
            segments = _merge_small_speakers(segments, min_speakers=min_speakers)
    segments = _apply_hotword_fix(segments)
    segments = _normalize_numbers(segments)
    segments = _detect_gender(segments, audio_data)
    return segments


async def _transcribe_stereo_channels(channels, language, use_itn, do_qwen3, req_id=""):
    """双声道电话录音: 各声道独立 ASR, 声道号直接当 spk。

    每声道用自己的 audio 跑 _postprocess_segments(channel_mode=True),
    最后按 start 合并、重编号。返回 (segments, infer_time)。

    注: 必须 return_spk_res=True —— FunASR 的 sentence_info(含 start/end/text)
    仅在 spk 管线开启时构建(auto_model.py:821/884)。spk 聚类结果随后被声道号覆盖。
    """
    lang = LANG_MAP.get(language.lower(), language)
    all_segs = []
    infer_time = 0.0
    for cid, ch in enumerate(channels[:2]):
        _t0 = time.perf_counter()
        res = await run_in_threadpool(
            asr_model.generate,
            input=ch, language=lang, use_itn=use_itn,
            batch_size_s=60, return_spk_res=True,
        )
        infer_time += time.perf_counter() - _t0
        _, segs, _ = parse_asr_result_with_spk(res)
        for s in segs:
            s["spk"] = cid
            s["spk_label"] = f"Speaker_{cid}"
            s["channel"] = cid
        logger.warning(f"[stereo][{req_id}] ch{cid}: {len(segs)}segs after ASR")
        segs = await _postprocess_segments(segs, ch, do_qwen3, channel_mode=True, req_id=req_id)
        logger.warning(f"[stereo][{req_id}] ch{cid}: {len(segs)}segs after postproc")
        all_segs.extend(segs)
    all_segs.sort(key=lambda s: s.get("start", 0))
    _renumber_speakers(all_segs)
    logger.warning(f"[stereo][{req_id}] merged={len(all_segs)}segs, infer={infer_time:.1f}s")
    return all_segs, infer_time


def load_audio_from_bytes(audio_bytes, target_sr=16000):
    try:
        with io.BytesIO(audio_bytes) as f:
            audio, sr = sf.read(f)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            audio = soxr.resample(audio, sr, target_sr)
        return audio.astype(np.float32)
    except Exception as e:
        logger.error(f"Audio loading failed: {e}")
        raise ValueError(f"Invalid audio file or unsupported format: {e}")


def load_audio_channels(audio_bytes, target_sr=16000):
    """加载音频并保留声道结构。返回 (channels, mono_mix, src_sr):

    - mono 输入: channels=[mono], mono_mix=mono
    - stereo 输入: channels=[ch0, ch1], mono_mix=(ch0+ch1)/2
    各声道独立重采样到 target_sr。声道分离(电话录音)用 channels,
    单声道管线/混音回退用 mono_mix。src_sr 为原始采样率(重采样前),
    供调用方做窄带/录音类型判定(如 8k+mono → AI 邀约路由)。
    """
    try:
        with io.BytesIO(audio_bytes) as f:
            audio, sr = sf.read(f)
    except Exception as e:
        logger.error(f"Audio loading failed: {e}")
        raise ValueError(f"Invalid audio file or unsupported format: {e}")

    if sr < 16000:
        logger.warning(f"[narrowband] source sr={sr}Hz < 16k; mono 窄带录音的说话人分离"
                       f"质量可能下降(声纹模型为16k宽带训练), 建议改用双声道录音")

    if audio.ndim == 1:
        ch = audio if sr == target_sr else soxr.resample(audio, sr, target_sr)
        ch = ch.astype(np.float32)
        return [ch], ch, sr

    channels = []
    for c in range(audio.shape[1]):
        ch = audio[:, c]
        if sr != target_sr:
            ch = soxr.resample(ch, sr, target_sr)
        channels.append(ch.astype(np.float32))
    mono_mix = np.mean(np.stack(channels), axis=0).astype(np.float32)
    return channels, mono_mix, sr


@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_model

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=12)
    loop = asyncio.get_running_loop()
    loop.set_default_executor(executor)
    logger.info(f"Worker {os.getpid()} thread pool initialized with max_workers=12")

    logger.info(f"Worker {os.getpid()} loading models on {DEVICE} "
                f"(ASR on {DEVICE}, SPK on {os.environ.get('SPK_DEVICE', 'npu:1')})...")
    start_time = time.perf_counter()
    patch_eres2net_dualchip()
    if DIAG_SPK:
        diag_campplus.install()
    asr_model = AutoModel(
        model=SENSEVOICE_MODEL,
        vad_model=os.environ.get("VAD_MODEL", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"),
        vad_kwargs={
            "max_single_segment_time": VAD_MAX_SEG,
            "min_silence_duration_ms": VAD_MIN_SILENCE,
            "speech_noise_thres": 0.6,
        },
        model_kwargs={
            "language": "zh",
            "textnorm": True,
            "merge_vad": True,
            "merge_length_s": 10,
        },
        spk_model=SPK_MODEL,
        spk_mode="vad_segment",
        cb_kwargs={"merge_thr": 0.30, "dist_thr": 0.50, "use_ahc": True},
        device=DEVICE,
        trust_remote_code=True,
        disable_update=True,
    )
    elapsed = time.perf_counter() - start_time
    logger.info(f"Worker {os.getpid()} models (VAD+SenseVoice+ERes2NetV2) loaded in {elapsed:.2f}s")

    global punc_model
    punc_start = time.perf_counter()
    try:
        punc_model = AutoModel(model="ct-punc", device="cpu", disable_update=True)
        punc_elapsed = time.perf_counter() - punc_start
        logger.info(f"Worker {os.getpid()} CT-Punc (standalone) loaded in {punc_elapsed:.2f}s")
    except Exception as e:
        logger.warning(f"CT-Punc standalone load failed: {e}, per-segment punctuation disabled")

    if USE_QWEN3:
        try:
            r = http_requests.get(VLLM_URL.replace("/v1/audio/transcriptions", "/v1/models"), timeout=5)
            if r.status_code == 200:
                logger.info(f"Qwen3-ASR vLLM service at {VLLM_URL} is ready (model={VLLM_MODEL})")
            else:
                logger.warning(f"Qwen3-ASR vLLM service returned HTTP {r.status_code}")
        except Exception as e:
            logger.warning(f"Qwen3-ASR vLLM service not reachable: {e}")

    global gender_model
    try:
        gender_model = AutoModel(model="iic/speech_campplus_gender-zh",
                                 device="cpu", disable_update=True)
        logger.info(f"Worker {os.getpid()} Gender model loaded on CPU")
    except Exception as e:
        logger.warning(f"Gender model load failed: {e}, gender detection disabled")

    yield
    executor.shutdown(wait=False)


app = FastAPI(title="SenseVoice + ERes2NetV2 + Qwen3-ASR Service", version="12.0", lifespan=lifespan)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: Optional[UploadFile] = File(None),
    audio_url: Optional[str] = Form(default=None),
    model: Optional[str] = Form(default="SenseVoice+Qwen3"),
    language: str = Form(default="zh"),
    use_itn: bool = Form(default=False),
    enable_spk: bool = Form(default=True),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    speaker_count: Optional[int] = Form(default=None),
    use_qwen3: Optional[bool] = Form(default=None),
    channel_mode: str = Form(default="auto"),
):
    req_id = str(uuid.uuid4())
    do_qwen3 = USE_QWEN3 if use_qwen3 is None else use_qwen3
    try:
        if file is not None:
            audio_bytes = await file.read()
            logger.info(f"[{req_id}] Received file {file.filename}, size: {len(audio_bytes) / 1024:.1f} KB, qwen3={do_qwen3}")
        elif audio_url:
            def _download():
                resp = http_requests.get(audio_url, timeout=60)
                resp.raise_for_status()
                return resp.content
            audio_bytes = await run_in_threadpool(_download)
            logger.info(f"[{req_id}] Downloaded from URL, size: {len(audio_bytes) / 1024:.1f} KB, qwen3={do_qwen3}")
        else:
            raise HTTPException(status_code=400, detail="Either 'file' or 'audio_url' must be provided")

        def _load_audio():
            return load_audio_channels(audio_bytes, target_sr=16000)

        channels, audio_data, src_sr = await run_in_threadpool(_load_audio)
        is_stereo = len(channels) == 2
        use_ch = is_stereo and enable_spk and channel_mode in ("auto", "split")
        duration = len(audio_data) / 16000
        # 自动路由: 8kHz + mono → AI 邀约(混音, 一侧为固定 bot 声音)。
        # 不依赖 caller 传 speaker_count: 自动设 min_speakers=2 触发 floor+兜底重聚类,
        # 但不强制 pyannote oracle(避免单句/单人录音被硬切两人)。
        ai_invite = (src_sr is not None and src_sr <= 8000 and len(channels) == 1)
        if speaker_count is not None:
            min_speakers = speaker_count            # caller 显式指定(强制 pyannote + floor)
        elif ai_invite:
            min_speakers = 2                        # AI 邀约自动下限(floor + 兜底, 不强制 pyannote)
        else:
            min_speakers = None
        logger.warning(f"[{req_id}] Audio duration: {duration:.1f}s, channels={len(channels)}, "
                       f"stereo={is_stereo}, channel_mode={channel_mode}, use_ch={use_ch}, "
                       f"src_sr={src_sr}, ai_invite={ai_invite}, min_speakers={min_speakers}")

        # 预启动 pyannote diarization (与 ASR 并行, 只读 audio_data 不依赖 ASR 输出)
        _timeline_task = None
        # native diar 与 ASR 并发(NPU)会 NaN(wespeaker ResNet 与 SenseVoice 并发冲突),
        # 故 native 时不预启动, 改串行(ASR 后跑); 自研可并发(已验证稳定)
        if enable_spk and not use_ch and USE_PYANNOTE and not USE_NATIVE_DIAR:
            _timeline_task = asyncio.create_task(
                run_in_threadpool(_pyannote_diarize, audio_data, speaker_count))

        if DIAG_SPK and not use_ch:
            diag_campplus.reset()
            diag_campplus._stats["audio_dur_s"] = round(duration, 1)

        _t0 = time.perf_counter()
        if use_ch:
            segments, _infer_time = await _transcribe_stereo_channels(
                channels, language, use_itn, do_qwen3, req_id)
            res = None
        else:
            def _inference():
                lang = LANG_MAP.get(language.lower(), language)
                gen_kwargs = dict(
                    input=audio_data,
                    language=lang,
                    use_itn=use_itn,
                    batch_size_s=60,
                    return_spk_res=enable_spk,
                )
                if speaker_count is not None and enable_spk:
                    gen_kwargs["preset_spk_num"] = speaker_count
                return asr_model.generate(**gen_kwargs)
            res = await run_in_threadpool(_inference)
            _infer_time = time.perf_counter() - _t0

        if DIAG_SPK and res is not None:
            _e2e = (time.perf_counter() - _t0) * 1000
            diag_campplus._flush(req_id, _e2e)

        if enable_spk:
            if not use_ch:
                full_text, segments, speaker_summary = parse_asr_result_with_spk(res)
                segments = await _postprocess_segments(
                    segments, audio_data, do_qwen3, channel_mode=False, req_id=req_id,
                    timeline_task=_timeline_task, min_speakers=min_speakers,
                    force_oracle=speaker_count)

                # AI 邀约: bot 锚定重判(识别最稠密一致的 bot 核心, 按距离重判所有段),
                # 修客户并进bot/短句翻转; 无清晰间距则回退原结果(守门)。
                if ai_invite:
                    segments = await run_in_threadpool(
                        _bot_anchored_reassign, segments, audio_data, req_id)

                # 塌缩安全网: bot_anchored 回退或未跑时, 若仍低于下限则强制重聚类兜底
                _real_spks = {s["spk"] for s in segments if s.get("spk", -1) >= 0}
                if min_speakers is not None and len(_real_spks) < min_speakers:
                    logger.warning(f"[{req_id}] collapsed to {len(_real_spks)} speakers "
                                   f"< min_speakers={min_speakers}, force recluster")
                    segments = await run_in_threadpool(
                        _force_recluster, segments, audio_data, min_speakers, req_id)

            spk_texts = {}
            for seg in segments:
                label = seg["spk_label"]
                if label not in spk_texts:
                    spk_texts[label] = []
                spk_texts[label].append(seg["text"])
            speaker_summary = {label: "".join(texts) for label, texts in spk_texts.items()}
            full_text = "".join(seg["text"] for seg in segments)
        else:
            full_text = parse_asr_result(res)
            segments = []
            speaker_summary = {}

        _total = time.perf_counter() - _t0
        rtf = _total / duration if duration > 0 else 0
        logger.info(f"[{req_id}] Success, text_len={len(full_text)}, segments={len(segments)}, "
                     f"infer={_infer_time:.1f}s, total={_total:.1f}s, RTF={rtf:.3f}")

        if response_format == "text":
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse(content=full_text)

        if response_format in ("srt", "vtt"):
            lines = []
            if response_format == "vtt":
                lines.append("WEBVTT")
                lines.append("")

            for i, seg in enumerate(segments, 1):
                start_ms = seg.get("start", 0)
                end_ms = seg.get("end", 0)
                start_ts = _ms_to_timestamp(start_ms, response_format)
                end_ts = _ms_to_timestamp(end_ms, response_format)
                spk_label = seg.get("spk_label", "")
                text = seg.get("text", "")
                lines.append(str(i))
                lines.append(f"{start_ts} --> {end_ts}")
                lines.append(f"{spk_label}: {text}" if spk_label else text)
                lines.append("")

            from fastapi.responses import PlainTextResponse
            return PlainTextResponse(content="\n".join(lines))

        clean_data = clean_numpy_types({
            "text": full_text,
            "segments": segments,
            "speaker_summary": speaker_summary,
        })
        return JSONResponse(content=clean_data)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{req_id}] Inference failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": asr_model is not None,
        "device": DEVICE,
        "asr_engine": "SenseVoice-Small + Qwen3-ASR",
        "asr_model": SENSEVOICE_MODEL,
        "spk_model": SPK_MODEL,
        "spk_device": os.environ.get("SPK_DEVICE", "npu:1"),
        "spk_sub_batch": int(os.environ.get("SPK_SUB_BATCH", "16")),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "14,15"),
        "clustering": "AHC",
        "ahc_params": {"dist_thr": 0.50, "merge_thr": 0.30},
        "spk_min_chars": SPK_MIN_CHARS,
        "sv_chunk_seg_dur": float(os.environ.get("SV_SEG_DUR", "1.5")),
        "vad_max_segment_time": VAD_MAX_SEG,
        "vad_min_silence": VAD_MIN_SILENCE,
        "punc": "qwen3-native" if USE_QWEN3 else "ct-punc (standalone)",
        "spk_mode": "vad_segment",
        "spk_attribution": "pyannote" if USE_PYANNOTE else ("sliding_window" if USE_SLIDING_WINDOW else "sentence_embedding"),
        "spk_attribution_margin": ATTR_MARGIN,
        "emotion": True,
        "gender": gender_model is not None,
        "tts_filter": True,
        "music_filter": True,
        "split_by_punctuation": True,
        "channel_mode": "auto",
        "qwen3_enabled": USE_QWEN3,
        "vllm_url": VLLM_URL,
        "vllm_chat_url": VLLM_CHAT_URL,
        "vllm_model": VLLM_MODEL,
        "version": "22.0",
    }
