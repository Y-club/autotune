"""全局路径与常量。

所有模型权重、缓存统一落在项目 E 盘目录下，不污染 C 盘。
在任何 import torch / huggingface 之前先 import 本模块，确保缓存路径生效。

--------------------------------------------------------------------------
关于路径：项目目录必须保持纯 ASCII。
    torch.jit、hf-xet(Rust) 等底层实现走窄字符 API，无法打开含中文的路径
    （报 errno 2，文件名明明存在）。项目已由「修音2.0」改名为
    「autotune 2.0」，空格不影响这些库；但不要改回中文目录名。
--------------------------------------------------------------------------
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
CACHE_DIR = MODELS_DIR / "cache"
THIRD_PARTY = ROOT / "third_party"
OUTPUT_DIR = ROOT / "output"

for _d in (MODELS_DIR, CACHE_DIR, THIRD_PARTY, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ffmpeg 随项目分发，优先使用项目内版本
_FFMPEG_BIN = THIRD_PARTY / "ffmpeg" / "bin"
if _FFMPEG_BIN.exists():
    os.environ["PATH"] = str(_FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")

# 缓存重定向 —— 必须在导入 transformers / modelscope / whisper 之前生效
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("MODELSCOPE_CACHE", str(CACHE_DIR / "modelscope"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 国内直连 huggingface.co 不稳，默认走镜像；如需官方源，启动前设 HF_ENDPOINT 覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ---- 音频参数 ----
SAMPLE_RATE = 48_000          # 全流程统一采样率，避免中途重采样
CHANNELS = 2
BLOCK_SEC = 10                # 仅在显存受限时启用的分块长度

# ---- 气口判定参数 ----
BREATH_MIN_MS = 120
BREATH_MAX_MS = 800
BREATH_MIN_GAP_MS = 200      # 只看句间/短语间停顿，词内过渡不动
BREATH_DIP_DB = 12.0         # 以语音中位电平 +12dB 为上限：近场录音的吸气常与语音同响
BREATH_CENTROID_HZ = 200.0   # 只排除直流/低频隆隆，不再要求高频质心
BREATH_ABS_FLOOR_DB = -50.0  # 绝对下限：再低就是底噪，不是气声
BREATH_MIN_FLATNESS = 0.004  # 1–8kHz 频谱平坦度下限：排除纯音性的语音尾音
BREATH_GAIN_DB = -20.0       # 衰减目标（不静音，保持时间轴）
BREATH_FADE_MS = 30

# ---- 响度目标 ----
TARGET_LUFS = -16.0
TARGET_TRUE_PEAK = -1.0
TARGET_LRA = 7.0

# ---- 模型标识 ----
WHISPER_MODEL = "large-v3"
# 语音增强走 PyPI 包 clearvoice（ClearerVoice-Studio 的官方发行版）
SE_PACKAGE = "clearvoice"
SE_MODEL_NAME = "MossFormer2_SE_48K"
SE_CLASS = "CLS_MossFormer2_SE_48K"   # clearvoice.networks 下的类名

# ---- 去瞬态 / 口水音 ----
DECLICK_HP_HZ = 3_000.0      # 检测用高通下限：咔哒声能量集中在高频
DECLICK_FRAME_MS = 2.0
DECLICK_HOP_MS = 1.0
DECLICK_SENSITIVITY = 6.0    # 超过局部中位数的倍数才算候选
DECLICK_MIN_ABS = 0.008      # 绝对门限（满量程比例），压住安静文件的误判
DECLICK_MAX_MS = 40.0        # 超过此长度的段视为语音，不处理
DECLICK_MERGE_MS = 25.0

# ---- 去齿音 ----
DEESS_CUTOFF_HZ = 5_500.0
DEESS_TOP_HZ = 9_000.0
DEESS_THRESHOLD_DB = -30.0   # 频带能量绝对值门限
DEESS_OVER_MEDIAN_DB = 6.0   # 还必须高出该频带中位能量 6dB
DEESS_MAX_REDUCTION_DB = 6.0
DEESS_ATTACK_MS = 1.0
DEESS_RELEASE_MS = 60.0

# ---- 音量均衡 ----
LEVEL_TARGET_DB = -20.0      # 短时 RMS 目标
LEVEL_WIN_MS = 50.0
LEVEL_RATIO = 2.5            # 只压缩衰减，提升保留
LEVEL_MAX_DOWN_DB = 12.0
LEVEL_MAX_UP_DB = 3.0
LEVEL_ATTACK_MS = 100.0
LEVEL_RELEASE_MS = 300.0

# ---- 限幅 ----
LIMIT_CEILING_DB = -1.5
LIMIT_LOOKAHEAD_MS = 5.0
LIMIT_HOLD_MS = 50.0

# ---- EQ ----
EQ_HIGHPASS_HZ = 80.0
EQ_HIGHPASS_ORDER = 4

