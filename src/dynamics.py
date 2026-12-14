"""EQ、音量均衡、限幅。

三个环节都是"保持长度、逐样本增益"，确保视频口型不受影响。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

import config


def _db(v):
    return 20.0 * np.log10(np.maximum(v, 1e-12))


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def rms_env(x: np.ndarray, sr: int, win_ms: float) -> np.ndarray:
    """逐样本短时 RMS 包络（立体声按功率平均）。"""
    w = max(1, int(sr * win_ms / 1000))
    if x.ndim == 2:
        x2 = np.square(x, dtype=np.float64).mean(axis=1)
    else:
        x2 = np.square(x, dtype=np.float64)
    return np.sqrt(np.maximum(ndimage.uniform_filter1d(x2, size=w, mode="nearest"), 1e-20))


def highpass(x: np.ndarray, sr: int, freq: float | None = None,
             order: int | None = None) -> np.ndarray:
    """零相位高通，去除低频隆隆声。"""
    freq = config.EQ_HIGHPASS_HZ if freq is None else freq
    order = config.EQ_HIGHPASS_ORDER if order is None else order
    sos = signal.butter(order, freq / (sr / 2), btype="high", output="sos")
    padlen = min(max(len(x) - 1, 0), 3 * (2 * order + 1))
    try:
        y = signal.sosfiltfilt(sos, x, axis=0, padlen=padlen)
    except ValueError:
        y = signal.sosfilt(sos, x, axis=0)
    return y.astype(np.float32, copy=False)


def level(x: np.ndarray, sr: int,
          target_db: float | None = None,
          ratio: float | None = None,
          max_down_db: float | None = None,
          max_up_db: float | None = None,
          win_ms: float | None = None,
          release_ms: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """音量均衡（自动增益骑乘）。

    只对"衰减"做压缩（保留提升的动态感），并限制提升幅度以免抬起底噪。
    返回 (处理结果, 逐样本增益 dB 曲线)。
    """
    target_db = config.LEVEL_TARGET_DB if target_db is None else target_db
    ratio = config.LEVEL_RATIO if ratio is None else ratio
    max_down_db = config.LEVEL_MAX_DOWN_DB if max_down_db is None else max_down_db
    max_up_db = config.LEVEL_MAX_UP_DB if max_up_db is None else max_up_db
    win_ms = config.LEVEL_WIN_MS if win_ms is None else win_ms
    release_ms = config.LEVEL_RELEASE_MS if release_ms is None else release_ms

    env = rms_env(x, sr, win_ms)
    g_db = target_db - _db(env)
    # 压衰减、留提升
    g_db = np.where(g_db < 0, g_db / ratio, g_db)
    g_db = np.clip(g_db, -max_down_db, max_up_db)
    # 平滑成连续增益曲线，避免逐帧抽气
    w = max(1, int(sr * release_ms / 1000))
    g_db = ndimage.uniform_filter1d(g_db, size=w, mode="nearest")

    gain = (10.0 ** (g_db / 20.0)).astype(np.float32)
    y = x * (gain[:, None] if x.ndim == 2 else gain)
    return y.astype(np.float32, copy=False), g_db.astype(np.float32)


def limit(x: np.ndarray, sr: int,
          ceiling_db: float | None = None,
          lookahead_ms: float | None = None,
          hold_ms: float | None = None) -> np.ndarray:
    """峰值限幅：前瞻 + 保持，末端硬削保证不越界。"""
    ceiling_db = config.LIMIT_CEILING_DB if ceiling_db is None else ceiling_db
    lookahead_ms = config.LIMIT_LOOKAHEAD_MS if lookahead_ms is None else lookahead_ms
    hold_ms = config.LIMIT_HOLD_MS if hold_ms is None else hold_ms

    ceil = float(10.0 ** (ceiling_db / 20.0))
    peak = (np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)).astype(np.float64)
    la = max(1, int(sr * lookahead_ms / 1000))
    hold = max(1, int(sr * hold_ms / 1000))

    env = ndimage.maximum_filter1d(peak, size=hold + 2 * la, mode="nearest")
    gain = np.minimum(1.0, ceil / np.maximum(env, 1e-12))
    gain = ndimage.uniform_filter1d(gain, size=la, mode="nearest")

    y = x * (gain[:, None] if x.ndim == 2 else gain)
    return np.clip(y, -ceil, ceil).astype(np.float32)
