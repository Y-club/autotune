"""去瞬态：口水音、咂嘴、翻页、鼠标咔哒。

思路：高通后逐帧取峰值，与 ±100ms 局部中位数比较。
语音的瞬态远长于 40ms，因此"短 + 高出中位数数倍"即可区分。
修复用前后样本线性插值——不引入合成声，长度不变。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

import config


def _highpass(x: np.ndarray, sr: int, freq: float) -> np.ndarray:
    sos = signal.butter(4, freq / (sr / 2), btype="high", output="sos")
    return signal.sosfilt(sos, x.astype(np.float64), axis=0)


def detect_clicks(x: np.ndarray, sr: int,
                  sensitivity: float | None = None,
                  min_abs: float | None = None,
                  max_ms: float | None = None,
                  merge_ms: float | None = None) -> tuple[list[tuple[int, int]], dict]:
    """返回 (区域列表[(start,end)], 调试信息)。区域为样本下标，左闭右开。"""
    sensitivity = config.DECLICK_SENSITIVITY if sensitivity is None else sensitivity
    min_abs = config.DECLICK_MIN_ABS if min_abs is None else min_abs
    max_ms = config.DECLICK_MAX_MS if max_ms is None else max_ms
    merge_ms = config.DECLICK_MERGE_MS if merge_ms is None else merge_ms

    mono = x.mean(axis=1) if x.ndim == 2 else x
    if mono.size == 0:
        return [], {}

    h = _highpass(mono, sr, config.DECLICK_HP_HZ)
    frame = max(1, int(sr * config.DECLICK_FRAME_MS / 1000))
    hop = max(1, int(sr * config.DECLICK_HOP_MS / 1000))

    # 逐帧峰值：maximum_filter 已给出滑动窗口最大值，按 hop 采样即可
    env = ndimage.maximum_filter1d(np.abs(h), size=frame, mode="nearest")
    idx = np.arange(0, env.size, hop)
    peaks = env[idx]

    win = max(3, int(0.1 * sr / hop) | 1)
    med = ndimage.median_filter(peaks, size=win, mode="nearest")
    thr = np.maximum(med * sensitivity, min_abs)
    cand = peaks > thr

    regions: list[tuple[int, int]] = []
    n = cand.size
    i = 0
    max_len = int(sr * max_ms / 1000)
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        start = int(idx[i])
        end = min(mono.size, int(idx[j - 1]) + frame)
        if 0 < end - start <= max_len:
            regions.append((start, end))
        i = j

    # 合并相邻碎片
    if regions:
        gap = int(sr * merge_ms / 1000)
        merged = [regions[0]]
        for s, e in regions[1:]:
            ps, pe = merged[-1]
            if s - pe <= gap:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        regions = merged

    return regions, {"peaks": peaks, "thr": thr, "regions": len(regions)}


def repair(x: np.ndarray, sr: int, regions: list[tuple[int, int]]) -> np.ndarray:
    """在区域上用前后样本线性插值。端点连续，无需额外淡入淡出。"""
    y = x.copy()
    n = y.shape[0]
    for s, e in regions:
        s = max(1, int(s))
        e = min(n - 1, int(e))
        if e <= s:
            continue
        t = np.linspace(0.0, 1.0, e - s, endpoint=False, dtype=np.float32)
        if y.ndim == 2:
            a = y[s - 1]
            b = y[e]
            y[s:e] = a + (b - a) * t[:, None]
        else:
            a = y[s - 1]
            b = y[e]
            y[s:e] = a + (b - a) * t
    return y


def remove_clicks(x: np.ndarray, sr: int, **kw) -> tuple[np.ndarray, list[tuple[int, int]]]:
    regions, _ = detect_clicks(x, sr, **kw)
    if not regions:
        return x, []
    return repair(x, sr, regions), regions
