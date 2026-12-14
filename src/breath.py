"""气口（呼吸声）检测与增益自动化。

判据三选一是不成立的，必须同时满足：
    1. 时间上落在词与词的间隙里（Whisper 词级时间戳给出）
    2. 能量明显低于语音、但高于绝对静音门槛（说明确实有气声）
    3. 频谱质心偏高（气声宽带，停顿则接近静音）

处理方式是**降增益而不是静音**：微课是视频，删掉时间就对不上口型。
"""

from __future__ import annotations

import numpy as np

import config
import dynamics


def word_gaps(words: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """words 为 [(start_s, end_s), ...]，返回相邻词之间的空档。"""
    if len(words) < 2:
        return []
    gaps = []
    for (_, prev_end), (next_start, _) in zip(words, words[1:]):
        if next_start > prev_end:
            gaps.append((prev_end, next_start))
    return gaps


def _speech_db(env: np.ndarray, sr: int, words: list[tuple[float, float]]) -> float:
    vals = []
    for s, e in words:
        a, b = int(s * sr), int(e * sr)
        if b > a and a < env.size:
            seg = env[a:min(b, env.size)]
            if seg.size:
                vals.append(float(np.median(seg)))
    if not vals:
        return float(np.percentile(env, 95))
    return float(20.0 * np.log10(max(np.median(vals), 1e-12)))


def _centroid(seg: np.ndarray, sr: int) -> float:
    if seg.size < 64:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, 1.0 / sr)
    total = spec.sum()
    if total <= 0:
        return 0.0
    return float((spec * freqs).sum() / total)


def _flatness(seg: np.ndarray, sr: int,
              lo: float = 1_000.0, hi: float = 8_000.0) -> float:
    """1–8kHz 带内频谱平坦度；语音尾音接近 0，气声明显更高。"""
    if seg.size < 128:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2 + 1e-20
    freqs = np.fft.rfftfreq(seg.size, 1.0 / sr)
    band = spec[(freqs >= lo) & (freqs < hi)]
    if band.size == 0:
        return 0.0
    return float(np.exp(np.mean(np.log(band))) / np.mean(band))


def detect_breaths(x: np.ndarray, sr: int,
                   words: list[tuple[float, float]],
                   min_ms: float | None = None,
                   max_ms: float | None = None,
                   min_gap_ms: float | None = None,
                   dip_db: float | None = None,
                   centroid_hz: float | None = None,
                   abs_floor_db: float | None = None,
                   min_flatness: float | None = None,
                   sub_ms: float = 50.0,
                   hop_ms: float = 25.0) -> list[tuple[int, int]]:
    """返回气口区域（样本下标，左闭右开）。"""
    min_ms = config.BREATH_MIN_MS if min_ms is None else min_ms
    max_ms = config.BREATH_MAX_MS if max_ms is None else max_ms
    min_gap_ms = config.BREATH_MIN_GAP_MS if min_gap_ms is None else min_gap_ms
    dip_db = config.BREATH_DIP_DB if dip_db is None else dip_db
    centroid_hz = config.BREATH_CENTROID_HZ if centroid_hz is None else centroid_hz
    abs_floor_db = (config.BREATH_ABS_FLOOR_DB if abs_floor_db is None
                    else abs_floor_db)
    min_flatness = (config.BREATH_MIN_FLATNESS if min_flatness is None
                    else min_flatness)

    if not words or len(words) < 2:
        return []

    mono = x.mean(axis=1) if x.ndim == 2 else x
    env = dynamics.rms_env(mono, sr, win_ms=30.0)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    speech_db = _speech_db(env, sr, words)
    quiet_ref = float(np.percentile(env_db, 2))
    ceil_db = speech_db + dip_db           # 上限：低于语音 dip_db
    floor_db = max(abs_floor_db, quiet_ref - 12.0)  # 下限：确实有声音

    sub = max(1, int(sr * sub_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    regions: list[tuple[int, int]] = []

    for gs, ge in word_gaps(words):
        if (ge - gs) * 1000.0 + 1e-6 < min_gap_ms:
            continue
        a, b = int(gs * sr), int(ge * sr)
        a, b = max(0, a), min(mono.size, b)
        if b - a < int(sr * min_ms / 1000):
            continue

        centers = list(range(a + sub // 2, b, hop))
        if not centers:
            continue
        lvls = np.array([env_db[min(c, env_db.size - 1)] for c in centers])
        ok = (lvls < ceil_db) & (lvls > floor_db)

        i = 0
        while i < len(ok):
            if not ok[i]:
                i += 1
                continue
            j = i
            while j < len(ok) and ok[j]:
                j += 1

            start = max(a, centers[i] - sub // 2)
            end = min(b, centers[j - 1] + sub // 2)
            dur_ms = (end - start) / sr * 1000.0

            if min_ms <= dur_ms <= max_ms:
                seg = mono[start:end]
                if (_centroid(seg, sr) >= centroid_hz
                        and _flatness(seg, sr) >= min_flatness):
                    regions.append((start, end))
            i = j

    return regions


def apply_gain_regions(x: np.ndarray, sr: int,
                       regions: list[tuple[int, int]],
                       gain_db: float | None = None,
                       fade_ms: float | None = None) -> np.ndarray:
    """对区域施加固定衰减，边缘做淡入淡出；长度严格不变。"""
    gain_db = config.BREATH_GAIN_DB if gain_db is None else gain_db
    fade_ms = config.BREATH_FADE_MS if fade_ms is None else fade_ms
    if not regions:
        return x

    n = x.shape[0]
    g_db = np.zeros(n, dtype=np.float32)
    f = max(1, int(sr * fade_ms / 1000))

    for s, e in regions:
        s = max(0, min(int(s), n))
        e = max(0, min(int(e), n))
        if e <= s:
            continue
        g_db[s:e] = gain_db
        head = min(f, s)
        if head > 0:
            g_db[s - head:s] = np.linspace(0.0, gain_db, head, endpoint=False,
                                           dtype=np.float32)
        tail = min(f, n - e)
        if tail > 0:
            g_db[e:e + tail] = np.linspace(gain_db, 0.0, tail, endpoint=False,
                                           dtype=np.float32)

    gain = (10.0 ** (g_db / 20.0)).astype(np.float32)
    y = x * (gain[:, None] if x.ndim == 2 else gain)
    return y.astype(np.float32, copy=False)
