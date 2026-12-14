"""去齿音（de-ess）。

在 STFT 域只衰减 5.5–9kHz 频带，按该频带能量相对中位数的超出量做功。
低中频原样通过，因此不改变人声质感。
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import config


def _smooth_reduction(r: np.ndarray, attack_frames: float,
                      release_frames: float) -> np.ndarray:
    """只朝"更大衰减"快速响应，恢复时缓慢。"""
    out = np.empty_like(r, dtype=np.float64)
    cur = 0.0
    a = max(1.0, attack_frames)
    rel = max(1.0, release_frames)
    for i in range(r.size):
        v = float(r[i])
        if v > cur:
            cur += (v - cur) / a
        else:
            cur += (v - cur) / rel
        out[i] = cur
    return out


def deess(x: np.ndarray, sr: int,
          cutoff: float | None = None,
          top: float | None = None,
          threshold_db: float | None = None,
          over_median_db: float | None = None,
          max_reduction_db: float | None = None,
          attack_ms: float | None = None,
          release_ms: float | None = None) -> np.ndarray:
    cutoff = config.DEESS_CUTOFF_HZ if cutoff is None else cutoff
    top = config.DEESS_TOP_HZ if top is None else top
    threshold_db = config.DEESS_THRESHOLD_DB if threshold_db is None else threshold_db
    over_median_db = config.DEESS_OVER_MEDIAN_DB if over_median_db is None else over_median_db
    max_reduction_db = config.DEESS_MAX_REDUCTION_DB if max_reduction_db is None else max_reduction_db
    attack_ms = config.DEESS_ATTACK_MS if attack_ms is None else attack_ms
    release_ms = config.DEESS_RELEASE_MS if release_ms is None else release_ms

    if x.ndim == 2:
        chans = [
            deess(x[:, c], sr, cutoff, top, threshold_db, over_median_db,
                  max_reduction_db, attack_ms, release_ms)
            for c in range(x.shape[1])
        ]
        return np.stack(chans, axis=1).astype(np.float32)

    if x.size < 2048:
        return x.copy()

    n_fft = 1024
    hop = 256
    f, _, Z = signal.stft(x, sr, nperseg=n_fft, noverlap=n_fft - hop)
    band = (f >= cutoff) & (f <= min(top, sr / 2))
    if not np.any(band):
        return x.copy()

    mag = np.abs(Z[band])
    band_energy = np.sqrt(np.sum(mag ** 2, axis=0))
    lvl_db = 20.0 * np.log10(np.maximum(band_energy, 1e-12))

    med = float(np.median(lvl_db))
    thr = max(threshold_db, med + over_median_db)
    reduction = np.clip(lvl_db - thr, 0.0, max_reduction_db)

    hop_s = hop / sr
    reduction = _smooth_reduction(reduction,
                                  attack_ms / 1000.0 / hop_s,
                                  release_ms / 1000.0 / hop_s)

    gain = (10.0 ** (-reduction / 20.0)).astype(np.float32)
    Z2 = Z.copy()
    Z2[band] *= gain[None, :]

    _, y = signal.istft(Z2, sr, nperseg=n_fft, noverlap=n_fft - hop)
    y = y[:x.size]
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))
    return y.astype(np.float32, copy=False)
