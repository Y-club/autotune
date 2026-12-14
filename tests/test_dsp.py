"""DSP 单元测试。

不依赖真实录音：全部用合成信号构造可判定真值。
运行:
    .\\.venv\\Scripts\\python.exe tests\\test_dsp.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import breath  # noqa: E402
import declick  # noqa: E402
import deess  # noqa: E402
import dynamics  # noqa: E402


# ---------------------------------------------------------------- 辅助

def tone(freq: float, dur: float, amp: float = 0.3, sr: int = 48_000) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


def band_energy(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    """返回指定频带的 RMS 能量。"""
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    m = (freqs >= lo) & (freqs <= hi)
    return float(np.sqrt(np.sum(spec[m] ** 2)) / len(x))


def add_clicks(x: np.ndarray, positions_s: list[float], sr: int = 48_000,
               amp: float = 0.9, dur_ms: float = 3.0) -> np.ndarray:
    y = x.copy()
    n = int(sr * dur_ms / 1000)
    rng = np.random.default_rng(7)
    for p in positions_s:
        s = int(p * sr)
        burst = rng.standard_normal(n) * np.exp(-np.linspace(0, 5, n)) * amp
        y[s:s + n] += burst.astype(np.float32)
    return y


# ---------------------------------------------------------------- EQ

class TestHighpass(unittest.TestCase):
    def test_removes_low_frequency(self):
        low = tone(40, 1.0)
        high = tone(1_000, 1.0)
        x = (low + high).astype(np.float32)
        y = dynamics.highpass(x, 48_000, 80.0)
        self.assertEqual(len(y), len(x))
        self.assertLess(db(band_energy(y, 48_000, 20, 60)),
                        db(band_energy(x, 48_000, 20, 60)) - 15,
                        "40Hz 衰减不足 15dB")

    def test_passes_high_frequency(self):
        x = tone(1_000, 1.0, 0.3)
        y = dynamics.highpass(x, 48_000, 80.0)
        delta = abs(db(rms(y)) - db(rms(x)))
        self.assertLess(delta, 1.0, "1kHz 增益变化超过 1dB")


# ---------------------------------------------------------------- 限幅

class TestLimiter(unittest.TestCase):
    def test_ceiling_enforced(self):
        x = (tone(300, 0.5, 0.3) * np.linspace(1, 8, 24_000)).astype(np.float32)
        x = np.concatenate([x, -x]).astype(np.float32)
        # 保证真的过载
        x = x * 3
        y = dynamics.limit(x, 48_000, ceiling_db=-1.5)
        ceil = 10 ** (-1.5 / 20)
        self.assertEqual(len(y), len(x))
        self.assertLessEqual(float(np.max(np.abs(y))), ceil + 1e-4)

    def test_quiet_signal_untouched(self):
        x = tone(300, 0.5, 0.05)
        y = dynamics.limit(x, 48_000)
        self.assertLess(abs(db(rms(y)) - db(rms(x))), 0.05)


# ---------------------------------------------------------------- 音量均衡

class TestLeveler(unittest.TestCase):
    def test_narrows_dynamic_range(self):
        loud = tone(400, 1.0, 0.5)
        quiet = tone(400, 1.0, 0.02)
        x = np.concatenate([loud, quiet]).astype(np.float32)
        y, _ = dynamics.level(x, 48_000)

        n = 48_000  # 每段 1 秒
        before = abs(db(rms(x[:n])) - db(rms(x[n:])))
        after = abs(db(rms(y[:n])) - db(rms(y[n:])))
        self.assertLess(after, before - 6, f"动态范围未压缩: {before:.1f}->{after:.1f}")

    def test_preserves_length_and_is_finite(self):
        x = tone(200, 1.0, 0.1)
        y, g = dynamics.level(x, 48_000)
        self.assertEqual(len(y), len(x))
        self.assertEqual(len(g), len(x))
        self.assertTrue(np.all(np.isfinite(y)))


# ---------------------------------------------------------------- 去瞬态

class TestDeclick(unittest.TestCase):
    def test_detects_injected_clicks(self):
        x = tone(440, 2.0, 0.25)
        positions = [0.3, 0.55, 0.8, 1.1, 1.4, 1.7]
        y = add_clicks(x, positions)

        regions, _ = declick.detect_clicks(y, 48_000)
        found = 0
        for p in positions:
            t = p * 48_000
            if any(s <= t <= e + 48_000 * 0.01 for s, e in regions):
                found += 1
        self.assertGreaterEqual(found, len(positions) - 1,
                                f"召回不足: {found}/{len(positions)} regions={regions}")

    def test_repair_reduces_click_energy(self):
        x = tone(440, 2.0, 0.25)
        y = add_clicks(x, [0.5, 1.0, 1.5])
        z, regions = declick.remove_clicks(y, 48_000)
        self.assertEqual(len(z), len(y))
        self.assertTrue(regions)
        # 咔哒声的高频能量应显著下降
        before = band_energy(y, 48_000, 8_000, 20_000)
        after = band_energy(z, 48_000, 8_000, 20_000)
        self.assertLess(db(after), db(before) - 6, "咔哒声能量未明显下降")

    def test_clean_signal_mostly_untouched(self):
        x = tone(440, 2.0, 0.25)
        z, regions = declick.remove_clicks(x, 48_000)
        self.assertLessEqual(len(regions), 1, f"干净信号误判: {regions}")
        corr = float(np.corrcoef(x, z)[0, 1])
        self.assertGreater(corr, 0.98)

    def test_handles_silence(self):
        x = np.zeros(48_000, dtype=np.float32)
        z, regions = declick.remove_clicks(x, 48_000)
        self.assertEqual(len(z), len(x))
        self.assertEqual(regions, [])


# ---------------------------------------------------------------- 去齿音

class TestDeess(unittest.TestCase):
    def test_reduces_sibilance_band(self):
        base = tone(1_000, 2.0, 0.1)
        sib = tone(7_000, 2.0, 0.0)
        sib[24_000:38_400] = tone(7_000, 0.3, 0.5)   # 0.3s 齿音爆发
        x = (base + sib).astype(np.float32)

        y = deess.deess(x, 48_000)
        self.assertEqual(len(y), len(x))

        b0 = band_energy(x[24_000:38_400], 48_000, 6_000, 8_000)
        b1 = band_energy(y[24_000:38_400], 48_000, 6_000, 8_000)
        self.assertLess(db(b1), db(b0) - 2.0, f"齿音衰减不足: {db(b0):.1f}->{db(b1):.1f}")

    def test_leaves_low_band_alone(self):
        x = tone(1_000, 1.0, 0.2)
        y = deess.deess(x, 48_000)
        self.assertLess(abs(db(band_energy(y, 48_000, 900, 1_100))
                            - db(band_energy(x, 48_000, 900, 1_100))), 1.5)


# ---------------------------------------------------------------- 气口

class TestBreath(unittest.TestCase):
    def _make(self):
        """1s 语音 - 0.2s 气声 - 1s 语音 - 0.25s 纯静音 - 1s 语音。"""
        sr = 48_000
        speech = tone(220, 1.0, 0.25)
        rng = np.random.default_rng(3)
        breath_sig = (rng.standard_normal(int(sr * 0.2)) * 0.01).astype(np.float32)
        # 气声偏高频：加一层 3kHz
        breath_sig += tone(3_000, 0.2, 0.008)
        silence = np.zeros(int(sr * 0.25), dtype=np.float32)

        x = np.concatenate([speech, breath_sig, speech, silence, speech])
        words = [(0.0, 1.0), (1.2, 2.2), (2.45, 3.45)]
        return x, words, sr

    def test_detects_breath_not_pure_silence(self):
        x, words, sr = self._make()
        regions = breath.detect_breaths(x, sr, words)
        self.assertTrue(regions, "未检测到气口")
        for s, e in regions:
            # 不应命中纯静音区间（2.2s ~ 2.45s）
            self.assertFalse(s >= int(2.2 * sr) and e <= int(2.45 * sr) + 1,
                             f"把纯静音当成气口: {(s / sr, e / sr)}")

    def test_apply_gain_preserves_length(self):
        x, words, sr = self._make()
        regions = breath.detect_breaths(x, sr, words)
        y = breath.apply_gain_regions(x, sr, regions, gain_db=-20.0)
        self.assertEqual(len(y), len(x))
        self.assertTrue(np.all(np.isfinite(y)))
        # 未选中的区域应逐样本一致
        mask = np.ones(len(x), dtype=bool)
        for s, e in regions:
            mask[max(0, s - 2_000):e + 2_000] = False
        self.assertTrue(np.allclose(x[mask], y[mask]))

    def test_gain_reduces_region_energy(self):
        sr = 48_000
        x = np.zeros(sr, dtype=np.float32)
        x[40_000:50_000] = 0.05
        y = breath.apply_gain_regions(x, sr, [(40_000, 50_000)], gain_db=-20.0)
        self.assertLess(rms(y[42_000:48_000]), rms(x[42_000:48_000]) * 0.2)

    def test_empty_words_returns_empty(self):
        x = tone(200, 1.0, 0.2)
        self.assertEqual(breath.detect_breaths(x, 48_000, []), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
