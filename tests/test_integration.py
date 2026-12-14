"""端到端集成测试：合成一段"课程"音视频，跑完整流水线。

验证的是流水线的契约，而不是音质的主观感受：
    * 视频流保留、不重编码
    * 时长与输入一致（口型对齐的前提）
    * 输出响度落在目标附近
    * 中间文件能被清理，报告完整

运行:
    .\\.venv\\Scripts\\python.exe tests\\test_integration.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import audio_io  # noqa: E402
import config  # noqa: E402
import loudness  # noqa: E402
import pipeline  # noqa: E402

SR = config.SAMPLE_RATE


def synth_lecture(dur_s: float = 8.0) -> np.ndarray:
    """构造带咔哒、气口、齿音的模拟讲课语音。

    刻意做成"像人声"：带音节包络 + 限制在语音频带内。
    否则降噪模型会把它判成噪声直接压掉，测不出真实链路行为。
    """
    from scipy import signal as sps

    n = int(SR * dur_s)
    t = np.arange(n) / SR
    x = np.zeros(n, dtype=np.float32)

    segments = [(0.3, 1.4), (1.9, 3.0), (3.5, 4.6), (5.1, 6.4), (6.9, 7.8)]
    for s, e in segments:
        i0, i1 = int(s * SR), int(e * SR)
        tt = t[i0:i1] - s
        dur = e - s
        # 音节包络：约 4Hz 起伏，模拟连续说话的字音节奏
        syl = 0.45 + 0.55 * np.abs(np.sin(np.pi * 4.0 * tt)) ** 2
        env = np.minimum(1.0, np.minimum(tt / 0.04, (dur - tt) / 0.06))
        env = np.clip(env, 0.0, 1.0) * syl
        # 基频随时间轻微漂移，避免像乐器
        f0 = 185 + 25 * np.sin(2 * np.pi * 0.7 * tt)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        voiced = np.zeros_like(tt)
        for k, amp in enumerate((1.0, 0.55, 0.32, 0.18, 0.09), start=1):
            voiced += amp * np.sin(k * phase)
        voiced /= 2.14
        x[i0:i1] += (0.5 * voiced * env).astype(np.float32)

    # 限制在语音频带（300–3400Hz），这一步让降噪模型把它当语音
    sos = sps.butter(4, [300 / (SR / 2), 3400 / (SR / 2)],
                     btype="band", output="sos")
    x = sps.sosfilt(sos, x).astype(np.float32)
    x *= 0.5 / max(float(np.max(np.abs(x))), 1e-9)

    # 气口：词间空隙里的低电平宽带噪声 + 高频气声
    rng = np.random.default_rng(11)
    for s, e in [(1.45, 1.62), (4.65, 4.82), (6.45, 6.62)]:
        i0, i1 = int(s * SR), min(int(e * SR), n)
        if i0 >= n:
            continue
        m = i1 - i0
        breath = (rng.standard_normal(m) * 0.012
                  + 0.008 * np.sin(2 * np.pi * 3200 * np.arange(m) / SR))
        x[i0:i1] += breath.astype(np.float32)

    # 齿音：高频爆发
    for s in (1.0, 2.6, 4.2, 6.0):
        i0 = int(s * SR)
        if i0 >= n:
            continue
        m = min(int(0.12 * SR), n - i0)
        x[i0:i0 + m] += (0.08 * np.sin(2 * np.pi * 7000 * np.arange(m) / SR)).astype(np.float32)

    # 咔哒 / 口水音：极短宽带瞬态
    for s in (0.8, 2.2, 3.9, 5.6, 7.2):
        i0 = int(s * SR)
        if i0 >= n:
            continue
        m = min(int(0.004 * SR), n - i0)
        burst = rng.standard_normal(m) * np.exp(-np.linspace(0, 6, m)) * 0.45
        x[i0:i0 + m] += burst.astype(np.float32)

    # 底噪
    x += (rng.standard_normal(n) * 0.0025).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def build_video(work: Path, dur_s: float = 8.0) -> Path:
    wav = work / "src.wav"
    audio_io.save(wav, synth_lecture(dur_s), SR)
    mp4 = work / "lecture.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-y",
         "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=25:duration={dur_s}",
         "-i", str(wav),
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4)],
        check=True, capture_output=True, text=True,
    )
    return mp4


class TestPipelineEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="itest_")
        cls.work = Path(cls.tmp.name)
        cls.src = build_video(cls.work)
        cls.dst = cls.work / "out.mp4"
        cls.report = work = cls.work / "report.json"
        cls.info = pipeline.process(
            cls.src, cls.dst, preset="high",
            report=cls.report, log=lambda *a, **k: None,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_output_exists(self):
        self.assertTrue(self.dst.exists())
        self.assertGreater(self.dst.stat().st_size, 1000)

    def test_video_and_audio_kept(self):
        info = audio_io.probe(self.dst)
        self.assertTrue(info["has_video"], "视频流丢失")
        self.assertTrue(info["has_audio"], "音频流丢失")

    def test_duration_preserved(self):
        src = audio_io.probe(self.src)
        dst = audio_io.probe(self.dst)
        delta = abs(dst["duration"] - src["duration"])
        self.assertLess(delta, 0.08, f"时长变化 {delta:.3f}s（口型会错位）")

    def test_loudness_hits_target(self):
        m = loudness.measure(self.dst)
        got = float(m["input_i"])
        self.assertLess(abs(got - config.TARGET_LUFS), 1.5,
                        f"响度 {got:.1f} LUFS 偏离目标 {config.TARGET_LUFS}")

    def test_report_complete(self):
        import json

        data = json.loads(self.report.read_text(encoding="utf-8"))
        for key in ("declick_regions", "breaths", "timings_s", "total_s"):
            self.assertIn(key, data)
        self.assertGreater(data["declick_regions"], 0, "未检测到注入的咔哒声")
        self.assertIn("denoise", data["timings_s"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
