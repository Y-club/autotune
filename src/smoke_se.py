"""MossFormer2_SE_48K 冒烟测试。

生成一段合成的"语音+噪声"，走一遍 ClearerVoice 语音增强，
确认权重能下载、GPU 推理通路完整。

用法:
    .\\.venv\\Scripts\\python.exe src\\smoke_se.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import config  # noqa: E402

SR = config.SAMPLE_RATE
WORK = config.OUTPUT_DIR / "_smoke"
WORK.mkdir(parents=True, exist_ok=True)


def make_input() -> Path:
    """3 秒：220Hz 基频 + 谐波 + 宽带噪声，模拟带噪人声。"""
    t = np.arange(int(SR * 3)) / SR
    sig = 0.12 * np.sin(2 * np.pi * 220 * t)
    sig += 0.05 * np.sin(2 * np.pi * 440 * t)
    sig += 0.03 * np.sin(2 * np.pi * 660 * t)
    rng = np.random.default_rng(0)
    sig += 0.02 * rng.standard_normal(t.size)
    path = WORK / "in.wav"
    sf.write(path, sig.astype(np.float32), SR)
    return path


def main() -> int:
    src = make_input()
    print(f"输入: {src}  {sf.info(src).duration:.2f}s @ {SR}Hz", flush=True)

    import clearvoice  # noqa: PLC0415

    t0 = time.time()
    cv = clearvoice.ClearVoice(task="speech_enhancement",
                               model_names=[config.SE_MODEL_NAME])
    print(f"模型加载 {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    res = cv(str(src), online_write=False)
    n = res.shape[-1] if hasattr(res, "shape") else len(res)
    print(f"推理 {time.time() - t0:.1f}s  输出 {n} samples", flush=True)

    out = WORK / "out.wav"
    arr = np.asarray(res, dtype=np.float32).reshape(-1)
    sf.write(out, arr, SR)
    print(f"输出: {out}", flush=True)

    # 降噪有效性：估算底噪段能量变化
    print(f"in_rms={np.sqrt((sf.read(src)[0] ** 2).mean()):.4f} "
          f"out_rms={np.sqrt((arr ** 2).mean()):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
