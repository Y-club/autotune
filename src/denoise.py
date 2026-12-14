"""降噪：MossFormer2_SE_48K（clearvoice）。

模型是单声道 48k；立体声按通道分别处理，保持声像不变。
clearvoice 的接口吃文件路径，因此走临时 wav 中转。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import config

_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        import clearvoice  # noqa: PLC0415

        _MODEL = clearvoice.ClearVoice(
            task="speech_enhancement", model_names=[config.SE_MODEL_NAME]
        )
    return _MODEL


def enhance(x: np.ndarray, sr: int, model=None) -> np.ndarray:
    """输入 (n,) 或 (n, ch) float32，输出同形状。"""
    if sr != config.SAMPLE_RATE:
        raise ValueError(f"降噪要求 {config.SAMPLE_RATE}Hz，收到 {sr}")

    model = model or get_model()
    if x.ndim == 2:
        chans = [enhance(x[:, c], sr, model) for c in range(x.shape[1])]
        return np.stack(chans, axis=1).astype(np.float32)

    if x.size == 0:
        return x.copy()

    with tempfile.TemporaryDirectory(prefix="se_") as td:
        src = Path(td) / "in.wav"
        sf.write(src, x.astype(np.float32), sr)
        res = model(str(src), online_write=False)

    y = np.asarray(res, dtype=np.float32).reshape(-1)
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))
    return y[:x.size].astype(np.float32, copy=False)
