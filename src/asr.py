"""语音识别：词级时间戳 + 字幕。

气口定位依赖词与词之间的空隙，因此用 faster-whisper 的 word_timestamps。
顺带产出 SRT，对微课是独立价值。
"""

from __future__ import annotations

import numpy as np

import config

_MODEL = None

# 本地权重目录：绕开 HF 缓存与在线校验，离线也能用
LOCAL_MODEL_DIR = config.MODELS_DIR / "whisper-large-v3"


def resolve_model_path(model_name: str | None = None) -> str:
    """优先用本地目录，其次才交给 faster-whisper 按名字解析。"""
    if model_name:
        return model_name
    if (LOCAL_MODEL_DIR / "model.bin").exists():
        return str(LOCAL_MODEL_DIR)
    return config.WHISPER_MODEL


def get_model(model_name: str | None = None, device: str = "cuda",
              compute_type: str = "float16"):
    """进程内缓存模型，批量处理时省去反复加载。"""
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel  # noqa: PLC0415

        _MODEL = WhisperModel(resolve_model_path(model_name),
                              device=device, compute_type=compute_type)
    return _MODEL


def transcribe_words(x: np.ndarray, sr: int,
                     language: str | None = "zh",
                     model=None) -> tuple[list[tuple[float, float]], list[dict]]:
    """返回 (词级 [start,end] 秒, 分段列表用于生成字幕)。"""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if sr != 16_000:
        import librosa  # noqa: PLC0415

        mono = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16_000)
    else:
        mono = mono.astype(np.float32)

    model = model or get_model()
    segments, _ = model.transcribe(
        mono, language=language, word_timestamps=True,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 200},
    )

    words: list[tuple[float, float]] = []
    segs: list[dict] = []
    for seg in segments:
        segs.append({"start": seg.start, "end": seg.end, "text": seg.text.strip()})
        for w in (seg.words or []):
            words.append((float(w.start), float(w.end)))
    return words, segs


def write_srt(segments: list[dict], path) -> None:
    def ts(sec: float) -> str:
        h, rem = divmod(max(0.0, sec), 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"

    from pathlib import Path  # noqa: PLC0415

    Path(path).write_text(
        "\n".join(
            f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n"
            for i, s in enumerate(segments, 1)
        ),
        encoding="utf-8",
    )
