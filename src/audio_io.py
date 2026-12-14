"""媒体 I/O：抽轨、读写 wav、回封装。

视频流一律 -c:v copy，绝不重编码——微课文件动辄几百 MB，
重编码既慢又损画质。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import config


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} 失败:\n{proc.stderr[-1500:]}")
    return proc


def probe(path: str | Path) -> dict:
    out = _run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format",
        "-print_format", "json", str(path),
    ]).stdout
    data = json.loads(out)
    info = {
        "duration": float(data["format"].get("duration", 0.0)),
        "has_video": any(s["codec_type"] == "video" for s in data["streams"]),
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
        "channels": 0,
        "sample_rate": 0,
    }
    for s in data["streams"]:
        if s["codec_type"] == "audio":
            info["channels"] = int(s.get("channels", 2))
            info["sample_rate"] = int(s.get("sample_rate", 0))
            break
    return info


def extract_audio(src: str | Path, dst: str | Path,
                  sr: int | None = None,
                  channels: int | None = None) -> Path:
    """抽取音轨为 float32 wav。默认保留原声道数（上限 2）。"""
    sr = config.SAMPLE_RATE if sr is None else sr
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if channels is None:
        channels = min(2, max(1, probe(src)["channels"] or 2))

    _run([
        "ffmpeg", "-hide_banner", "-nostats", "-y", "-i", str(src),
        "-vn", "-ac", str(channels), "-ar", str(sr),
        "-c:a", "pcm_f32le", str(dst),
    ])
    return dst


def load(path: str | Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = x[:, 0]
    return x.astype(np.float32), int(sr)


def save(path: str | Path, x: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="FLOAT")
    return path


def mux(video: str | Path, audio: str | Path, dst: str | Path,
        bitrate: str = "192k") -> Path:
    """把处理后的音轨回封装到原视频，视频流不重编码。"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate,
        "-movflags", "+faststart", str(dst),
    ])
    return dst
