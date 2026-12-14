"""响度归一化：ffmpeg loudnorm 两遍法。

两遍法先测量再线性归一化，比单遍动态模式保真得多——微课要长时间听，
动态模式引入的呼吸起伏非常明显。
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import config

_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.S)


def _ffmpeg() -> str:
    return "ffmpeg"


def measure(path: str | Path,
            target_lufs: float | None = None,
            target_tp: float | None = None,
            target_lra: float | None = None) -> dict:
    target_lufs = config.TARGET_LUFS if target_lufs is None else target_lufs
    target_tp = config.TARGET_TRUE_PEAK if target_tp is None else target_tp
    target_lra = config.TARGET_LRA if target_lra is None else target_lra

    af = f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json"
    proc = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostats", "-i", str(path),
         "-af", af, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = _JSON_RE.search(proc.stderr)
    if not m:
        raise RuntimeError(f"loudnorm 测量失败:\n{proc.stderr[-1500:]}")
    return json.loads(m.group(0))


def normalize(src: str | Path, dst: str | Path,
              target_lufs: float | None = None,
              target_tp: float | None = None,
              target_lra: float | None = None,
              sample_rate: int | None = None) -> dict:
    """两遍法归一化，输出 wav（pcm_f32le）。返回测量结果。

    线性模式保真最好，但它的增益受真峰值上限约束：素材很轻、
    峰值/响度比很大时抬不到目标。此时回退动态模式——它以内部限幅
    换取达标，是唯一能真正到位的做法。
    """
    target_lufs = config.TARGET_LUFS if target_lufs is None else target_lufs
    target_tp = config.TARGET_TRUE_PEAK if target_tp is None else target_tp
    target_lra = config.TARGET_LRA if target_lra is None else target_lra
    sample_rate = config.SAMPLE_RATE if sample_rate is None else sample_rate

    m = measure(src, target_lufs, target_tp, target_lra)

    gain_needed = target_lufs - float(m["input_i"])
    gain_room = target_tp - float(m["input_tp"])
    linear = gain_needed <= gain_room + 0.1

    af = (
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
        f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
        f":offset={m['target_offset']}:linear={'true' if linear else 'false'}"
        f":print_format=summary"
    )
    proc = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostats", "-y", "-i", str(src),
         "-af", af, "-ar", str(sample_rate), "-c:a", "pcm_f32le", str(dst)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not Path(dst).exists():
        raise RuntimeError(f"loudnorm 归一化失败:\n{proc.stderr[-1500:]}")

    # 复核：动态模式偶有 0.5 LU 内偏差，超出就再补一次静态增益
    try:
        chk = measure(dst, target_lufs, target_tp, target_lra)
        got = float(chk["input_i"])
        err = target_lufs - got
        room = target_tp - float(chk["input_tp"])
        if abs(err) > 0.5 and (err < 0 or err <= room):
            gain = min(err, room) if err > 0 else err
            tmp = Path(str(dst) + ".tmp.wav")
            subprocess.run(
                [_ffmpeg(), "-hide_banner", "-nostats", "-y", "-i", str(dst),
                 "-af", f"volume={gain:.2f}dB",
                 "-c:a", "pcm_f32le", str(tmp)],
                check=True, capture_output=True, text=True,
            )
            tmp.replace(dst)
            chk = measure(dst, target_lufs, target_tp, target_lra)
            m["correction_db"] = round(float(gain), 2)
        m["output_i"] = float(chk["input_i"])
        m["output_tp"] = float(chk["input_tp"])
    except Exception:  # noqa: BLE001
        pass

    m["mode"] = "linear" if linear else "dynamic"
    return m
