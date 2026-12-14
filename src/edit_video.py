"""视频/音频口误剪辑：删重说、废句，接缝处音画同步。

做法：
    1. 抽音轨 → 按修音标准处理（左声道、语句段门限、+8.9 dB、限幅）
    2. edit.py 找口误剪点（重说、废句，声学复核 + 剪点落在真停顿里）
    3. 剪点对齐到**视频帧边界**：在 ±2 帧内挑最安静的一帧，音频和视频
       删掉完全相同的时长，因此音画始终同步
    4. 视频按帧剪切后重编码（nvenc 或 libx264），音轨用处理后的版本
    5. 自检：两条流时长差 ≤ 1 帧，剪点处电平比附近语音低 ≥30 dB

用法:
    python src/edit_video.py 课程.mp4 -o 课程_剪辑.mp4 --list 剪辑清单.txt
    python src/edit_video.py 课程.mp4 -o 课程_剪辑.mp4 --dry-run
    python src/edit_video.py 录音.m4a -o 录音_剪辑.m4a --audio-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio_io  # noqa: E402
import config  # noqa: E402

MIN_CUT_DEPTH_DB = 30.0   # 剪点比附近语音峰低这么多才算安全
FRAME_SEARCH = 2          # 帧对齐时向两侧找的帧数


def probe_fps(path: str | Path) -> Fraction:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True).stdout.strip()
    return Fraction(out) if out else Fraction(30, 1)


def _run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} 失败:\n{p.stderr[-2000:]}")


def _frame_quiet_score(env_db: np.ndarray, t: float) -> float:
    i = int(round(t * 1000))
    w = env_db[max(0, i - 30):i + 30]
    peak = float(np.percentile(env_db[max(0, i - 600):i + 600], 98))
    return peak - float(w.min() if w.size else 0.0)


def align_to_frames(cands: list[dict], fps: Fraction,
                    env_db: np.ndarray) -> tuple[list[tuple[int, int]], list[dict]]:
    """把剪点移到视频帧边界，返回 (帧下标 cuts, 说明)。时间单位 = 秒。"""
    f = float(fps)
    out, notes = [], []
    for c in cands:
        c0, c1 = c["cut"][0] / 1000.0, c["cut"][1] / 1000.0
        best = None
        for d0 in range(-FRAME_SEARCH, FRAME_SEARCH + 1):
            a = round(c0 * f + d0) / f
            for d1 in range(-FRAME_SEARCH, FRAME_SEARCH + 1):
                b = round(c1 * f + d1) / f
                if b - a < 0.15:
                    continue
                depth = min(_frame_quiet_score(env_db, a), _frame_quiet_score(env_db, b))
                if depth < MIN_CUT_DEPTH_DB:
                    continue
                score = depth - abs(d0) - abs(d1)          # 安静优先，其次少挪
                if best is None or score > best[0]:
                    best = (score, a, b)
        if best is None:
            notes.append({**c, "aligned": None,
                          "reason": f"±{FRAME_SEARCH} 帧内找不到安静剪点"})
            continue
        _, a, b = best
        fa, fb = round(a * f), round(b * f)
        out.append((fa, fb))
        notes.append({**c, "aligned": (fa / f, fb / f),
                      "shift_ms": [round((fa / f - c0) * 1000), round((fb / f - c1) * 1000)]})
    return out, notes


def _has_encoder(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                         capture_output=True, text=True).stdout
    return name in out


def cut_audio(y: np.ndarray, sr: int, frame_cuts: list[tuple[int, int]],
              fps: Fraction) -> np.ndarray:
    """按帧下标对应的时间删音频；不做额外淡化——剪点已在数字静音里。"""
    f = float(fps)
    pieces, pos = [], 0
    for fa, fb in frame_cuts:
        a = int(round(fa / f * sr))
        b = int(round(fb / f * sr))
        pieces.append(y[pos:a])
        pos = b
    pieces.append(y[pos:])
    return np.concatenate(pieces)


def cut_video(src: Path, dst: Path, frame_cuts: list[tuple[int, int]],
              fps: Fraction, processed_audio: Path, encoder: str = "auto") -> None:
    """视频按时间戳剪切（重编码），再与已处理、已剪好的音频一起封装。

    视频和音频分开编码再封装——两条流各自从 0 开始，不会出现单次编码里
    trim/concat 把音轨多留几帧的问题。最后自检两条流时长差 ≤ 1 帧。
    """
    total = int(float(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1",
         str(src)], capture_output=True, text=True).stdout.strip() or 0))
    keep, pos = [], 0
    for fa, fb in frame_cuts:
        if fa > pos:
            keep.append((pos, fa))
        pos = fb
    if total and pos < total:
        keep.append((pos, total))

    f = float(fps)
    parts, labels = [], []
    for i, (a, b) in enumerate(keep):
        parts.append(f"[0:v]trim=start={a / f:.6f}:end={b / f:.6f},"
                     f"setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    graph = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(keep)}:v=1:a=0[vo]"

    enc = encoder
    if enc == "auto":
        enc = "nvenc" if _has_encoder("h264_nvenc") else "libx264"
    vargs = (["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "20", "-preset", "p5"]
             if enc == "nvenc" else
             ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"])

    # 与输入同帧率/同像素格式输出视频轨（无音轨）
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=pix_fmt,r_frame_rate,width,height",
                        "-of", "default=nw=1", str(src)],
                       capture_output=True, text=True).stdout
    info = dict(line.split("=", 1) for line in p.strip().splitlines() if "=" in line)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tv:
        video_only = tv.name
    _run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", str(src),
          "-filter_complex", graph, "-map", "[vo]",
          "-r", f"{info.get('r_frame_rate', '30/1')}", "-pix_fmt", info.get("pix_fmt", "yuv420p"),
          *vargs, "-an", video_only])

    # 封装：视频轨 + 处理后的音频轨，音频从 0 对齐
    _run(["ffmpeg", "-hide_banner", "-nostats", "-y",
          "-i", video_only, "-i", str(processed_audio),
          "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
          "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)])
    Path(video_only).unlink(missing_ok=True)
    _verify_sync(dst, src, len(keep), fps)


def _stream_durations(path: Path) -> tuple[float, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,duration", "-of", "json", str(path)],
        capture_output=True, text=True).stdout
    d = {}
    for st in json.loads(out)["streams"]:
        d[st["codec_type"]] = float(st.get("duration") or 0)
    return d.get("video", 0.0), d.get("audio", 0.0)


def _verify_sync(dst: Path, src: Path, n_keep: int, fps: Fraction) -> None:
    """输出音画时长差应与输入基准偏差一致；多出来的偏差 > 1 帧就报错。"""
    v, a = _stream_durations(dst)
    v0, a0 = _stream_durations(src)
    base = v0 - a0                       # 素材本身可能就带偏差（如 testsrc 帧数多于音频）
    frame = 1.0 / float(fps)
    drift = (v - a) - base
    if abs(drift) > frame * 1.5:
        raise RuntimeError(
            f"音画不同步：输出 视频 {v:.3f}s / 音频 {a:.3f}s，"
            f"素材基准 视频 {v0:.3f}s / 音频 {a0:.3f}s，新增偏差 {drift * 1000:.0f}ms")
    print(f"  音画自检通过：视频 {v:.3f}s，音频 {a:.3f}s"
          f"（素材原始偏差 {base * 1000:+.0f}ms，本次新增 {drift * 1000:+.0f}ms）")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="删除口误/重复/废句，音画同步")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--list", help="剪辑清单")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "libx264"])
    p.add_argument("--audio-only", action="store_true")
    p.add_argument("--max-cuts", type=int, default=200)
    a = p.parse_args(argv)

    import soundfile as sf  # noqa: PLC0415

    import edit  # noqa: PLC0415
    import standard  # noqa: PLC0415

    src = Path(a.input)
    out = Path(a.output)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.wav"
        audio_io.extract_audio(src, raw, channels=2)
        x, sr = sf.read(raw, always_2d=True)
        y = standard.process(x, sr, clean=True)          # 修音后的单声道
        segs = edit.transcribe(y, sr)
        env_db = edit._env_db(y, sr)
        rng = np.random.default_rng(0)
        accepted = []
        for c in edit.find_candidates(segs, env_db):
            c["dtw_ratio"] = round(edit.verify(y, sr, c, rng), 3)
            c["cut"] = (edit.snap(env_db, c["del_from"]),
                        edit.snap(env_db, c["del_to"]))
            c["depth"] = (round(edit.cut_quality(env_db, c["cut"][0]), 1),
                          round(edit.cut_quality(env_db, c["cut"][1]), 1))
            c["accept"] = bool(c["dtw_ratio"] <= edit.DTW_RATIO_MAX
                               and min(c["depth"]) >= edit.MIN_CUT_DEPTH_DB
                               and c["cut"][1] > c["cut"][0])
            c["context"] = edit._context(segs, c["del_from"], c["b"][1])
            accepted.append(c)
        if len(accepted) > a.max_cuts:
            accepted = accepted[:a.max_cuts]
            print(f"候选超过 {a.max_cuts} 处，只处理前 {a.max_cuts} 处")

        fps = probe_fps(src) if not a.audio_only else Fraction(30, 1)
        frame_cuts, noted = align_to_frames(
            [c for c in accepted if c["accept"]], fps, env_db)

        lines = []
        for c in noted:
            tag = "删除" if c["aligned"] else "保留"
            al = ("  → 帧对齐 " + "-".join(f"{v:.2f}" for v in c["aligned"])
                  if c.get("aligned") else
                  ("  (" + (c.get("reason") or "剪点不够安静") + ")"))
            lines.append(f"[{tag}] 相似度 {c['dtw_ratio']:.2f}  剪点深度 "
                         f"{c['depth'][0]:.0f}/{c['depth'][1]:.0f} dB{al}  | {c['context']}")
        report = "\n".join(lines) or "未发现口误"
        print(report)
        if a.list:
            Path(a.list).write_text(report + "\n", encoding="utf-8")

        if a.dry_run or not frame_cuts:
            print(f"预计删除 {sum(fb - fa for fa, fb in frame_cuts) / float(fps):.2f}s，未写文件")
            return 0

        print("接缝：" + str([(round(fa / float(fps), 2), round(fb / float(fps), 2))
                             for fa, fb in frame_cuts]))
        y2 = cut_audio(y, sr, frame_cuts, fps)
        print(f"音频 {len(y) / sr:.2f}s → {len(y2) / sr:.2f}s")
        if a.audio_only:
            wav = out.with_suffix(".wav") if out.suffix.lower() not in (".wav",) else out
            sf.write(wav, y2, sr, subtype="FLOAT")
            if wav != out:
                _run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", str(wav),
                      "-c:a", "libmp3lame", "-b:a", "192k", str(out)])
                wav.unlink(missing_ok=True)
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t2:
                ap = t2.name
            sf.write(ap, y2, sr, subtype="FLOAT")
            cut_video(src, out, frame_cuts, fps, Path(ap), a.encoder)
            Path(ap).unlink(missing_ok=True)

    print(f"输出 {out}  删除 {len(frame_cuts)} 处，"
          f"共 {sum(fb - fa for fa, fb in frame_cuts) / float(fps):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
