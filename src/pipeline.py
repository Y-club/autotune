"""编排器：微课/录课音频修音流水线。

用法:
    python src/pipeline.py 课程.mp4 -o 课程_修音.mp4
    python src/pipeline.py 课程.mp4 -o 课程_修音.mp4 --preset fast
    python src/pipeline.py 录音.wav  -o 录音_修音.wav --skip breath --srt 字幕.srt

设计要点：
    * 顺序固定：去瞬态 → 降噪 → 气口 → 去齿音 → EQ → 均衡 → 限幅 → 响度
    * 每一步都保持长度不变，因此视频画面与口型始终对齐
    * 结尾回封装时视频流 -c:v copy，不重编码
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

STAGE_ORDER = ["declick", "denoise", "breath", "deess", "eq", "level", "gain", "limit"]

PRESETS = {
    "high": set(STAGE_ORDER) | {"loudnorm"},
    "fast": {"declick", "deess", "eq", "level", "gain", "limit", "loudnorm"},
    "none": set(),
}

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".m4v", ".ts"}


@dataclass
class Ctx:
    x: object                      # np.ndarray
    sr: int
    words: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    log: object = print
    info: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


# ------------------------------------------------------------------ 各环节

def stage_declick(ctx: Ctx) -> None:
    import declick  # noqa: PLC0415

    ctx.x, regions = declick.remove_clicks(ctx.x, ctx.sr)
    ctx.info["declick_regions"] = len(regions)
    ctx.info["declick_ms"] = round(sum(e - s for s, e in regions) / ctx.sr * 1000, 1)


def stage_denoise(ctx: Ctx) -> None:
    import denoise  # noqa: PLC0415

    ctx.x = denoise.enhance(ctx.x, ctx.sr)


def stage_breath(ctx: Ctx) -> None:
    import asr  # noqa: PLC0415
    import breath  # noqa: PLC0415

    if not ctx.words:
        ctx.words, ctx.segments = asr.transcribe_words(ctx.x, ctx.sr)
    regions = breath.detect_breaths(ctx.x, ctx.sr, ctx.words)
    ctx.x = breath.apply_gain_regions(ctx.x, ctx.sr, regions)
    ctx.info["breaths"] = len(regions)
    ctx.info["words"] = len(ctx.words)


def stage_deess(ctx: Ctx) -> None:
    import deess  # noqa: PLC0415

    ctx.x = deess.deess(ctx.x, ctx.sr)


def stage_eq(ctx: Ctx) -> None:
    import dynamics  # noqa: PLC0415

    ctx.x = dynamics.highpass(ctx.x, ctx.sr)


def stage_level(ctx: Ctx) -> None:
    import dynamics  # noqa: PLC0415

    ctx.x, gain_db = dynamics.level(ctx.x, ctx.sr)
    ctx.info["level_gain_db"] = [round(float(gain_db.min()), 2),
                                 round(float(gain_db.max()), 2)]


def stage_gain(ctx: Ctx) -> None:
    """响度补偿：把整体响度推到目标，给限幅留出峰值余量。

    放在限幅之前很关键——先增益再限幅，峰值由限幅器兜底；
    反过来做则会因为峰值余量不足而永远够不到目标响度。
    """
    import numpy as np  # noqa: PLC0415
    import pyloudnorm as pyln  # noqa: PLC0415

    mono = ctx.x.mean(axis=1) if ctx.x.ndim == 2 else ctx.x
    meter = pyln.Meter(ctx.sr)
    lufs = float(meter.integrated_loudness(mono.astype(np.float64)))
    if not np.isfinite(lufs) or lufs <= -70:
        ctx.info["gain_db"] = 0.0
        return

    peak = float(np.max(np.abs(ctx.x))) or 1e-9
    peak_db = 20.0 * np.log10(peak)
    # 目标响度与峰值余量取较小者，留 0.5dB 给限幅器
    want = config.TARGET_LUFS - lufs
    room = config.LIMIT_CEILING_DB - peak_db - 0.5
    g = min(want, room)

    ctx.x = (ctx.x * (10.0 ** (g / 20.0))).astype(np.float32)
    ctx.info["gain_db"] = round(g, 2)
    ctx.info["loudness_pre"] = round(lufs, 2)


def stage_limit(ctx: Ctx) -> None:
    import dynamics  # noqa: PLC0415

    ctx.x = dynamics.limit(ctx.x, ctx.sr)


STAGE_FUNCS = {
    "declick": stage_declick,
    "denoise": stage_denoise,
    "breath": stage_breath,
    "deess": stage_deess,
    "eq": stage_eq,
    "level": stage_level,
    "gain": stage_gain,
    "limit": stage_limit,
}


# ------------------------------------------------------------------ 主流程

def process(src: str | Path, dst: str | Path,
            preset: str = "high",
            skip: set[str] | None = None,
            only: set[str] | None = None,
            language: str | None = "zh",
            srt: str | Path | None = None,
            report: str | Path | None = None,
            target_lufs: float | None = None,
            log=print) -> dict:
    import audio_io  # noqa: PLC0415
    import loudness  # noqa: PLC0415

    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)

    skip = skip or set()
    enabled = PRESETS[preset] if preset in PRESETS else set(STAGE_ORDER)
    if only:
        enabled &= only
    enabled -= skip

    t_all = time.time()
    info = audio_io.probe(src)
    if not info["has_audio"]:
        raise RuntimeError(f"{src} 没有音轨")

    log(f"输入 {src.name}  {info['duration']:.1f}s  "
        f"{info['channels']}ch  {'视频' if info['has_video'] else '纯音频'}")
    log(f"启用环节: {', '.join(s for s in STAGE_ORDER + ['loudnorm'] if s in enabled) or '无'}")

    with tempfile.TemporaryDirectory(prefix="fixaudio_") as td:
        tmp = Path(td)
        raw = audio_io.extract_audio(src, tmp / "raw.wav")
        x, sr = audio_io.load(raw)

        ctx = Ctx(x=x, sr=sr, log=log)
        ctx.info["duration_s"] = round(len(x) / sr, 3)
        ctx.info["channels"] = 1 if ctx.x.ndim == 1 else ctx.x.shape[1]

        for name in STAGE_ORDER:
            if name not in enabled:
                continue
            t0 = time.time()
            try:
                STAGE_FUNCS[name](ctx)
            except Exception:  # noqa: BLE001
                log(f"  [{name}] 失败，跳过:\n{traceback.format_exc(limit=2)}")
                ctx.info[f"{name}_error"] = traceback.format_exc(limit=1).strip()
            dt = time.time() - t0
            ctx.timings[name] = round(dt, 2)
            log(f"  [{name:<8}] {dt:6.2f}s   {len(ctx.x) / sr:8.3f}s 音频")

        # 长度自检：任何环节都不应改变时长
        expect = int(round(ctx.info["duration_s"] * sr))
        if abs(len(ctx.x) - expect) > 1:
            log(f"  警告: 长度变化 {len(ctx.x)} -> {expect}，已对齐")
            if len(ctx.x) > expect:
                ctx.x = ctx.x[:expect]
            else:
                pad = [(0, expect - len(ctx.x))] + [(0, 0)] * (ctx.x.ndim - 1)
                import numpy as np  # noqa: PLC0415

                ctx.x = np.pad(ctx.x, pad)

        stage_wav = audio_io.save(tmp / "stage.wav", ctx.x, sr)

        if "loudnorm" in enabled:
            t0 = time.time()
            final_wav = tmp / "final.wav"
            try:
                m = loudness.normalize(stage_wav, final_wav,
                                       target_lufs=target_lufs)
                ctx.info["loudness_in"] = float(m["input_i"])
                ctx.info["loudness_target"] = float(
                    target_lufs if target_lufs is not None else config.TARGET_LUFS
                )
                ctx.timings["loudnorm"] = round(time.time() - t0, 2)
                log(f"  [loudnorm ] {ctx.timings['loudnorm']:6.2f}s   "
                    f"{ctx.info['loudness_in']:.1f} -> {ctx.info['loudness_target']:.1f} LUFS")
                stage_wav = final_wav
            except Exception:  # noqa: BLE001
                log(f"  [loudnorm] 失败，使用未归一化结果:\n{traceback.format_exc(limit=2)}")

        dst.parent.mkdir(parents=True, exist_ok=True)
        if info["has_video"] and dst.suffix.lower() in VIDEO_SUFFIXES:
            audio_io.mux(src, stage_wav, dst)
            log(f"输出 {dst}（视频流未重编码）")
        else:
            import shutil  # noqa: PLC0415

            shutil.copyfile(stage_wav, dst)
            log(f"输出 {dst}")

    if srt and not ctx.segments:
        # 字幕独立于气口环节：跳过 breath 也要能出字幕
        try:
            import asr  # noqa: PLC0415

            _, ctx.segments = asr.transcribe_words(ctx.x, ctx.sr, language=language)
        except Exception:  # noqa: BLE001
            log(f"  字幕生成失败:\n{traceback.format_exc(limit=2)}")

    if srt and ctx.segments:
        import asr  # noqa: PLC0415

        asr.write_srt(ctx.segments, srt)
        log(f"字幕 {srt}")

    ctx.info["timings_s"] = ctx.timings
    ctx.info["total_s"] = round(time.time() - t_all, 2)
    if report:
        Path(report).write_text(
            json.dumps(ctx.info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(f"报告 {report}")
    return ctx.info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="微课/录课音频修音：降噪 / 去气口 / 去齿音 / 音量均衡 / 响度规整"
    )
    p.add_argument("input", help="输入视频或音频")
    p.add_argument("-o", "--output", required=True, help="输出路径")
    p.add_argument("--preset", default="high", choices=sorted(PRESETS))
    p.add_argument("--skip", nargs="*", default=[], choices=STAGE_ORDER)
    p.add_argument("--only", nargs="*", default=None,
                   choices=STAGE_ORDER + ["loudnorm"])
    p.add_argument("--language", default="zh", help="识别语言，传 none 关闭识别")
    p.add_argument("--srt", default=None, help="同时输出字幕到该路径")
    p.add_argument("--report", default=None, help="输出 JSON 报告")
    p.add_argument("--lufs", type=float, default=None, help="目标响度，默认 -16")
    a = p.parse_args(argv)

    lang = None if a.language.lower() in {"none", "off", ""} else a.language
    try:
        process(a.input, a.output, preset=a.preset,
                skip=set(a.skip), only=set(a.only) if a.only else None,
                language=lang, srt=a.srt, report=a.report,
                target_lufs=a.lufs)
    except Exception as exc:  # noqa: BLE001
        print(f"失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
