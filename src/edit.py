"""口误剪辑：删除重说的半句、结巴重复字，接缝不留半个音节。

流程：
    1. Whisper 逐字时间戳（提示词鼓励保留口头禅与重复）
    2. 文本找「重说」模式：A…A' 其中 A 为 ≥2 个汉字，两遍之间最多夹 3 个字，
       且两遍开头都是断点（分句首或能量下沉）——真口误是「起头、说错、从头再来」
       （如「表示从过去开始日益｜表示从过去开始一直…」删前一遍）
       英文重复一律跳过——课堂里那是有意强调
    3. 声学复核：两遍的 MFCC 做 DTW，比随机对照近才算真重复
    4. 剪点吸附到能量谷底（Whisper 时间戳常偏 100–400ms，不能直接用）
    5. 拼接：谷底在静音里直接拼；否则 15ms 等功率交叉淡化。
       接缝处停顿过短时补静音到 SAFE_PAUSE_MS，避免「突然接上」

用法:
    python src/edit.py 已门限.wav -o 剪辑后.wav --list 剪辑清单.txt
    python src/edit.py 已门限.wav -o 剪辑后.wav --words words.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

MAX_UNIT_CHARS = 12        # 重说单元最长字数
MIN_UNIT_CHARS = 2         # 单字叠词（看看、想想）不算
MAX_BETWEEN_CHARS = 3      # 两遍之间允许夹的字（说错的那几个字）
SNAP_BACK_MS = 400.0       # 剪点吸附的搜索范围（Whisper 偏差可达 ±400ms）
SNAP_FWD_MS = 450.0
MIN_CUT_DEPTH_DB = 30.0    # 剪点电平至少比附近语音峰低这么多，否则放弃这一刀
XFADE_MS = 15.0
SAFE_PAUSE_MS = 180.0      # 接缝两侧都是停顿时，停顿至少这么长
DTW_RATIO_MAX = 0.80       # 两遍 DTW 距离 / 随机对照距离 ≤ 此值才算真重复

PROMPT = "嗯，呃，这个这个，那个，就是就是，我们我们先看，啊不对，重新说一下。"
_PUNCT = re.compile(r"[\s,，。.!！?？、;；:：\"'“”‘’《》()（）\-—…]+")


# ------------------------------------------------------------------ 转写

def transcribe(mono: np.ndarray, sr: int) -> list[dict]:
    import config  # noqa: F401,PLC0415
    import torch  # noqa: F401,PLC0415  先载入 CUDA 运行库，ctranslate2 才找得到 cublas
    import librosa  # noqa: PLC0415

    import asr  # noqa: PLC0415

    pcm = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16_000)
    segs, _ = asr.get_model().transcribe(
        pcm, language="zh", word_timestamps=True, vad_filter=False,
        condition_on_previous_text=False, beam_size=5, initial_prompt=PROMPT)
    return [{"start": s.start, "end": s.end, "text": s.text.strip(),
             "words": [{"w": w.word, "s": w.start, "e": w.end, "p": w.probability}
                       for w in (s.words or [])]} for s in segs]


def _chars(segments: list[dict]) -> list[tuple[str, float, float, bool]]:
    """展开成逐字序列 (字, 起, 止, 是否分句首字)。多字词按时长均分。"""
    out = []
    for seg in segments:
        first = True
        for w in seg["words"]:
            t = _PUNCT.sub("", w["w"])
            if not t:
                continue
            if t.isascii():                      # 英文词整体作为一个单元
                out.append((t.lower(), w["s"], w["e"], first))
                first = False
                continue
            step = (w["e"] - w["s"]) / len(t)
            for i, c in enumerate(t):
                out.append((c, w["s"] + i * step, w["s"] + (i + 1) * step, first and i == 0))
            first = False
    return out


def _has_break(env: np.ndarray | None, ch, q: int) -> bool:
    """第二遍开头之前是否有断点：分句首字，或前后 ±120ms 内能量明显下沉。"""
    if ch[q][3]:
        return True
    if env is None:
        return False
    c = int(ch[q][1] * 1000)
    w = env[max(0, c - 120):c + 120]
    spk = env[c:c + 300]
    return bool(w.size and spk.size and w.min() < np.median(spk) - 18.0)


def find_sentence_retakes(segments: list[dict], min_ratio: float = 0.85) -> list[dict]:
    """整句重说：相邻两句文字高度相似，且中间有停顿 —— 删前一句。"""
    import difflib  # noqa: PLC0415

    out = []
    for i in range(len(segments) - 1):
        a, b = segments[i], segments[i + 1]
        gap = b["start"] - a["end"]
        ta, tb = _PUNCT.sub("", a["text"]), _PUNCT.sub("", b["text"])
        if len(ta) < 6 or len(tb) < 6 or not (0.12 <= gap <= 4.0):
            continue
        if any(c.isascii() for c in ta) or any(c.isascii() for c in tb):
            continue
        r = difflib.SequenceMatcher(None, ta, tb).ratio()
        if r >= min_ratio:
            out.append({"del_from": a["start"], "del_to": b["start"],
                        "a": (a["start"], a["end"]), "b": (b["start"], b["end"]),
                        "unit_len": len(ta), "between": 0, "kind": "整句重说",
                        "text_ratio": round(r, 3)})
    return out


def find_candidates(segments: list[dict], env: np.ndarray | None = None) -> list[dict]:
    ch = _chars(segments)
    toks = [c[0] for c in ch]
    n = len(toks)
    cands, p = [], 0
    while p < n:
        hit = None
        for k in range(min(MAX_UNIT_CHARS, (n - p) // 2), MIN_UNIT_CHARS - 1, -1):
            unit = toks[p:p + k]
            if any(t.isascii() for t in unit):
                continue
            for gap in range(0, MAX_BETWEEN_CHARS + 1):
                q = p + k + gap
                if q + k <= n and toks[q:q + k] == unit \
                        and _has_break(env, ch, q) \
                        and (_has_break(env, ch, p) or (gap == 0 and ch[q][3])) \
                        and (gap == 0 or (ch[q][3] and not any(c[3] for c in ch[p + k:q]))):
                    # 夹在中间的字必须属于第一遍（说错的尾巴），而不是第二句的开头
                    hit = (k, q)
                    break
            if hit:
                break
        if hit:
            k, q = hit
            cands.append({
                "del_from": ch[p][1], "del_to": ch[q][1],
                "a": (ch[p][1], ch[p + k - 1][2]), "b": (ch[q][1], ch[q + k - 1][2]),
                "unit_len": k, "between": q - p - k,
            })
            p = q
        else:
            p += 1
    for c in find_sentence_retakes(segments):
        if not any(abs(c["del_from"] - d["del_from"]) < 1.0 for d in cands):
            cands.append(c)
    return sorted(cands, key=lambda d: d["del_from"])


# ------------------------------------------------------------------ 声学复核

def _mfcc(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa  # noqa: PLC0415

    m = librosa.feature.mfcc(y=x.astype(np.float32), sr=sr, n_mfcc=20,
                             n_fft=1024, hop_length=240)[1:]
    return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-6)


def _dtw(a: np.ndarray, b: np.ndarray) -> float:
    import librosa  # noqa: PLC0415

    if a.shape[1] < 3 or b.shape[1] < 3:
        return float("inf")
    d, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    return float(d[-1, -1] / len(wp))


def verify(x: np.ndarray, sr: int, cand: dict, rng: np.random.Generator) -> float:
    """返回 两遍距离 / 随机对照距离 中位数。越小越像同一段话。"""
    def cut(t0, t1):
        return x[max(0, int(t0 * sr)):int(t1 * sr)]

    a, b = cut(*cand["a"]), cut(*cand["b"])
    fa = _mfcc(a, sr)
    d_ab = _dtw(fa, _mfcc(b, sr))
    dur = len(b)
    ctrl = []
    for _ in range(8):
        s = int(rng.integers(0, max(1, len(x) - dur)))
        seg = x[s:s + dur]
        if np.sqrt(np.mean(seg ** 2)) < 10 ** (-45 / 20):
            continue
        ctrl.append(_dtw(fa, _mfcc(seg, sr)))
    return d_ab / float(np.median(ctrl)) if ctrl else float("inf")


# ------------------------------------------------------------------ 剪接

def _env_db(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d  # noqa: PLC0415

    hop = sr // 1000
    p = uniform_filter1d(x.astype(np.float64) ** 2, size=int(sr * 0.005), mode="nearest")[::hop]
    return 10.0 * np.log10(np.maximum(p, 1e-20))


def snap(env: np.ndarray, t: float) -> int:
    """把 Whisper 时间点吸附到真正的停顿上，返回 ms 下标。

    Whisper 词时间常偏 100–400ms，直接用会切进字的起音或残留字尾。
    做法：在 [t-SNAP_BACK, t+SNAP_FWD] 内找「安静区」（低于附近语音峰 35dB
    且低于 -55dB、连续 ≥20ms），取**结束点离 t 最近**的一段，剪在其末端——
    即紧贴下一个字的起音之前，前一个字的尾音完整留在左边。
    找不到安静区时退回离 t 最近的局部谷底。
    """
    c = int(t * 1000)
    a, b = max(0, c - int(SNAP_BACK_MS)), min(env.size, c + int(SNAP_FWD_MS))
    w = env[a:b]
    if w.size == 0:
        return c
    peak = float(np.percentile(env[max(0, c - 600):c + 600], 98))
    quiet = w < min(-55.0, peak - 35.0)
    d = np.diff(np.r_[0, quiet.astype(np.int8), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    runs = [(s0, e0) for s0, e0 in zip(starts, ends) if e0 - s0 >= 20]
    if runs:
        s0, e0 = min(runs, key=lambda r: abs(a + r[1] - c))
        return a + int(e0) - 3
    # 退回：离 t 最近的局部谷底
    from scipy.signal import argrelmin  # noqa: PLC0415

    mins = argrelmin(w, order=15)[0]
    if mins.size == 0:
        return a + int(np.argmin(w))
    return a + int(mins[np.argmin(np.abs(a + mins - c))])


def cut_quality(env: np.ndarray, i: int) -> float:
    """剪点处电平比附近语音峰低多少 dB（越大越安全）。"""
    peak = float(np.percentile(env[max(0, i - 600):i + 600], 98))
    return peak - float(env[min(max(i, 0), env.size - 1)])


def _silent_run(env: np.ndarray, i: int, step: int, thr: float = -80.0) -> int:
    n = 0
    while 0 <= i < env.size and env[i] < thr:
        n += 1
        i += step
    return n


def apply_cuts(x: np.ndarray, sr: int, cuts: list[tuple[int, int]]) -> tuple[np.ndarray, list[dict]]:
    env = _env_db(x, sr)
    ms = sr // 1000
    xf = int(sr * XFADE_MS / 1000)
    pieces, info, pos = [], [], 0
    for c0, c1 in sorted(cuts):
        left, right = x[pos:c0 * ms], x[c1 * ms:]
        pl = _silent_run(env, c0 - 1, -1)
        pr = _silent_run(env, c1, +1)
        pad = 0
        if pl > 0 or pr > 0:                         # 接缝在停顿里：数字静音直接拼
            joined = pl + pr
            if joined < SAFE_PAUSE_MS:
                pad = int(SAFE_PAUSE_MS - joined)
            pieces.append(left)
            if pad:
                pieces.append(np.zeros(pad * ms, dtype=x.dtype))
            mode = "静音拼接"
        else:                                        # 句内：等功率交叉淡化
            k = min(xf, len(left), len(x) - c1 * ms)
            t = np.linspace(0, np.pi / 2, k)
            mix = left[len(left) - k:] * np.cos(t) + x[c1 * ms:c1 * ms + k] * np.sin(t)
            pieces += [left[:len(left) - k], mix]
            c1 = c1 + k // ms
            mode = f"交叉淡化 {XFADE_MS:.0f}ms"
        info.append({"from": c0 / 1000, "to": c1 / 1000, "removed_ms": c1 - c0,
                     "pause_ms": pl + pr + pad, "mode": mode})
        pos = c1 * ms
    pieces.append(x[pos:])
    return np.concatenate(pieces), info


# ------------------------------------------------------------------ 主流程

def run(x: np.ndarray, sr: int, segments: list[dict] | None = None,
        dry_run: bool = False) -> tuple[np.ndarray, list[dict], list[dict]]:
    segments = segments if segments is not None else transcribe(x, sr)
    rng = np.random.default_rng(0)
    env = _env_db(x, sr)
    text_of = {round(s["start"], 2): s["text"] for s in segments}  # noqa: F841
    decided = []
    for c in find_candidates(segments, env):
        r = verify(x, sr, c, rng)
        c["dtw_ratio"] = round(r, 3)
        c["accept"] = bool(r <= DTW_RATIO_MAX)
        c["cut"] = (snap(env, c["del_from"]), snap(env, c["del_to"]))
        c["depth"] = (round(cut_quality(env, c["cut"][0]), 1), round(cut_quality(env, c["cut"][1]), 1))
        if c["accept"] and min(c["depth"]) < MIN_CUT_DEPTH_DB:
            c["accept"] = False                 # 找不到干净剪点：宁可不剪，也不留半个音节
            c["reason"] = "剪点不够安静"
        c["context"] = _context(segments, c["del_from"], c["b"][1])
        decided.append(c)
    cuts = [c["cut"] for c in decided if c["accept"] and c["cut"][1] > c["cut"][0]]
    if dry_run or not cuts:
        return x, decided, []
    y, info = apply_cuts(x, sr, cuts)
    return y, decided, info


def _context(segments, t0, t1) -> str:
    return " ".join(s["text"] for s in segments if s["end"] > t0 - 0.05 and s["start"] < t1 + 0.05)


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="删除口误重说，接缝不留半个音节")
    p.add_argument("input", help="单声道 wav（建议先过 standard.py）")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--words", help="已有的转写 json（跳过 Whisper）")
    p.add_argument("--save-words", help="把转写结果存为 json")
    p.add_argument("--list", help="剪辑清单输出路径")
    p.add_argument("--dry-run", action="store_true", help="只列候选，不剪")
    a = p.parse_args(argv)

    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(a.input, always_2d=True)
    x = x[:, 0].astype(np.float32)
    segs = json.loads(Path(a.words).read_text(encoding="utf-8")) if a.words else None
    if segs is None:
        segs = transcribe(x, sr)
        if a.save_words:
            Path(a.save_words).write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    y, decided, info = run(x, sr, segs, dry_run=a.dry_run)

    lines = []
    for c in decided:
        tag = "删除" if c["accept"] else "保留"
        lines.append(f"[{tag}] {_fmt(c['cut'][0] / 1000)}–{_fmt(c['cut'][1] / 1000)}  "
                     f"相似度比 {c['dtw_ratio']:.2f}  剪点深度 {c['depth'][0]:.0f}/{c['depth'][1]:.0f} dB"
                     f"{'  (' + c['reason'] + ')' if c.get('reason') else ''}  | {c['context']}")
    for i in info:
        lines.append(f"    接缝 {_fmt(i['from'])}: 删 {i['removed_ms']}ms，停顿 {i['pause_ms']}ms，{i['mode']}")
    report = "\n".join(lines) or "未发现口误重说"
    print(report)
    if a.list:
        Path(a.list).write_text(report + "\n", encoding="utf-8")
    sf.write(a.output, y, sr, subtype="FLOAT")
    print(f"输出 {a.output}  {len(x) / sr:.2f}s → {len(y) / sr:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
