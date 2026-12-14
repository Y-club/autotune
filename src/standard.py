"""用户修音标准（由「新录音 21_修音.mp3」逐帧拟合得出）。

处理链：
    1. 取左声道
    2. 语句段门限（默认）：左声道 10ms RMS ≥ -46 dB 判为语音；
       字间 <200ms 的空隙桥接不关门（句内不被切碎）；段起点回溯到吸气与
       语音之间的能量谷底（首字辅音完整、吸气不带进来），段终点前探到字尾
       衰减的谷底；两端 12ms / 40ms 余弦淡入淡出；段外数字静音。
       旧版逐帧门限保留为 --legacy-gate（会造成句首卡顿，不推荐）。
    3. 全频段平坦 +8.9 dB（无 EQ、无压缩）
与用户版逐帧电平平均误差 0.65 dB（前 200 秒拟合）。

用法:
    python src/standard.py 输入.wav -o 输出.wav            # 复刻（峰值可能 >0 dBFS）
    python src/standard.py 输入.wav -o 输出.wav --clean    # 限幅到 -1.0 dBFS，不削波
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

GATE_THRESHOLD_DB = -46.0
GATE_LOOKAHEAD_MS = 10
GATE_ATTACK_MS = 2.0
GATE_HOLD_MS = 1
GATE_RELEASE_TAU_MS = 40.0
GATE_FLOOR_DB = -120.0
STANDARD_GAIN_DB = 8.9

# ---- 语句段门限（替代逐帧门限，解决句首卡顿）----
SEG_BRIDGE_MS = 200.0      # 字间空隙短于此值不关门：避免句内被切成碎片
SEG_BACK_MS = 120.0        # 起点最多回溯：找吸气与语音之间的能量谷底
SEG_FWD_MS = 150.0         # 终点最多前探：字尾自然衰减到谷底
SEG_VALLEY_TOL_DB = 2.0    # 谷底容差：取最靠近语音一侧的近谷点
SEG_FADE_IN_MS = 12.0      # 余弦淡入（落在谷底的低电平区）
SEG_FADE_OUT_MS = 40.0     # 余弦淡出
SEG_MIN_MS = 40.0          # 更短的孤立段视为杂声（咔哒、碰麦）


def _env_db(x: np.ndarray, sr: int, win_ms: float, hop: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d  # noqa: PLC0415

    p = uniform_filter1d(x.astype(np.float64) ** 2,
                         size=max(1, int(sr * win_ms / 1000)), mode="nearest")[::hop]
    return 10.0 * np.log10(np.maximum(p, 1e-20))


def speech_segments(x: np.ndarray, sr: int,
                    threshold_db: float = GATE_THRESHOLD_DB) -> list[tuple[int, int]]:
    """返回语句段（样本下标），起止点已吸附到能量谷底。"""
    hop = max(1, sr // 1000)                       # 1ms 网格
    key = _env_db(x, sr, 10.0, hop)                # 判开关
    fine = _env_db(x, sr, 5.0, hop)                # 找谷底
    act = key >= threshold_db

    d = np.diff(np.r_[0, act.astype(np.int8), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    segs: list[list[int]] = []
    for s, e in zip(starts, ends):
        if segs and s - segs[-1][1] < SEG_BRIDGE_MS:
            segs[-1][1] = e
        else:
            segs.append([s, e])
    segs = [s for s in segs if s[1] - s[0] >= SEG_MIN_MS]

    out: list[tuple[int, int]] = []
    n = fine.size
    for s, e in segs:
        a = max(0, s - int(SEG_BACK_MS))
        w = fine[a:s + 1]
        if w.size:
            near = np.where(w <= w.min() + SEG_VALLEY_TOL_DB)[0]
            s = a + int(near[-1])                  # 最靠近语音的谷点
        b = min(n, e + int(SEG_FWD_MS))
        w = fine[e:b]
        if w.size:
            near = np.where(w <= w.min() + SEG_VALLEY_TOL_DB)[0]
            e = e + int(near[0])                   # 最靠近语音的谷点
        if out and s * hop - out[-1][1] < SEG_BRIDGE_MS * sr / 1000:
            out[-1] = (out[-1][0], min(x.size, e * hop))   # 吸附后靠得太近：并段，不留碎缝
        else:
            out.append((s * hop, min(x.size, e * hop)))
    return out


def segment_gain(n: int, sr: int, segs: list[tuple[int, int]]) -> np.ndarray:
    """语句段内增益 1，段外 0，两端余弦淡入淡出（淡变落在谷底一侧）。"""
    g = np.zeros(n, dtype=np.float64)
    fi = max(1, int(sr * SEG_FADE_IN_MS / 1000))
    fo = max(1, int(sr * SEG_FADE_OUT_MS / 1000))
    ramp_in = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fi))
    ramp_out = ramp_in[::-1] if fo == fi else 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo))
    for s, e in segs:
        g[s:e] = 1.0
        a = max(0, s - fi)
        g[a:s] = np.maximum(g[a:s], ramp_in[fi - (s - a):])
        b = min(n, e + fo)
        g[e:b] = np.maximum(g[e:b], ramp_out[:b - e])
    return g


def pick_source(x: np.ndarray, source: str = "left") -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float64)
    if source == "left":
        return x[:, 0].astype(np.float64)
    if source == "right":
        return x[:, 1].astype(np.float64)
    return x.mean(axis=1).astype(np.float64)


def gate_gain_db(key: np.ndarray, sr: int,
                 threshold_db: float = GATE_THRESHOLD_DB,
                 lookahead_ms: int = GATE_LOOKAHEAD_MS,
                 attack_ms: float = GATE_ATTACK_MS,
                 hold_ms: int = GATE_HOLD_MS,
                 release_tau_ms: float = GATE_RELEASE_TAU_MS) -> np.ndarray:
    """返回逐样本门增益（dB，0 = 全开，GATE_FLOOR_DB = 静音）。"""
    from scipy.ndimage import uniform_filter1d  # noqa: PLC0415

    hop = max(1, sr // 1000)                     # 1ms 网格
    p = uniform_filter1d(key.astype(np.float64) ** 2,
                         size=max(1, int(sr * 0.010)), mode="nearest")[::hop]
    k_db = 10.0 * np.log10(np.maximum(p, 1e-20))

    # 开关状态（含保持）
    above = k_db >= threshold_db
    state = np.zeros(above.size, dtype=bool)
    h = 0
    for i in range(above.size):
        if above[i]:
            h = hold_ms
            state[i] = True
        elif h > 0:
            h -= 1
            state[i] = True
    # 预读：提前开门，保住句首辅音
    if lookahead_ms > 0:
        ahead = state.copy()
        for d in range(1, lookahead_ms + 1):
            ahead[:-d] |= state[d:]
        state = ahead

    up = -GATE_FLOOR_DB / max(attack_ms, 1e-3)    # dB / ms
    down = 8.686 / max(release_tau_ms, 1e-3)      # 指数释放 = dB 线性下降
    g = np.empty(state.size)
    cur = GATE_FLOOR_DB
    for i in range(state.size):
        if state[i]:
            cur = min(0.0, cur + up)
        else:
            cur = max(GATE_FLOOR_DB, cur - down)
        g[i] = cur
    return np.interp(np.arange(key.size), np.arange(g.size) * hop, g)


def process(x: np.ndarray, sr: int, source: str = "left",
            gain_db: float = STANDARD_GAIN_DB, clean: bool = False,
            legacy_gate: bool = False) -> np.ndarray:
    y = pick_source(x, source)
    if legacy_gate:
        g = gate_gain_db(y, sr)
        lin = np.where(g <= GATE_FLOOR_DB + 0.5, 0.0, 10.0 ** ((g + gain_db) / 20.0))
    else:
        lin = segment_gain(y.size, sr, speech_segments(y, sr)) * 10.0 ** (gain_db / 20.0)
    y = y * lin
    if clean:
        import dynamics  # noqa: PLC0415

        y = dynamics.limit(y.astype(np.float32), sr, ceiling_db=-1.0)
    return np.asarray(y, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="按用户修音标准处理音频")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--source", default="left", choices=["left", "right", "mix"])
    p.add_argument("--gain-db", type=float, default=STANDARD_GAIN_DB)
    p.add_argument("--clean", action="store_true", help="限幅到 -1.0 dBFS，不削波")
    p.add_argument("--legacy-gate", action="store_true", help="旧版逐帧门限（会切碎句内）")
    args = p.parse_args(argv)

    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(args.input, always_2d=True)
    y = process(x, sr, source=args.source, gain_db=args.gain_db, clean=args.clean,
                legacy_gate=args.legacy_gate)
    sf.write(args.output, y, sr, subtype="FLOAT")
    print(f"输出 {args.output}  {len(y) / sr:.3f}s  单声道  "
          f"peak {20 * np.log10(max(float(np.max(np.abs(y))), 1e-12)):.2f} dBFS  "
          f"静音 {100 * float(np.mean(y == 0)):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
