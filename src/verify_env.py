"""环境自检。

用法:
    .\\.venv\\Scripts\\python.exe src\\verify_env.py
    .\\.venv\\Scripts\\python.exe src\\verify_env.py --deep   # 额外做一次真实推理

只做只读检查，不下载任何东西。
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

results: list[tuple[bool, str, str]] = []


def check(name: str, fn) -> None:
    try:
        results.append((True, name, str(fn())))
    except Exception as exc:  # noqa: BLE001
        results.append((False, name, f"{type(exc).__name__}: {exc}"))


# ---------------- 各项检查 ----------------

def _python() -> str:
    return f"{sys.version.split()[0]}  ({sys.executable})"


def _torch() -> str:
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，检查是否装成了 CPU 版 torch")
    prop = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    # fp16 冒烟测试，确认 cuBLAS 真正能跑
    a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    (a @ a).sum().item()
    return (
        f"torch {torch.__version__} | {prop.name} | "
        f"{prop.total_memory / 2**30:.1f}GB | sm_{cap[0]}{cap[1]} | "
        f"CUDA {torch.version.cuda}"
    )


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg 不在 PATH")
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[0]


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe 不在 PATH")
    return exe


def _pkg(module: str, label: str | None = None):
    def _inner() -> str:
        m = importlib.import_module(module)
        ver = getattr(m, "__version__", "?")
        return f"{label or module} {ver}"
    return _inner


def _silero() -> str:
    from silero_vad import load_silero_vad  # noqa: PLC0415

    model = load_silero_vad()
    return f"silero-vad 加载成功 ({type(model).__name__})"


def _paths() -> str:
    for d in (config.MODELS_DIR, config.CACHE_DIR, config.OUTPUT_DIR):
        if not d.exists():
            raise RuntimeError(f"目录缺失: {d}")
    return f"模型/缓存位于 {config.MODELS_DIR}"


def _whisper_model() -> str:
    import asr  # noqa: PLC0415

    path = asr.LOCAL_MODEL_DIR
    required = ("model.bin", "config.json", "tokenizer.json")
    missing = [f for f in required if not (path / f).exists()]
    if missing:
        raise RuntimeError(f"whisper 权重缺失: {missing}（目录 {path}）")
    size = (path / "model.bin").stat().st_size / 2**30
    if size < 2.5:
        raise RuntimeError(f"model.bin 只有 {size:.2f}GB，疑似下载中断")
    return f"large-v3 本地权重 {size:.2f}GB"


def _se_model() -> str:
    nets = importlib.import_module(f"{config.SE_PACKAGE}.networks")
    if not hasattr(nets, config.SE_CLASS):
        raise RuntimeError(f"clearvoice 中找不到 {config.SE_CLASS}")
    return f"clearvoice | {config.SE_CLASS}"


def _deep() -> str:
    """真实跑一遍 faster-whisper，确认 GPU 推理通路完整。"""
    import numpy as np  # noqa: PLC0415
    from faster_whisper import WhisperModel  # noqa: PLC0415

    model = WhisperModel(config.WHISPER_MODEL, device="cuda", compute_type="float16")
    silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)  # 1 秒静音
    segments, _ = model.transcribe(silence, language="zh")
    list(segments)
    return "faster-whisper GPU 推理通路正常"


CHECKS = [
    ("Python", _python),
    ("PyTorch + GPU", _torch),
    ("ffmpeg", _ffmpeg),
    ("ffprobe", _ffprobe),
    ("numpy", _pkg("numpy")),
    ("scipy", _pkg("scipy")),
    ("soundfile", _pkg("soundfile")),
    ("pyloudnorm", _pkg("pyloudnorm")),
    ("librosa", _pkg("librosa")),
    ("faster-whisper", _pkg("faster_whisper")),
    ("silero-vad", _silero),
    ("目录结构", _paths),
    ("whisper 权重", _whisper_model),
    ("ClearerVoice", _se_model),
]


def main() -> int:
    deep = "--deep" in sys.argv
    for name, fn in CHECKS:
        check(name, fn)
    if deep:
        check("GPU 端到端推理", _deep)

    width = max(len(n) for _, n, _ in results)
    failed = 0
    for ok, name, detail in results:
        mark = "OK  " if ok else "FAIL"
        print(f"[{mark}] {name:<{width}}  {detail}")
        failed += 0 if ok else 1

    total = len(results)
    print(f"\n{total - failed}/{total} 通过")
    if failed:
        print("有项目未通过，先处理上面的 FAIL 再继续。")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
