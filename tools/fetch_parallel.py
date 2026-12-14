"""多线程分块下载器（带断点续传与单流回退）。

用途：国内单连接下载 pytorch / 模型权重速度只有 ~0.9MB/s，
      分块并发可提升到 3MB/s 以上。
      部分源（如 GitHub 归档）不返回 Content-Length，自动退回单流下载。

用法:
    python tools/fetch_parallel.py <url> <输出文件> [线程数]
"""

from __future__ import annotations

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RETRIES = 12


def remote_size(url: str) -> int | None:
    """返回远端文件大小；源不支持时返回 None。"""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length")
        if cl is None:
            return None
        size = int(cl)
        # GitHub 归档走 Transfer-Encoding: chunked 时可能给出 0
        return size if size > 0 else None


def fetch_range(url: str, start: int, end: int, part: Path) -> int:
    """下载 [start, end] 闭区间到 part，已存在的字节视为续传。"""
    want = end - start + 1
    for attempt in range(RETRIES):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return have
        begin = start + have
        req = urllib.request.Request(url, headers={"Range": f"bytes={begin}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("ab") as fh:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    fh.write(buf)
        except Exception as exc:  # noqa: BLE001
            print(f"  重试 {attempt + 1}/{RETRIES} @ {begin}: {exc}", flush=True)
            continue
        if part.stat().st_size >= want:
            return want
    raise RuntimeError(f"分块下载失败: {start}-{end}")


def fetch_stream(url: str, out: Path) -> int:
    """单流下载，用于不支持 Range / 无 Content-Length 的源。"""
    for attempt in range(RETRIES):
        have = out.stat().st_size if out.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = "ab" if have else "wb"
                with out.open(mode) as fh:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        fh.write(buf)
            return out.stat().st_size
        except Exception as exc:  # noqa: BLE001
            print(f"  重试 {attempt + 1}/{RETRIES}: {exc}", flush=True)
            # Range 不被支持时清空重来，避免文件错位
            if out.exists() and "Range" in str(exc):
                out.unlink()
    raise RuntimeError("单流下载失败")


def main() -> int:
    if len(sys.argv) < 3:
        print("用法: fetch_parallel.py <url> <out> [threads]")
        return 2
    url, out = sys.argv[1], Path(sys.argv[2])
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    out.parent.mkdir(parents=True, exist_ok=True)

    total = remote_size(url)
    if total is None:
        print(f"源不支持分块，改用单流下载: {out.name}", flush=True)
        got = fetch_stream(url, out)
        print(f"完成 {got / 2**20:.1f} MB", flush=True)
        return 0

    if out.exists() and out.stat().st_size == total:
        print(f"已存在且完整: {out} ({total / 2**20:.1f} MB)")
        return 0

    print(f"目标 {out.name}  {total / 2**20:.1f} MB  {threads} 线程", flush=True)
    step = total // threads + 1
    parts = []
    for i in range(threads):
        start = i * step
        end = min(total - 1, start + step - 1)
        if start > end:
            break
        parts.append((start, end, out.with_suffix(out.suffix + f".part{i}")))

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(fetch_range, url, s, e, p) for s, e, p in parts]
        for fut in futures:
            fut.result()

    with out.open("wb") as dst:
        for _, _, p in parts:
            with p.open("rb") as src:
                while True:
                    buf = src.read(1 << 22)
                    if not buf:
                        break
                    dst.write(buf)
            p.unlink()

    got = out.stat().st_size
    print(f"完成 {got / 2**20:.1f} MB", flush=True)
    return 0 if got == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
