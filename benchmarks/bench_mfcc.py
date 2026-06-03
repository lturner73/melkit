"""一个非常简单的 MFCC 微基准。

不是严谨的性能测试，只是给出“提取一段几秒音频的 MFCC 大概要多久”的直观印象。

运行方式：

    python benchmarks/bench_mfcc.py
"""

from __future__ import annotations

import time

import melkit


def bench(duration: float = 5.0, sample_rate: int = 16000, repeats: int = 20) -> None:
    signal = melkit.chirp(100.0, 7000.0, duration=duration, sample_rate=sample_rate)

    # 预热一次（触发可能的缓存 / JIT 之类）。
    melkit.mfcc(signal, sample_rate=sample_rate)

    start = time.perf_counter()
    for _ in range(repeats):
        melkit.mfcc(signal, sample_rate=sample_rate, n_mfcc=13)
    elapsed = time.perf_counter() - start

    per_call_ms = elapsed / repeats * 1000
    audio_sec = duration
    print(f"音频时长：{audio_sec:.1f}s，采样率：{sample_rate} Hz")
    print(f"每次 MFCC 提取平均耗时：{per_call_ms:.2f} ms（{repeats} 次平均）")
    print(f"实时率(RTF)：约 {per_call_ms / 1000 / audio_sec:.4f}")


if __name__ == "__main__":
    bench()
