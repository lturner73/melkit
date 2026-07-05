"""示例 01：从一段合成音频提取 MFCC 并打印形状。

运行方式：

    python examples/01_extract_mfcc.py

这个例子完全离线：用内置的合成信号，不需要任何音频文件。
"""

from __future__ import annotations

import numpy as np

import melkit


def main() -> None:
    sample_rate = 16000

    # 生成一段 A3(220Hz) + A4(440Hz) 的“和弦”，时长 1 秒。
    signal = melkit.chord([220.0, 440.0], duration=1.0, sample_rate=sample_rate)

    mfccs = melkit.mfcc(signal, sample_rate=sample_rate, n_mfcc=13)
    print(f"信号长度：{len(signal)} 采样点")
    print(f"MFCC 形状：{mfccs.shape}  (帧数, 系数)")
    print(f"前 3 帧、前 5 维系数：\n{np.round(mfccs[:3, :5], 3)}")

    # 也可以顺手拿到梅尔谱看看维度。
    mel = melkit.mel_spectrogram(signal, sample_rate=sample_rate, n_filters=40)
    print(f"梅尔谱形状：{mel.shape}  (帧数, 梅尔滤波器数)")


if __name__ == "__main__":
    main()
