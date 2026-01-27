"""三角形梅尔滤波器组的构造。

梅尔滤波器组是一组在梅尔刻度上等间隔排布的三角形带通滤波器。它把线性频率轴上
的功率谱“压缩”到若干个感知上更均匀的频带，是梅尔谱与 MFCC 的核心部件。

构造步骤：

1. 在梅尔刻度上取 ``n_filters + 2`` 个等间隔的点；
2. 换算回 Hz，再映射到 FFT 频点下标；
3. 相邻三点确定一个三角形（左端、中心、右端）。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .converters import hz_to_mel, mel_to_hz
from .exceptions import ParameterError


def mel_filterbank(
    n_filters: int,
    n_fft: int,
    sample_rate: int,
    low_freq: float = 0.0,
    high_freq: float | None = None,
) -> NDArray[np.float64]:
    """构造梅尔三角滤波器组矩阵。

    Args:
        n_filters: 滤波器个数。
        n_fft: FFT 点数（决定频点数 ``n_fft // 2 + 1``）。
        sample_rate: 采样率，单位 Hz。
        low_freq: 最低频率，单位 Hz。
        high_freq: 最高频率，默认取奈奎斯特频率 ``sample_rate / 2``。

    Returns:
        形状 ``(n_filters, n_fft // 2 + 1)`` 的滤波器组矩阵。
    """
    if n_filters <= 0:
        raise ParameterError("n_filters 必须为正整数")
    if high_freq is None:
        high_freq = sample_rate / 2.0
    if high_freq > sample_rate / 2.0:
        raise ParameterError("high_freq 不能超过奈奎斯特频率 sample_rate / 2")
    if not 0.0 <= low_freq < high_freq:
        raise ParameterError("需满足 0 <= low_freq < high_freq")

    n_bins = n_fft // 2 + 1

    # 在梅尔刻度上等间隔取点，再换算回 Hz。
    low_mel = float(hz_to_mel(low_freq))
    high_mel = float(hz_to_mel(high_freq))
    mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_points = mel_to_hz(mel_points)

    # 每个频点下标（FFT bin）对应的实际频率。
    bin_freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)

    # 相邻三点 (left, center, right) 确定一个三角形。用广播一次性算出所有滤波器：
    # 左边沿线性上升、右边沿线性下降，再取二者较小值并裁剪到非负。
    left = hz_points[:-2, None]
    center = hz_points[1:-1, None]
    right = hz_points[2:, None]
    freqs = bin_freqs[None, :]

    rising = (freqs - left) / (center - left)
    falling = (right - freqs) / (right - center)
    fbank = np.clip(np.minimum(rising, falling), 0.0, None)
    return fbank
