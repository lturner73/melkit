"""梅尔谱（mel-spectrogram）与对数梅尔谱。

梅尔谱 = 功率谱经过梅尔滤波器组“压缩”后的能量分布。它比原始功率谱更贴近人耳
感知，也是 MFCC 的中间产物。取对数后得到的对数梅尔谱（log-mel）本身就是很常用
的深度学习输入特征。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..filterbank import mel_filterbank
from ..preprocessing import WindowType
from ..spectral import power_spectrum

# log(0) 会得到 -inf，用一个极小值兜底，保证数值稳定。
_EPS = np.finfo(np.float64).eps


def mel_spectrogram(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    n_filters: int = 40,
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    window: WindowType = "hamming",
    pre_emph: float = 0.97,
) -> NDArray[np.float64]:
    """计算梅尔谱，形状 ``(num_frames, n_filters)``。

    Args:
        signal: 一维输入波形。
        sample_rate: 采样率，单位 Hz。
        n_filters: 梅尔滤波器个数。
        frame_length: 每帧长度（样本数）。
        hop_length: 帧移（样本数）。
        n_fft: FFT 点数。
        window: 窗类型。
        pre_emph: 预加重系数。
    """
    pspec = power_spectrum(
        signal,
        frame_length=frame_length,
        hop_length=hop_length,
        n_fft=n_fft,
        window=window,
        pre_emph=pre_emph,
    )
    fbank = mel_filterbank(n_filters, n_fft, sample_rate)
    # (frames, bins) @ (bins, filters) -> (frames, filters)
    return pspec @ fbank.T


def log_mel_spectrogram(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    n_filters: int = 40,
    **kwargs: object,
) -> NDArray[np.float64]:
    """对数梅尔谱：对 :func:`mel_spectrogram` 的结果取自然对数。

    额外的关键字参数会原样透传给 :func:`mel_spectrogram`。
    """
    mel = mel_spectrogram(signal, sample_rate=sample_rate, n_filters=n_filters, **kwargs)  # type: ignore[arg-type]
    return np.log(np.maximum(mel, _EPS))
