"""梅尔频率倒谱系数（MFCC）。

MFCC 是语音 / 音频领域最经典的特征之一。它在对数梅尔谱的基础上再做一次
离散余弦变换（DCT-II），把高度相关的梅尔频带能量“去相关”，压缩成少量系数：

    信号 → 功率谱 → 梅尔谱 → 取对数 → DCT-II → 取前 n_mfcc 维

第 0 维（C0）大致代表整帧的对数能量，实际使用中有时会丢弃。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.fftpack import dct

from ..preprocessing import WindowType
from .mel import log_mel_spectrogram


def _lifter(cepstra: NDArray[np.float64], lifter: int) -> NDArray[np.float64]:
    """对倒谱系数做正弦提升（sinusoidal liftering）。

    经典的 HTK 提升器会放大高阶系数，一定程度上抵消它们数值偏小的问题：

        w[n] = 1 + (L / 2) * sin(pi * n / L)
    """
    if lifter <= 0:
        return cepstra
    n = np.arange(cepstra.shape[1])
    weights = 1.0 + (lifter / 2.0) * np.sin(np.pi * n / lifter)
    return cepstra * weights


def mfcc(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    n_mfcc: int = 13,
    n_filters: int = 40,
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    window: WindowType = "hamming",
    pre_emph: float = 0.97,
    lifter: int = 0,
) -> NDArray[np.float64]:
    """提取 MFCC，返回形状 ``(num_frames, n_mfcc)``。

    Args:
        signal: 一维输入波形。
        sample_rate: 采样率，单位 Hz。
        n_mfcc: 保留的倒谱系数个数。
        n_filters: 梅尔滤波器个数（应不小于 ``n_mfcc``）。
        frame_length: 每帧长度（样本数）。
        hop_length: 帧移（样本数）。
        n_fft: FFT 点数。
        window: 窗类型。
        pre_emph: 预加重系数。
        lifter: 倒谱提升系数，``0`` 表示不做提升。
    """
    log_mel = log_mel_spectrogram(
        signal,
        sample_rate=sample_rate,
        n_filters=n_filters,
        frame_length=frame_length,
        hop_length=hop_length,
        n_fft=n_fft,
        window=window,
        pre_emph=pre_emph,
    )
    # 对每一帧（axis=1，即梅尔维度）做正交归一化的 DCT-II，再取前 n_mfcc 维。
    cepstra: NDArray[np.float64] = dct(log_mel, type=2, axis=1, norm="ortho")
    cepstra = cepstra[:, :n_mfcc]
    return _lifter(cepstra, lifter)
