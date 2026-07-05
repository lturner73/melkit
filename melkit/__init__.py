"""melkit —— 声音特征与分类入门工具包。

一个面向本科入门学习与课程实验的纯 Python 音频工具包，
用 numpy / scipy 从零实现常见的音频特征（MFCC、梅尔谱等），
并提供简单的声音分类与可视化封装。

常用入口都在包顶层直接可用，例如::

    import melkit
    sig = melkit.sine(440.0, duration=1.0, sample_rate=16000)
    coeffs = melkit.mfcc(sig, sample_rate=16000, n_mfcc=13)
"""

from __future__ import annotations

from .converters import hz_to_mel, mel_to_hz
from .features.delta import delta, delta_delta
from .features.mel import log_mel_spectrogram, mel_spectrogram
from .features.mfcc import mfcc
from .features.pooling import mean_std_pool
from .filterbank import mel_filterbank
from .preprocessing import frame_signal, get_window, pre_emphasis
from .signals import chirp, chord, sine, white_noise
from .spectral import power_spectrum, stft

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "hz_to_mel",
    "mel_to_hz",
    "pre_emphasis",
    "get_window",
    "frame_signal",
    "stft",
    "power_spectrum",
    "mel_filterbank",
    "mel_spectrogram",
    "log_mel_spectrogram",
    "mfcc",
    "delta",
    "delta_delta",
    "mean_std_pool",
    "sine",
    "chord",
    "chirp",
    "white_noise",
]
