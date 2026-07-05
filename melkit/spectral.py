"""短时傅里叶变换（STFT）与功率谱。

把预处理得到的每一帧做实数 FFT（:func:`numpy.fft.rfft`），得到随时间变化的
频谱，是谱图、梅尔谱、MFCC 的共同起点。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .exceptions import ParameterError
from .preprocessing import WindowType, frame_signal, get_window, pre_emphasis


def stft(
    signal: NDArray[np.float64],
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int | None = None,
    window: WindowType = "hamming",
    pre_emph: float = 0.97,
) -> NDArray[np.complex128]:
    """计算信号的短时傅里叶变换。

    完整流程：可选预加重 → 分帧 → 加窗 → 逐帧 rfft。

    Args:
        signal: 一维输入波形。
        frame_length: 每帧长度（样本数）。
        hop_length: 帧移（样本数）。
        n_fft: FFT 点数，默认等于 ``frame_length``；若大于帧长则自动补零。
        window: 窗类型，见 :func:`melkit.preprocessing.get_window`。
        pre_emph: 预加重系数，取 0 表示跳过预加重。

    Returns:
        复数谱矩阵，形状 ``(num_frames, n_fft // 2 + 1)``。
    """
    signal = np.asarray(signal, dtype=np.float64)
    if n_fft is None:
        n_fft = frame_length
    if n_fft < frame_length:
        raise ParameterError("n_fft 不能小于 frame_length")

    if pre_emph > 0:
        signal = pre_emphasis(signal, coeff=pre_emph)

    frames = frame_signal(signal, frame_length, hop_length)
    frames = frames * get_window(window, frame_length)
    return np.fft.rfft(frames, n=n_fft, axis=1)


def power_spectrum(
    signal: NDArray[np.float64],
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int | None = None,
    window: WindowType = "hamming",
    pre_emph: float = 0.97,
) -> NDArray[np.float64]:
    """计算功率谱：``|STFT|**2 / n_fft``。

    参数含义与 :func:`stft` 完全一致，返回实数功率谱，
    形状 ``(num_frames, n_fft // 2 + 1)``。
    """
    if n_fft is None:
        n_fft = frame_length
    spec = stft(
        signal,
        frame_length=frame_length,
        hop_length=hop_length,
        n_fft=n_fft,
        window=window,
        pre_emph=pre_emph,
    )
    # 直接用 X * conj(X) 取实部得到 |X|^2，省去 np.abs 里隐含的开方。
    return (spec * np.conj(spec)).real / n_fft
