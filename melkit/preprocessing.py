"""音频预处理：预加重、分帧、加窗。

这些是几乎所有短时频谱特征（谱图、梅尔谱、MFCC）的公共前置步骤：

1. **预加重**：一阶高通滤波，提升高频、平衡频谱能量；
2. **分帧**：把长信号切成有重叠的短帧，使得每帧内近似平稳；
3. **加窗**：对每帧乘一个窗函数（如汉明窗），减小分帧带来的频谱泄漏。
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .exceptions import ParameterError

WindowType = Literal["hamming", "hanning", "blackman", "rect"]


def pre_emphasis(signal: NDArray[np.float64], coeff: float = 0.97) -> NDArray[np.float64]:
    """对信号做一阶预加重：``y[n] = x[n] - coeff * x[n-1]``。

    Args:
        signal: 一维输入波形。
        coeff: 预加重系数，通常取 0.95~0.97；取 0 表示不做预加重。

    Returns:
        与输入等长的预加重信号。
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ParameterError("pre_emphasis 只接受一维信号")
    if not 0.0 <= coeff < 1.0:
        raise ParameterError("coeff 应在 [0, 1) 区间内")
    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    emphasized[1:] = signal[1:] - coeff * signal[:-1]
    return emphasized


def get_window(window: WindowType, length: int) -> NDArray[np.float64]:
    """返回指定类型、指定长度的窗函数。

    Args:
        window: 窗类型，支持 ``"hamming"`` / ``"hanning"`` / ``"blackman"`` /
            ``"rect"``（矩形窗，即不加窗）。
        length: 窗长（样本数）。

    Returns:
        长度为 ``length`` 的一维窗数组。
    """
    if length <= 0:
        raise ParameterError("窗长必须为正整数")
    if window == "hamming":
        return np.hamming(length)
    if window == "hanning":
        return np.hanning(length)
    if window == "blackman":
        return np.blackman(length)
    if window == "rect":
        return np.ones(length, dtype=np.float64)
    raise ParameterError(f"未知的窗类型：{window!r}")


def frame_signal(
    signal: NDArray[np.float64],
    frame_length: int,
    hop_length: int,
) -> NDArray[np.float64]:
    """把一维信号切成有重叠的短帧。

    末尾不足一帧的采样点会被丢弃（不做补零），这样输出的每一帧都是完整的。

    这里用 numpy 的 stride 技巧（:func:`numpy.lib.stride_tricks.as_strided`）
    构造一个“重叠视图”，避免真正复制数据；随后 ``.copy()`` 一份返回，防止
    后续加窗等原地操作破坏原始信号。

    Args:
        signal: 一维输入波形。
        frame_length: 每帧长度（样本数）。
        hop_length: 相邻帧起点的间隔（样本数）。

    Returns:
        形状为 ``(num_frames, frame_length)`` 的二维数组。
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ParameterError("frame_signal 只接受一维信号")
    if frame_length <= 0 or hop_length <= 0:
        raise ParameterError("frame_length 与 hop_length 都必须为正整数")
    if frame_length > signal.size:
        raise ParameterError("frame_length 不能超过信号长度")

    num_frames = 1 + (signal.size - frame_length) // hop_length
    stride = signal.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        signal,
        shape=(num_frames, frame_length),
        strides=(hop_length * stride, stride),
    )
    return frames.copy()
