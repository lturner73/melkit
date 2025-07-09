"""WAV 文件读写。

基于 :mod:`scipy.io.wavfile`，把整数 PCM 与浮点波形做统一约定：

* 读入时把 16/32 位整型样本归一化到 ``[-1, 1]`` 的 float64；
* 多声道会自动取平均转成单声道，方便后续特征提取；
* 写出时把 ``[-1, 1]`` 的浮点波形转回 16 位 PCM。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile

from .exceptions import AudioShapeError

_INT16_MAX = 32767.0


def read_wav(path: str) -> tuple[int, NDArray[np.float64]]:
    """读取 WAV 文件，返回 ``(sample_rate, signal)``。

    ``signal`` 为归一化到 ``[-1, 1]`` 的单声道 float64 波形。
    """
    sample_rate, data = wavfile.read(path)
    data = np.asarray(data)

    # 整型 PCM 归一化到 [-1, 1]。
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        signal = data.astype(np.float64) / max_val
    else:
        signal = data.astype(np.float64)

    # 多声道取平均转单声道。
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    elif signal.ndim != 1:
        raise AudioShapeError(f"不支持的音频维度：{signal.ndim}")

    return sample_rate, signal


def write_wav(path: str, sample_rate: int, signal: NDArray[np.float64]) -> None:
    """把 ``[-1, 1]`` 的单声道浮点波形写成 16 位 PCM 的 WAV 文件。"""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise AudioShapeError("write_wav 只接受单声道一维波形")
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * _INT16_MAX).astype(np.int16)
    wavfile.write(path, sample_rate, pcm)
