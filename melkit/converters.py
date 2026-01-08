"""频率与梅尔（mel）刻度之间的相互转换。

梅尔刻度用于近似人耳对音高的非线性感知：低频区分辨率高，高频区分辨率低。
这里采用语音领域常用的 HTK 公式：

    mel = 2595 * log10(1 + hz / 700)
    hz  = 700 * (10**(mel / 2595) - 1)

两个函数都支持标量或 numpy 数组输入。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MEL_SCALE = 2595.0
_MEL_BREAK = 700.0


def hz_to_mel(hz: ArrayLike) -> NDArray[np.float64]:
    """把频率（Hz）转换到梅尔刻度。

    Args:
        hz: 频率，单位 Hz，可为标量或数组。

    Returns:
        对应的梅尔值（float64 数组）。
    """
    hz_arr = np.asarray(hz, dtype=np.float64)
    if np.any(hz_arr < 0):
        raise ValueError("频率不能为负")
    return _MEL_SCALE * np.log10(1.0 + hz_arr / _MEL_BREAK)


def mel_to_hz(mel: ArrayLike) -> NDArray[np.float64]:
    """把梅尔值转换回频率（Hz），是 :func:`hz_to_mel` 的逆运算。

    Args:
        mel: 梅尔值，可为标量或数组。

    Returns:
        对应的频率（Hz，float64 数组）。
    """
    mel_arr = np.asarray(mel, dtype=np.float64)
    return _MEL_BREAK * (10.0 ** (mel_arr / _MEL_SCALE) - 1.0)
