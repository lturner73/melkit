"""音频预处理：预加重、分帧、加窗。

这些是几乎所有短时频谱特征（谱图、梅尔谱、MFCC）的公共前置步骤：

1. **预加重**：一阶高通滤波，提升高频、平衡频谱能量；
2. **分帧**：把长信号切成有重叠的短帧，使得每帧内近似平稳；
3. **加窗**：对每帧乘一个窗函数（如汉明窗），减小分帧带来的频谱泄漏。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .exceptions import ParameterError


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
