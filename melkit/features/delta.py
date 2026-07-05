"""差分特征（delta / delta-delta）。

在原始特征（如 MFCC）之外，加入其随时间的一阶、二阶差分，可以刻画特征的动态
变化，往往能提升分类效果。这里采用带窗口的回归式差分，是 HTK / 语音识别中的
标准做法：

    delta[t] = sum_{n=1..N} n * (c[t+n] - c[t-n]) / (2 * sum_{n=1..N} n^2)

边界处通过复制端点帧来补齐。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..exceptions import ParameterError


def delta(features: NDArray[np.float64], width: int = 2) -> NDArray[np.float64]:
    """计算特征序列的差分。

    Args:
        features: 形状 ``(num_frames, n_features)`` 的特征矩阵。
        width: 差分窗口半宽 ``N``，必须为正整数。

    Returns:
        与输入同形状的差分矩阵。
    """
    if features.ndim != 2:
        raise ParameterError("delta 只接受二维特征矩阵 (frames, features)")
    if width < 1:
        raise ParameterError("width 必须为正整数")

    # 用端点复制的方式在时间轴两端补齐，避免边界越界。
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(n * n for n in range(1, width + 1))
    out = np.zeros_like(features)
    num_frames = features.shape[0]
    for n in range(1, width + 1):
        # padded 中下标偏移了 width。
        ahead = padded[width + n : width + n + num_frames]
        behind = padded[width - n : width - n + num_frames]
        out += n * (ahead - behind)
    return out / denom


def delta_delta(features: NDArray[np.float64], width: int = 2) -> NDArray[np.float64]:
    """二阶差分：对一阶差分再求一次差分。"""
    return delta(delta(features, width=width), width=width)
