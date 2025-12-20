"""把逐帧特征汇总成整段音频的定长特征向量。

分类器（如 SVM、随机森林）通常需要每个样本一个定长向量，而特征提取得到的是
``(num_frames, n_features)`` 的变长序列。最简单也最常用的做法就是沿时间轴做
统计汇总（pooling）：拼接均值和标准差，得到 ``2 * n_features`` 维的向量。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..exceptions import ParameterError


def mean_std_pool(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """沿时间轴计算均值与标准差并拼接。

    Args:
        features: 形状 ``(num_frames, n_features)`` 的特征矩阵。

    Returns:
        形状 ``(2 * n_features,)`` 的一维向量：前半为均值，后半为标准差。
    """
    if features.ndim != 2:
        raise ParameterError("mean_std_pool 只接受二维特征矩阵")
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    return np.concatenate([mean, std])
