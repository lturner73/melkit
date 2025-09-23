"""基于 matplotlib 的可视化辅助函数。

提供三种入门实验里最常用的图：波形、（对数）梅尔谱、MFCC 热力图。matplotlib
是可选依赖，采用惰性导入——只有真正调用绘图函数时才需要安装。

所有函数都接受一个可选的 ``ax`` 参数；不传则新建一张图，方便直接 ``show()``。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .exceptions import MelkitError
from .features.mel import log_mel_spectrogram
from .features.mfcc import mfcc


def _get_plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise MelkitError(
            "可视化功能需要 matplotlib，请先安装：pip install 'melkit[viz]'"
        ) from exc
    return plt


def plot_waveform(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    ax: Any = None,
) -> Any:
    """画出时域波形。返回所用的 matplotlib Axes。"""
    plt = _get_plt()
    if ax is None:
        _, ax = plt.subplots()
    t = np.arange(len(signal)) / sample_rate
    ax.plot(t, signal, linewidth=0.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("幅度")
    ax.set_title("波形")
    return ax


def plot_mel_spectrogram(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """画出对数梅尔谱热力图。额外参数透传给 :func:`log_mel_spectrogram`。"""
    plt = _get_plt()
    if ax is None:
        _, ax = plt.subplots()
    log_mel = log_mel_spectrogram(signal, sample_rate=sample_rate, **kwargs)
    # 转置成 (梅尔频带, 帧) 便于按“纵轴频率、横轴时间”显示。
    im = ax.imshow(log_mel.T, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("帧")
    ax.set_ylabel("梅尔滤波器")
    ax.set_title("对数梅尔谱")
    ax.figure.colorbar(im, ax=ax, label="log 能量")
    return ax


def plot_mfcc(
    signal: NDArray[np.float64],
    sample_rate: int = 16000,
    n_mfcc: int = 13,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """画出 MFCC 热力图。额外参数透传给 :func:`mfcc`。"""
    plt = _get_plt()
    if ax is None:
        _, ax = plt.subplots()
    coeffs = mfcc(signal, sample_rate=sample_rate, n_mfcc=n_mfcc, **kwargs)
    im = ax.imshow(coeffs.T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xlabel("帧")
    ax.set_ylabel("MFCC 系数")
    ax.set_title("MFCC")
    ax.figure.colorbar(im, ax=ax)
    return ax
