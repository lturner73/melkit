"""合成音频信号生成器。

课程实验里经常需要“可控、可复现”的测试信号，而不是每次都去找真实录音。
这里提供几种最常用的合成信号：正弦音、多音叠加的和弦、白噪声，以及带频率
渐变的啁啾（chirp）信号。它们都返回单声道的一维 float64 波形，取值大致在
[-1, 1] 之间。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .exceptions import ParameterError


def _time_axis(duration: float, sample_rate: int) -> NDArray[np.float64]:
    if duration <= 0:
        raise ParameterError("duration 必须为正数")
    if sample_rate <= 0:
        raise ParameterError("sample_rate 必须为正数")
    n = int(round(duration * sample_rate))
    return np.linspace(0.0, duration, n, endpoint=False)


def sine(
    freq: float,
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.8,
) -> NDArray[np.float64]:
    """生成单频正弦音。

    Args:
        freq: 频率，单位 Hz。
        duration: 时长，单位秒。
        sample_rate: 采样率，单位 Hz。
        amplitude: 峰值幅度。

    Returns:
        一维波形数组。
    """
    t = _time_axis(duration, sample_rate)
    return amplitude * np.sin(2 * np.pi * freq * t)


def chord(
    freqs: Sequence[float],
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.8,
) -> NDArray[np.float64]:
    """把多个正弦音等幅叠加成“和弦”，并归一化到给定幅度。"""
    if len(freqs) == 0:
        raise ParameterError("freqs 不能为空")
    t = _time_axis(duration, sample_rate)
    wave = np.zeros_like(t)
    for f in freqs:
        wave += np.sin(2 * np.pi * f * t)
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak * amplitude
    return wave


def white_noise(
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.3,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """生成均匀分布的白噪声，可通过 ``seed`` 复现。"""
    n = len(_time_axis(duration, sample_rate))
    rng = np.random.default_rng(seed)
    return amplitude * rng.uniform(-1.0, 1.0, size=n)


def chirp(
    f0: float,
    f1: float,
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.8,
) -> NDArray[np.float64]:
    """频率从 ``f0`` 线性扫到 ``f1`` 的啁啾信号，常用于观察时频图。"""
    t = _time_axis(duration, sample_rate)
    # 线性调频：瞬时频率随时间线性变化，相位是其积分。
    k = (f1 - f0) / duration
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return amplitude * np.sin(phase)
