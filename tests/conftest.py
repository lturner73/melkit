"""共享的 pytest fixture。"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_rate() -> int:
    """课程实验中常用的采样率。"""
    return 16000


@pytest.fixture
def sine_wave(sample_rate: int) -> np.ndarray:
    """一段 0.5 秒、440 Hz 的正弦波，用作确定性测试信号。"""
    duration = 0.5
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return 0.8 * np.sin(2 * np.pi * 440.0 * t)
