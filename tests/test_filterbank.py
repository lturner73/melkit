"""梅尔滤波器组的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit.exceptions import ParameterError
from melkit.filterbank import mel_filterbank


def test_filterbank_shape() -> None:
    fb = mel_filterbank(n_filters=26, n_fft=512, sample_rate=16000)
    assert fb.shape == (26, 512 // 2 + 1)


def test_filterbank_is_nonnegative() -> None:
    fb = mel_filterbank(n_filters=40, n_fft=512, sample_rate=16000)
    assert np.all(fb >= 0.0)


def test_each_filter_has_energy() -> None:
    # 正常参数下，每个三角滤波器都应至少覆盖一个频点。
    fb = mel_filterbank(n_filters=20, n_fft=512, sample_rate=16000)
    assert np.all(fb.sum(axis=1) > 0)


def test_triangle_peak_close_to_one() -> None:
    fb = mel_filterbank(n_filters=10, n_fft=1024, sample_rate=16000)
    # 每个三角形顶点应接近 1（受频点离散化影响略小）。
    assert np.all(fb.max(axis=1) > 0.5)


def test_invalid_frequency_range() -> None:
    with pytest.raises(ParameterError):
        mel_filterbank(n_filters=10, n_fft=512, sample_rate=16000, low_freq=9000)
