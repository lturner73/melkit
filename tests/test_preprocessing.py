"""预处理模块（预加重 / 加窗 / 分帧）的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit.exceptions import ParameterError
from melkit.preprocessing import frame_signal, get_window, pre_emphasis


def test_pre_emphasis_first_sample_unchanged() -> None:
    sig = np.array([1.0, 2.0, 3.0, 4.0])
    out = pre_emphasis(sig, coeff=0.97)
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(2.0 - 0.97 * 1.0)


def test_pre_emphasis_rejects_bad_coeff() -> None:
    with pytest.raises(ParameterError):
        pre_emphasis(np.zeros(4), coeff=1.5)


def test_get_window_length_and_symmetry() -> None:
    w = get_window("hamming", 16)
    assert w.shape == (16,)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)


def test_get_window_unknown_type() -> None:
    with pytest.raises(ParameterError):
        get_window("triangle", 8)  # type: ignore[arg-type]


def test_frame_signal_shape() -> None:
    sig = np.arange(100, dtype=float)
    frames = frame_signal(sig, frame_length=20, hop_length=10)
    # (100 - 20) // 10 + 1 == 9
    assert frames.shape == (9, 20)


def test_frame_signal_content() -> None:
    sig = np.arange(10, dtype=float)
    frames = frame_signal(sig, frame_length=4, hop_length=2)
    np.testing.assert_array_equal(frames[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(frames[1], [2, 3, 4, 5])


def test_frame_longer_than_signal_raises() -> None:
    with pytest.raises(ParameterError):
        frame_signal(np.zeros(5), frame_length=10, hop_length=2)
