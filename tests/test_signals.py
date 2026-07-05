"""合成信号生成器的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit import signals
from melkit.exceptions import ParameterError


def test_sine_length_matches_duration() -> None:
    wave = signals.sine(440.0, duration=0.5, sample_rate=16000)
    assert wave.shape == (8000,)


def test_sine_peak_frequency() -> None:
    sr = 16000
    wave = signals.sine(1000.0, duration=1.0, sample_rate=sr)
    spectrum = np.abs(np.fft.rfft(wave))
    peak_bin = int(np.argmax(spectrum))
    peak_hz = peak_bin * sr / len(wave)
    assert peak_hz == pytest.approx(1000.0, abs=2.0)


def test_white_noise_is_reproducible() -> None:
    a = signals.white_noise(duration=0.1, seed=7)
    b = signals.white_noise(duration=0.1, seed=7)
    np.testing.assert_array_equal(a, b)


def test_chord_amplitude_is_bounded() -> None:
    wave = signals.chord([220.0, 440.0, 660.0], duration=0.2, amplitude=0.9)
    assert np.max(np.abs(wave)) == pytest.approx(0.9, abs=1e-6)


def test_invalid_duration_raises() -> None:
    with pytest.raises(ParameterError):
        signals.sine(440.0, duration=0.0)
