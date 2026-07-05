"""频率 / 梅尔刻度转换的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit.converters import hz_to_mel, mel_to_hz


def test_zero_hz_is_zero_mel() -> None:
    assert hz_to_mel(0.0) == pytest.approx(0.0)


def test_round_trip_scalar() -> None:
    hz = 1000.0
    assert mel_to_hz(hz_to_mel(hz)) == pytest.approx(hz)


def test_round_trip_array() -> None:
    hz = np.array([100.0, 440.0, 1000.0, 8000.0])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(hz)), hz)


def test_monotonic_increasing() -> None:
    hz = np.linspace(0, 8000, 50)
    mels = hz_to_mel(hz)
    assert np.all(np.diff(mels) > 0)
