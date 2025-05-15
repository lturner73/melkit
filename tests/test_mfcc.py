"""MFCC 的测试。"""

from __future__ import annotations

import numpy as np

from melkit.features.mfcc import mfcc
from melkit.signals import sine


def test_mfcc_shape() -> None:
    sig = sine(440.0, duration=1.0, sample_rate=16000)
    coeffs = mfcc(sig, sample_rate=16000, n_mfcc=13)
    assert coeffs.shape[1] == 13
    assert coeffs.shape[0] > 0


def test_mfcc_is_deterministic() -> None:
    sig = sine(440.0, duration=0.5)
    a = mfcc(sig)
    b = mfcc(sig)
    np.testing.assert_array_equal(a, b)


def test_mfcc_all_finite() -> None:
    sig = sine(1000.0, duration=0.5)
    coeffs = mfcc(sig, n_mfcc=20)
    assert np.all(np.isfinite(coeffs))


def test_lifter_changes_higher_coeffs() -> None:
    sig = sine(440.0, duration=0.5)
    plain = mfcc(sig, n_mfcc=13, lifter=0)
    lifted = mfcc(sig, n_mfcc=13, lifter=22)
    # 第 0 维的提升权重为 1，应保持不变；高阶维度则被放大。
    np.testing.assert_allclose(plain[:, 0], lifted[:, 0])
    assert not np.allclose(plain[:, 5], lifted[:, 5])
