"""差分特征的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit.exceptions import ParameterError
from melkit.features.delta import delta, delta_delta


def test_delta_shape_matches_input() -> None:
    feats = np.random.default_rng(0).standard_normal((20, 13))
    d = delta(feats)
    assert d.shape == feats.shape


def test_delta_of_constant_is_zero() -> None:
    feats = np.ones((15, 5))
    d = delta(feats)
    np.testing.assert_allclose(d, 0.0, atol=1e-12)


def test_delta_of_linear_ramp_is_constant() -> None:
    # 线性上升序列的一阶差分应为常数（除边界外）。
    ramp = np.arange(30, dtype=float)[:, None]
    d = delta(ramp, width=2)
    np.testing.assert_allclose(d[5:-5, 0], 1.0, atol=1e-9)


def test_delta_delta_shape() -> None:
    feats = np.random.default_rng(1).standard_normal((10, 8))
    dd = delta_delta(feats)
    assert dd.shape == feats.shape


def test_delta_rejects_1d() -> None:
    with pytest.raises(ParameterError):
        delta(np.zeros(10))
