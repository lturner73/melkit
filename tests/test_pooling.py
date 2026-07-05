"""特征池化（pooling）的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from melkit.exceptions import ParameterError
from melkit.features.pooling import mean_std_pool


def test_pool_output_length() -> None:
    feats = np.random.default_rng(0).standard_normal((30, 13))
    pooled = mean_std_pool(feats)
    assert pooled.shape == (26,)


def test_pool_values() -> None:
    feats = np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]])
    pooled = mean_std_pool(feats)
    # 均值 [2, 10]，标准差 [~1.633, 0]
    np.testing.assert_allclose(pooled[:2], [2.0, 10.0])
    np.testing.assert_allclose(pooled[3], 0.0, atol=1e-12)


def test_pool_rejects_1d() -> None:
    with pytest.raises(ParameterError):
        mean_std_pool(np.zeros(10))
