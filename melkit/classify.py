"""简单的声音分类器。

把「特征提取 + 池化 + scikit-learn 分类器」打包成一个易用的对象，让入门用户
可以直接用一段段波形来训练和预测，而不必手动拼接整条流水线。

默认流水线：每段音频 → MFCC（含一阶差分）→ 均值/标准差池化 → 标准化 →
随机森林分类器。scikit-learn 是可选依赖，未安装时会给出友好的提示。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .exceptions import MelkitError
from .features.delta import delta
from .features.mfcc import mfcc
from .features.pooling import mean_std_pool


def _require_sklearn() -> Any:
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise MelkitError(
            "SoundClassifier 需要 scikit-learn，请先安装：pip install 'melkit[classify]'"
        ) from exc
    return sklearn


class SoundClassifier:
    """基于 MFCC 特征的轻量声音分类器。

    Args:
        sample_rate: 训练与预测时假定的采样率。
        n_mfcc: MFCC 系数个数。
        use_delta: 是否在特征中拼接一阶差分。
        random_state: 随机种子，保证结果可复现。
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 13,
        use_delta: bool = True,
        random_state: int | None = 0,
    ) -> None:
        _require_sklearn()
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.use_delta = use_delta
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=100, random_state=random_state)),
            ]
        )
        self._fitted = False

    def embed(self, signal: NDArray[np.float64]) -> NDArray[np.float64]:
        """把一段波形转换成定长特征向量。"""
        coeffs = mfcc(signal, sample_rate=self.sample_rate, n_mfcc=self.n_mfcc)
        if self.use_delta:
            coeffs = np.concatenate([coeffs, delta(coeffs)], axis=1)
        return mean_std_pool(coeffs)

    def _build_matrix(self, signals: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
        if len(signals) == 0:
            raise MelkitError("训练/预测样本不能为空")
        return np.vstack([self.embed(s) for s in signals])

    def fit(self, signals: Sequence[NDArray[np.float64]], labels: Sequence[Any]) -> SoundClassifier:
        """用若干段波形及其标签训练分类器。"""
        if len(signals) != len(labels):
            raise MelkitError("signals 与 labels 数量不一致")
        features = self._build_matrix(signals)
        self._pipeline.fit(features, list(labels))
        self._fitted = True
        return self

    def predict(self, signals: Sequence[NDArray[np.float64]]) -> NDArray[Any]:
        """预测每段波形的类别标签。"""
        if not self._fitted:
            raise MelkitError("分类器尚未训练，请先调用 fit()")
        features = self._build_matrix(signals)
        return self._pipeline.predict(features)

    def score(self, signals: Sequence[NDArray[np.float64]], labels: Sequence[Any]) -> float:
        """返回在给定样本上的准确率。"""
        if not self._fitted:
            raise MelkitError("分类器尚未训练，请先调用 fit()")
        features = self._build_matrix(signals)
        return float(self._pipeline.score(features, list(labels)))
