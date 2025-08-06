"""SoundClassifier 的测试。

用两类合成信号（低频正弦 vs 白噪声）验证分类器能学到区分。
scikit-learn 未安装时自动跳过。
"""

from __future__ import annotations

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from melkit.classify import SoundClassifier  # noqa: E402
from melkit.signals import sine, white_noise  # noqa: E402


def _make_dataset(sr: int = 16000):
    signals = []
    labels = []
    rng = np.random.default_rng(0)
    for i in range(6):
        # 略微扰动频率，制造类内差异。
        freq = 220.0 + rng.uniform(-10, 10)
        signals.append(sine(freq, duration=0.4, sample_rate=sr))
        labels.append("tone")
    for i in range(6):
        signals.append(white_noise(duration=0.4, sample_rate=sr, seed=100 + i))
        labels.append("noise")
    return signals, labels


def test_classifier_learns_two_classes() -> None:
    signals, labels = _make_dataset()
    clf = SoundClassifier(sample_rate=16000, n_mfcc=13, random_state=0)
    clf.fit(signals, labels)
    # 在训练集上应能完美区分这两类差异明显的信号。
    assert clf.score(signals, labels) == pytest.approx(1.0)


def test_predict_returns_known_labels() -> None:
    signals, labels = _make_dataset()
    clf = SoundClassifier(random_state=0).fit(signals, labels)
    preds = clf.predict([sine(220.0, duration=0.4), white_noise(duration=0.4, seed=7)])
    assert set(preds).issubset({"tone", "noise"})


def test_embed_length() -> None:
    clf = SoundClassifier(n_mfcc=13, use_delta=True)
    vec = clf.embed(sine(440.0, duration=0.3))
    # (13 + 13) 维特征，池化后 ×2 = 52
    assert vec.shape == (52,)
