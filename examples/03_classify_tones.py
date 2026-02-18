"""示例 03：训练一个简单的声音分类器，区分三类合成声音。

三类：低频纯音、和弦、白噪声。用 SoundClassifier 端到端跑通
“特征提取 → 池化 → 分类”，最后在留出集上报准确率。

运行方式：

    python examples/03_classify_tones.py

需要安装分类依赖：

    pip install "melkit[classify]"
"""

from __future__ import annotations

import numpy as np

import melkit
from melkit.classify import SoundClassifier


def build_dataset(sample_rate: int = 16000, per_class: int = 8):
    """构造三类带轻微扰动的合成信号数据集。"""
    rng = np.random.default_rng(2026)
    signals, labels = [], []
    for _ in range(per_class):
        f = 200.0 + rng.uniform(-15, 15)
        signals.append(melkit.sine(f, duration=0.5, sample_rate=sample_rate))
        labels.append("tone")
    for _ in range(per_class):
        base = 220.0 + rng.uniform(-10, 10)
        signals.append(melkit.chord([base, base * 1.5, base * 2], duration=0.5))
        labels.append("chord")
    for i in range(per_class):
        signals.append(melkit.white_noise(duration=0.5, seed=int(i)))
        labels.append("noise")
    return signals, labels


def main() -> None:
    signals, labels = build_dataset()

    # 简单地按奇偶下标切成训练 / 测试两半。
    train_x = signals[0::2]
    train_y = labels[0::2]
    test_x = signals[1::2]
    test_y = labels[1::2]

    clf = SoundClassifier(sample_rate=16000, n_mfcc=13, random_state=0)
    clf.fit(train_x, train_y)

    acc = clf.score(test_x, test_y)
    print(f"测试集准确率：{acc:.2%}")
    preds = clf.predict(test_x[:3])
    print(f"前三个样本预测：{list(preds)}  真实：{test_y[:3]}")


if __name__ == "__main__":
    main()
