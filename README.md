# melkit

[![CI](https://github.com/lturner73/melkit/actions/workflows/ci.yml/badge.svg)](https://github.com/lturner73/melkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**声音特征与分类入门工具包。**

用纯 Python（numpy / scipy）从零实现常见的音频特征——MFCC、梅尔谱、
差分——并配套简单的声音分类与可视化。面向**本科入门学习与课程实验**，
不需要任何外部数据集，离线即可运行。

> 这是一个学习性质的小项目：核心特征都是手写的，把分帧、FFT、梅尔滤波器、
> DCT 每一步都摊开讲清楚。真正做工程时更推荐 librosa 这类成熟库。

## 特性

- 🎯 **从零实现** MFCC / 梅尔谱 / 对数梅尔谱，只依赖 numpy + scipy
- 🔊 内置**合成信号**生成器（正弦、和弦、白噪声、chirp），无需音频文件即可上手
- 📈 一阶 / 二阶**差分**与时间轴**池化**，把变长序列变成定长特征
- 🤖 `SoundClassifier`：几行代码跑通“特征 → 分类”（基于 scikit-learn）
- 🖼️ matplotlib **可视化**：波形、梅尔谱、MFCC 热力图
- 💻 附带 `melkit` **命令行**工具
- ✅ 完整的测试、类型检查与 CI

## 安装

```bash
git clone https://github.com/lturner73/melkit.git
cd melkit
pip install -e ".[dev]"    # 开发环境（含可视化 + 分类 + 测试工具）
```

只要核心功能的话：`pip install -e .`。

## 快速开始

```python
import melkit

sr = 16000
# 没有音频文件？用内置合成信号即可。
signal = melkit.chord([220.0, 440.0], duration=1.0, sample_rate=sr)

mfccs = melkit.mfcc(signal, sample_rate=sr, n_mfcc=13)
print(mfccs.shape)   # (帧数, 13)
```

分类三类声音：

```python
from melkit.classify import SoundClassifier

clf = SoundClassifier(sample_rate=sr, n_mfcc=13)
clf.fit(train_signals, train_labels)      # 每个样本是一段一维波形
print(clf.score(test_signals, test_labels))
```

命令行：

```bash
melkit extract -o mfcc.npy        # 提取 MFCC（缺省用合成信号）
melkit visualize -k mel -o mel.png
```

更多例子见 [`examples/`](examples/)。

## 文档

- [使用指南](docs/usage.md)
- [架构概览](docs/architecture.md)
- [设计笔记](docs/design-notes.md)
- [API 参考](docs/api-reference.md)

## 开发

```bash
ruff check . && ruff format --check .   # 代码风格
mypy melkit                             # 类型检查
pytest -q --cov=melkit                  # 测试 + 覆盖率
```

## 许可证

[MIT](LICENSE)
