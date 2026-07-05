# 使用指南

本页介绍 melkit 的常见用法。所有例子都可以离线运行，不需要外部音频文件。

## 安装

```bash
pip install -e .            # 仅核心功能（特征提取）
pip install -e ".[viz]"     # 额外安装可视化（matplotlib）
pip install -e ".[classify]"  # 额外安装分类（scikit-learn）
pip install -e ".[dev]"     # 开发环境（含全部依赖与测试工具）
```

## 生成测试信号

没有音频文件也没关系，`melkit` 内置了几种合成信号：

```python
import melkit

sr = 16000
tone = melkit.sine(440.0, duration=1.0, sample_rate=sr)      # 纯音
mix = melkit.chord([220.0, 330.0, 440.0], duration=1.0)      # 和弦
noise = melkit.white_noise(duration=1.0, seed=0)             # 白噪声
sweep = melkit.chirp(200.0, 4000.0, duration=1.0)            # 频率扫描
```

## 提取特征

```python
# 梅尔谱 (帧数, 梅尔滤波器数)
mel = melkit.mel_spectrogram(tone, sample_rate=sr, n_filters=40)

# 对数梅尔谱
log_mel = melkit.log_mel_spectrogram(tone, sample_rate=sr)

# MFCC (帧数, 系数)
mfccs = melkit.mfcc(tone, sample_rate=sr, n_mfcc=13)

# 加上一阶、二阶差分
d1 = melkit.delta(mfccs)
d2 = melkit.delta_delta(mfccs)
```

## 读写音频

```python
from melkit.io import read_wav, write_wav

write_wav("tone.wav", sr, tone)
rate, signal = read_wav("tone.wav")   # 自动转单声道、归一化到 [-1, 1]
```

## 可视化

```python
import matplotlib.pyplot as plt
from melkit import viz

viz.plot_waveform(tone, sample_rate=sr)
viz.plot_mel_spectrogram(sweep, sample_rate=sr)
viz.plot_mfcc(tone, sample_rate=sr, n_mfcc=13)
plt.show()
```

## 简单分类

```python
from melkit.classify import SoundClassifier

clf = SoundClassifier(sample_rate=sr, n_mfcc=13)
clf.fit(train_signals, train_labels)   # 每个元素是一段一维波形
print(clf.score(test_signals, test_labels))
```

## 命令行

安装后会提供 `melkit` 命令：

```bash
melkit extract -o mfcc.npy            # 用内置信号提取 MFCC
melkit extract -i audio.wav -o out.npy
melkit visualize -k mel -o mel.png    # 画梅尔谱
melkit visualize -k mfcc -i audio.wav -o mfcc.png
```
