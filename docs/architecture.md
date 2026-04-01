# 架构概览

melkit 的设计目标是“把音频特征提取的每一步拆开、讲清楚”，所以模块划分刻意贴合
教科书里的信号处理流程，而不是追求最少的代码量。

## 数据流

```
波形 signal (1-D)
   │  pre_emphasis         预加重（一阶高通）
   ▼
   │  frame_signal         分帧（stride 技巧，零拷贝）
   │  get_window           加窗（汉明窗等）
   ▼
   │  rfft                 逐帧实数 FFT           → spectral.stft
   ▼
功率谱 power_spectrum                             → spectral.power_spectrum
   │  mel_filterbank       梅尔三角滤波器组
   ▼
梅尔谱 mel_spectrogram                            → features.mel
   │  log
   ▼
对数梅尔谱 log_mel_spectrogram
   │  DCT-II（去相关）
   ▼
MFCC                                              → features.mfcc
   │  delta / delta_delta  差分
   │  mean_std_pool        时间轴池化
   ▼
定长特征向量  →  SoundClassifier                  → classify
```

## 模块职责

| 模块 | 职责 |
|------|------|
| `melkit.converters` | Hz ↔ 梅尔刻度转换（HTK 公式） |
| `melkit.signals` | 合成测试信号（正弦、和弦、噪声、chirp） |
| `melkit.preprocessing` | 预加重、窗函数、分帧 |
| `melkit.spectral` | STFT、功率谱 |
| `melkit.filterbank` | 三角形梅尔滤波器组 |
| `melkit.features.mel` | 梅尔谱、对数梅尔谱 |
| `melkit.features.mfcc` | MFCC（DCT-II + 可选提升） |
| `melkit.features.delta` | 一阶 / 二阶差分 |
| `melkit.features.pooling` | 时间轴统计池化 |
| `melkit.io` | WAV 读写 |
| `melkit.classify` | 基于 sklearn 的声音分类器 |
| `melkit.viz` | matplotlib 可视化（可选依赖） |
| `melkit.cli` | 命令行接口 |

## 依赖分层

- **核心**：只依赖 `numpy` 和 `scipy`，保证特征提取随处可跑；
- **可选**：`matplotlib`（可视化）、`scikit-learn`（分类）通过 extras 安装，
  未安装时相关模块会给出清晰的提示，而不是在导入时就崩溃。
