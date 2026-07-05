# API 参考

只列出包顶层导出的公共接口。完整参数说明见各函数的 docstring。

## 频率转换 `melkit.converters`

- `hz_to_mel(hz)` — 频率（Hz）转梅尔刻度。
- `mel_to_hz(mel)` — 梅尔刻度转频率（Hz）。

## 合成信号 `melkit.signals`

- `sine(freq, duration=1.0, sample_rate=16000, amplitude=0.8)` — 正弦音。
- `chord(freqs, duration=1.0, sample_rate=16000, amplitude=0.8)` — 多音叠加。
- `white_noise(duration=1.0, sample_rate=16000, amplitude=0.3, seed=None)` — 白噪声。
- `chirp(f0, f1, duration=1.0, sample_rate=16000, amplitude=0.8)` — 线性调频。

## 预处理 `melkit.preprocessing`

- `pre_emphasis(signal, coeff=0.97)` — 一阶预加重。
- `get_window(window, length)` — 窗函数（`hamming`/`hanning`/`blackman`/`rect`）。
- `frame_signal(signal, frame_length, hop_length)` — 分帧，返回 `(帧数, 帧长)`。

## 频谱 `melkit.spectral`

- `stft(signal, frame_length=400, hop_length=160, n_fft=None, window="hamming", pre_emph=0.97)`
  — 短时傅里叶变换，返回复数谱。
- `power_spectrum(...)` — 功率谱，参数同上。

## 滤波器组 `melkit.filterbank`

- `mel_filterbank(n_filters, n_fft, sample_rate, low_freq=0.0, high_freq=None)`
  — 三角形梅尔滤波器组矩阵 `(n_filters, n_fft//2+1)`。

## 特征 `melkit.features`

- `mel_spectrogram(signal, sample_rate=16000, n_filters=40, ...)` — 梅尔谱。
- `log_mel_spectrogram(signal, ...)` — 对数梅尔谱。
- `mfcc(signal, sample_rate=16000, n_mfcc=13, n_filters=40, ..., lifter=0)` — MFCC。
- `delta(features, width=2)` — 一阶差分。
- `delta_delta(features, width=2)` — 二阶差分。
- `mean_std_pool(features)` — 时间轴均值/标准差池化，返回 `(2*n_features,)`。

## 输入输出 `melkit.io`

- `read_wav(path) -> (sample_rate, signal)` — 读 WAV（转单声道、归一化）。
- `write_wav(path, sample_rate, signal)` — 写 16 位 PCM 的 WAV。

## 分类 `melkit.classify`

- `SoundClassifier(sample_rate=16000, n_mfcc=13, use_delta=True, random_state=0)`
  - `.fit(signals, labels)` — 训练。
  - `.predict(signals)` — 预测标签。
  - `.score(signals, labels)` — 准确率。
  - `.embed(signal)` — 单段波形转定长特征向量。

## 可视化 `melkit.viz`（需要 matplotlib）

- `plot_waveform(signal, sample_rate=16000, ax=None)`
- `plot_mel_spectrogram(signal, sample_rate=16000, ax=None, **kwargs)`
- `plot_mfcc(signal, sample_rate=16000, n_mfcc=13, ax=None, **kwargs)`
