# 示例

这里是几个开箱即用的小例子，全部使用内置合成信号，无需任何外部音频文件，
离线即可运行。

| 文件 | 说明 | 需要的额外依赖 |
|------|------|----------------|
| `01_extract_mfcc.py` | 从合成信号提取 MFCC / 梅尔谱，打印形状 | 无（核心依赖） |
| `02_visualize_spectrogram.py` | 画出啁啾信号的梅尔谱与 MFCC 热力图 | `melkit[viz]` |
| `03_classify_tones.py` | 训练分类器区分纯音 / 和弦 / 噪声 | `melkit[classify]` |

运行方法：

```bash
python examples/01_extract_mfcc.py
python examples/02_visualize_spectrogram.py
python examples/03_classify_tones.py
```

如果想换成自己的音频，把示例里的合成信号换成：

```python
sample_rate, signal = melkit.io.read_wav("your.wav")
```

即可。
