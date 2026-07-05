"""示例 02：把一段啁啾（chirp）信号的梅尔谱与 MFCC 画出来。

运行方式：

    python examples/02_visualize_spectrogram.py

会在当前目录生成 chirp_features.png。需要安装可视化依赖：

    pip install "melkit[viz]"
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无图形界面也能保存图片
import matplotlib.pyplot as plt  # noqa: E402

import melkit  # noqa: E402
from melkit import viz  # noqa: E402


def main() -> None:
    sample_rate = 16000
    # 频率从 200Hz 线性扫到 6000Hz，梅尔谱上能看到一条清晰的斜线。
    signal = melkit.chirp(200.0, 6000.0, duration=2.0, sample_rate=sample_rate)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    viz.plot_mel_spectrogram(signal, sample_rate=sample_rate, ax=axes[0])
    viz.plot_mfcc(signal, sample_rate=sample_rate, n_mfcc=13, ax=axes[1])
    fig.tight_layout()

    out = "chirp_features.png"
    fig.savefig(out, dpi=120)
    print(f"已保存到 {out}")


if __name__ == "__main__":
    main()
