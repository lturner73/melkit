"""melkit 命令行接口。

提供两个子命令，方便不写代码也能快速试用：

* ``melkit extract``：从 WAV 文件提取 MFCC，保存为 ``.npy``；
* ``melkit visualize``：把波形 / 梅尔谱 / MFCC 画成图片保存。

若不提供输入文件，会用内置的合成信号做演示，真正做到“离线即可跑”。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from . import __version__
from .features.mfcc import mfcc
from .io import read_wav
from .signals import chirp


def _load_signal(path: str | None, sample_rate: int) -> tuple[int, np.ndarray]:
    """读取音频；未提供路径时用一段啁啾信号兜底。"""
    if path is None:
        return sample_rate, chirp(200.0, 4000.0, duration=1.0, sample_rate=sample_rate)
    return read_wav(path)


def _cmd_extract(args: argparse.Namespace) -> int:
    sr, signal = _load_signal(args.input, args.sample_rate)
    coeffs = mfcc(signal, sample_rate=sr, n_mfcc=args.n_mfcc)
    np.save(args.output, coeffs)
    print(f"已提取 MFCC：形状 {coeffs.shape}，保存到 {args.output}")
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    from . import viz  # 惰性导入，避免在没装 matplotlib 时报错

    sr, signal = _load_signal(args.input, args.sample_rate)
    import matplotlib

    matplotlib.use("Agg")  # 无显示环境下也能出图
    import matplotlib.pyplot as plt

    kind = args.kind
    _, ax = plt.subplots(figsize=(8, 4))
    if kind == "waveform":
        viz.plot_waveform(signal, sample_rate=sr, ax=ax)
    elif kind == "mel":
        viz.plot_mel_spectrogram(signal, sample_rate=sr, ax=ax)
    else:
        viz.plot_mfcc(signal, sample_rate=sr, ax=ax)
    ax.figure.tight_layout()
    ax.figure.savefig(args.output, dpi=120)
    print(f"已保存 {kind} 图到 {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="melkit", description="声音特征与分类入门工具包")
    parser.add_argument("--version", action="version", version=f"melkit {__version__}")
    parser.add_argument(
        "--sample-rate", type=int, default=16000, help="合成信号 / 默认采样率（Hz）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="提取 MFCC 并保存为 .npy")
    p_extract.add_argument("-i", "--input", default=None, help="输入 WAV 文件（缺省用合成信号）")
    p_extract.add_argument("-o", "--output", default="mfcc.npy", help="输出 .npy 路径")
    p_extract.add_argument("--n-mfcc", type=int, default=13, help="MFCC 系数个数")
    p_extract.set_defaults(func=_cmd_extract)

    p_vis = sub.add_parser("visualize", help="把特征画成图片")
    p_vis.add_argument("-i", "--input", default=None, help="输入 WAV 文件（缺省用合成信号）")
    p_vis.add_argument("-o", "--output", default="feature.png", help="输出图片路径")
    p_vis.add_argument(
        "-k", "--kind", choices=["waveform", "mel", "mfcc"], default="mel", help="要画的图类型"
    )
    p_vis.set_defaults(func=_cmd_visualize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
