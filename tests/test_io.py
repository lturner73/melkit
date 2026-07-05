"""WAV 读写的往返（round-trip）测试。"""

from __future__ import annotations

import numpy as np

from melkit.io import read_wav, write_wav
from melkit.signals import sine


def test_wav_round_trip(tmp_path) -> None:
    sr = 16000
    sig = sine(440.0, duration=0.2, sample_rate=sr)
    path = tmp_path / "tone.wav"
    write_wav(str(path), sr, sig)

    read_sr, read_sig = read_wav(str(path))
    assert read_sr == sr
    assert read_sig.shape == sig.shape
    # 经过 16 位量化后允许有微小误差。
    np.testing.assert_allclose(read_sig, sig, atol=1e-3)


def test_read_returns_mono(tmp_path) -> None:
    sr = 8000
    sig = sine(300.0, duration=0.1, sample_rate=sr)
    path = tmp_path / "mono.wav"
    write_wav(str(path), sr, sig)
    _, out = read_wav(str(path))
    assert out.ndim == 1
