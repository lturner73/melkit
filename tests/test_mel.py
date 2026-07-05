"""梅尔谱的测试。"""

from __future__ import annotations

import numpy as np

from melkit.features.mel import log_mel_spectrogram, mel_spectrogram
from melkit.signals import sine


def test_mel_spectrogram_shape() -> None:
    sig = sine(440.0, duration=1.0, sample_rate=16000)
    mel = mel_spectrogram(sig, sample_rate=16000, n_filters=40, n_fft=512)
    assert mel.shape[1] == 40
    assert mel.shape[0] > 0


def test_mel_spectrogram_nonnegative() -> None:
    sig = sine(440.0, duration=0.5)
    mel = mel_spectrogram(sig)
    assert np.all(mel >= 0.0)


def test_log_mel_is_finite() -> None:
    # 即使输入为全零（能量为 0），对数梅尔谱也不应出现 -inf/nan。
    sig = np.zeros(16000, dtype=float)
    log_mel = log_mel_spectrogram(sig)
    assert np.all(np.isfinite(log_mel))
