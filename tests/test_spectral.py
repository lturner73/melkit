"""STFT 与功率谱的测试。"""

from __future__ import annotations

import numpy as np

from melkit.signals import sine
from melkit.spectral import power_spectrum, stft


def test_stft_shape() -> None:
    sig = sine(440.0, duration=0.5, sample_rate=16000)
    spec = stft(sig, frame_length=400, hop_length=160, n_fft=512)
    assert spec.shape[1] == 512 // 2 + 1
    assert spec.dtype == np.complex128


def test_power_spectrum_is_nonnegative() -> None:
    sig = sine(440.0, duration=0.3, sample_rate=16000)
    pspec = power_spectrum(sig, frame_length=400, hop_length=160)
    assert np.all(pspec >= 0.0)


def test_power_spectrum_peak_matches_tone() -> None:
    sr = 16000
    freq = 1000.0
    sig = sine(freq, duration=0.5, sample_rate=sr)
    n_fft = 512
    pspec = power_spectrum(sig, frame_length=400, hop_length=160, n_fft=n_fft, pre_emph=0.0)
    # 对所有帧取平均，找能量峰值所在的频点。
    mean_frame = pspec.mean(axis=0)
    peak_bin = int(np.argmax(mean_frame))
    peak_hz = peak_bin * sr / n_fft
    assert abs(peak_hz - freq) < sr / n_fft * 2
