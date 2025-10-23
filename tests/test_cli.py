"""CLI 的测试。用合成信号驱动，不依赖外部音频文件。"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from melkit.cli import main  # noqa: E402


def test_extract_writes_npy(tmp_path) -> None:
    out = tmp_path / "feat.npy"
    rc = main(["extract", "-o", str(out), "--n-mfcc", "13"])
    assert rc == 0
    arr = np.load(out)
    assert arr.shape[1] == 13


def test_visualize_writes_png(tmp_path) -> None:
    out = tmp_path / "mel.png"
    rc = main(["visualize", "-k", "mel", "-o", str(out)])
    assert rc == 0
    assert out.exists() and out.stat().st_size > 0


def test_visualize_waveform(tmp_path) -> None:
    out = tmp_path / "wave.png"
    rc = main(["visualize", "-k", "waveform", "-o", str(out)])
    assert rc == 0
    assert out.exists()
