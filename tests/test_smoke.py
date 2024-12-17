"""最基本的冒烟测试：包能被导入且版本号存在。"""

from __future__ import annotations

import melkit


def test_version_is_string() -> None:
    assert isinstance(melkit.__version__, str)
    assert melkit.__version__.count(".") >= 1
