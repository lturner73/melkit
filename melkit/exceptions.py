"""melkit 使用的自定义异常类型。

统一在一处定义，方便给出清晰、可维护的错误信息。
"""

from __future__ import annotations


class MelkitError(Exception):
    """melkit 所有异常的基类。"""


class ParameterError(MelkitError):
    """参数取值非法（如滤波器个数为负、窗长超过信号长度等）。"""


class AudioShapeError(MelkitError):
    """输入音频的形状不符合预期（如期望单声道却给了多声道）。"""
