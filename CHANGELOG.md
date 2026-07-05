# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [Unreleased]

## [0.2.0] - 第二个版本

### 新增

- `melkit` 命令行工具补充 `visualize` 子命令
- `SoundClassifier.embed()` 可单独获取一段音频的定长特征向量
- 更完整的文档：使用指南、架构、设计笔记、API 参考

### 修复

- `hz_to_mel` 现在会拒绝负数频率输入
- 梅尔滤波器组拒绝超过奈奎斯特频率的 `high_freq`

## [0.1.0] - 早期版本

首个可用版本。

### 新增

- Hz ↔ 梅尔刻度转换（`converters`）
- 合成信号生成器：正弦、和弦、白噪声、chirp（`signals`）
- 预处理：预加重、窗函数、分帧（`preprocessing`）
- STFT 与功率谱（`spectral`）
- 三角形梅尔滤波器组（`filterbank`）
- 梅尔谱、对数梅尔谱、MFCC、差分（`features`）
- WAV 读写（`io`）
- 基于 scikit-learn 的 `SoundClassifier`（`classify`）
- matplotlib 可视化辅助（`viz`）
- `melkit` 命令行工具（`cli`）

[Unreleased]: https://github.com/lturner73/melkit/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/lturner73/melkit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lturner73/melkit/releases/tag/v0.1.0
