# 贡献指南

感谢你愿意为 melkit 出一份力！这是一个面向入门学习的小项目，欢迎任何形式的
改进——修 bug、补文档、加特征、写示例都很好。

## 开发环境

推荐使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 本地检查

提交前请确保以下检查通过（与 CI 保持一致）：

```bash
ruff check .          # 代码风格 / lint
ruff format --check . # 格式
mypy melkit           # 类型检查
pytest -q             # 单元测试
```

也可以直接装上 pre-commit 钩子，让它在每次提交时自动跑：

```bash
pre-commit install
```

## 提交规范

- 尽量让每个提交只做一件事，提交信息简明扼要即可。
- 新增功能请配上对应的测试。
- 涉及公共 API 的改动，记得同步更新 `docs/` 与 `CHANGELOG.md`。

## 提问与反馈

有疑问或建议，欢迎在 issue 里提出。如果是入门相关的问题，也非常欢迎——
这个项目本来就是为学习而写的。
