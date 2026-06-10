#!/usr/bin/env bash
# 一键运行与 CI 一致的本地检查。
set -euo pipefail

echo "==> ruff check"
ruff check .

echo "==> ruff format --check"
ruff format --check .

echo "==> mypy"
mypy melkit

echo "==> pytest"
pytest -q --cov=melkit --cov-report=term-missing

echo "全部检查通过 ✅"
