#!/usr/bin/env bash
# 环境不对时跑这一条：bash bootstrap.sh
# 幂等：镜像自带 CUDA 版 torch 就什么都不装，否则建 .venv-gpu 自动装。
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$root"

if [[ -n "${DL_PYTHON:-}" ]]; then
    py="$DL_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    py=python3
elif command -v python >/dev/null 2>&1; then
    py=python
else
    echo "找不到 python3 / python；请先激活环境，或用 DL_PYTHON=/path/to/python bash bootstrap.sh" >&2
    exit 2
fi

exec "$py" -B tools/bootstrap.py "$@"
