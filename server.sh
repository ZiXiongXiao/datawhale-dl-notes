#!/usr/bin/env bash
# Linux 服务器执行 bash server.sh。默认使用已有镜像，只显式 setup 时安装。
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$root"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
base="${DL_PYTHON:-python}"
if ! command -v "$base" >/dev/null; then
    if [[ -n "${DL_PYTHON:-}" ]]; then echo "DL_PYTHON unavailable" >&2; exit 2; fi
    base=python3
fi
if [[ "${1:-}" == setup ]]; then
    if [[ $# != 1 ]]; then echo 'Usage: bash server.sh setup' >&2; exit 2; fi
    if [[ ! -e .venv-gpu ]]; then
        "$base" -m venv .venv-gpu
    fi
    .venv-gpu/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
    echo "Installed. Run bash server.sh to test the GPU."
    exit 0
fi
if [[ -z "${DL_PYTHON:-}" && -x .venv-gpu/bin/python ]]; then
    base=.venv-gpu/bin/python
fi
if ! command -v "$base" >/dev/null; then echo "Select a Python + PyTorch image." >&2; exit 2; fi
umask 077
runs="${DL_RUNS:-$root/runs}"
mkdir -p "$runs"
export DL_RUN_DIR
DL_RUN_DIR="$(mktemp -d "$runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
{
    echo "Run: $DL_RUN_DIR"
    if git rev-parse --verify HEAD >/dev/null 2>&1; then
        git rev-parse HEAD
        if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then echo 'Modified tracked files'; fi
    fi
    "$base" -B labs/run.py "$@"
} 2>&1 | tee "$DL_RUN_DIR/run.log"
