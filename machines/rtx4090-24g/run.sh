#!/usr/bin/env bash
# 在这台机器上跑：bash machines/rtx4090-24g/run.sh [smoke|all|bench|train ...]
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
if [[ "${1:-}" == "setup" ]]; then
    exec bash "$root/bootstrap.sh" "${@:2}"
fi
exec bash "$root/server.sh" --profile "$here/profile.json" "$@"
