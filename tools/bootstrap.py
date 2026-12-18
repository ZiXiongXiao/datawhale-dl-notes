#!/usr/bin/env python3
"""把实例配成能跑本仓库实验的状态：一条命令，可重复执行。

用法（在仓库根目录）：
    bash bootstrap.sh                  # 推荐
    python3 tools/bootstrap.py         # 等价
    python3 tools/bootstrap.py --report        # 只看状态，不动任何东西
    python3 tools/bootstrap.py --skip-smoke    # 只配环境，不跑冒烟

它做什么：
  1. 探测机器：nvidia-smi、驱动、CUDA 上限、解释器里的 torch。
  2. 判断能不能直接用镜像自带的 CUDA 版 torch：能就一行都不装。
  3. 不能就建独立 .venv-gpu，按驱动支持的 CUDA 版本装 CUDA 版 torch。
  4. 跑一次 labs/run.py smoke 做冒烟，并写下 .machine.json（不进 git）。

幂等：重复跑不会重复安装，也不会动仓库里的任何文件。
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-gpu"
VENV_PY = VENV / "bin" / "python"
STATE = ROOT / ".machine.json"

PROBE = (
    "import json, torch;"
    "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,"
    " 'ok': bool(torch.cuda.is_available()),"
    " 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"
)

PIP_INDEX = "https://download.pytorch.org/whl/"


def run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe_torch(py):
    """返回 {'torch','cuda','ok','gpu'}；解释器没有 torch 时返回 None。"""
    try:
        r = run([py, "-B", "-c", PROBE], timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return None


def gpu_info():
    """没有 nvidia-smi 就返回 {}（无卡模式或 CPU 机器都走这条路）。"""
    if not shutil.which("nvidia-smi"):
        return {}
    info = {}
    try:
        r = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"], timeout=45)
        if r.returncode == 0 and r.stdout.strip():
            name, memory, driver = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            info.update(name=name, memory=memory, driver=driver)
        r = run(["nvidia-smi"], timeout=45)
        import re
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", r.stdout)
        if m:
            info["cuda_max"] = m.group(1)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return info
    return info


def pick_index(cuda_max):
    """按驱动支持的最高 CUDA 选 whl 源；驱动太老就返回 None。"""
    if not cuda_max:
        return "cu128"
    try:
        major, minor = (int(x) for x in cuda_max.split(".", 1))
    except ValueError:
        return "cu128"
    for need, idx in [(12, 8, "cu128"), (12, 6, "cu126"), (12, 4, "cu124"), (12, 1, "cu121")]:
        if (major, minor) >= need:
            return idx
    return None


def log(msg):
    print(msg, flush=True)


def make_venv(base):
    if VENV_PY.exists():
        return
    log(f"[bootstrap] 建独立环境 {VENV.name}（不影响镜像自带的 python）")
    run([base, "-m", "venv", str(VENV)], timeout=600)


def install(base, index):
    spec = os.environ.get("DL_TORCH_SPEC", "torch")
    url = PIP_INDEX + index
    log(f"[bootstrap] 安装 {spec}（{index}）到 .venv-gpu，约 1–3 分钟")
    r = run([str(VENV_PY), "-m", "pip", "install", "--no-cache-dir",
             "--index-url", url, spec], timeout=3600)
    if r.returncode != 0:
        log(r.stdout[-2000:] if r.stdout else "")
        log(r.stderr[-2000:] if r.stderr else "")
        return False
    run([str(VENV_PY), "-m", "pip", "install", "--no-cache-dir", "numpy"], timeout=900)
    return True


def smoke(py, use_cuda):
    cmd = [py, "-B", "labs/run.py", "smoke", "--device", "cuda" if use_cuda else "cpu"]
    log(f"[bootstrap] 冒烟：{' '.join(cmd[1:])}")
    r = run(cmd, timeout=1800)
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip()[-1500:])
    return r.returncode == 0 and "PASS" in out


def main():
    ap = argparse.ArgumentParser(description="一键把实例配成能跑的状态")
    ap.add_argument("--python", help="指定基础解释器（默认 DL_PYTHON 或当前解释器）")
    ap.add_argument("--report", action="store_true", help="只报告状态，不安装、不跑冒烟")
    ap.add_argument("--skip-smoke", action="store_true", help="不跑冒烟测试")
    args = ap.parse_args()
    if args.report:
        args.skip_smoke = True

    base = args.python or os.environ.get("DL_PYTHON") or sys.executable
    g = gpu_info()
    log("=" * 62)
    log(f"机器    : {platform.node()} / {platform.system()} {platform.machine()}")
    log(f"解释器  : {base}")
    if g:
        log(f"GPU     : {g.get('name', '?')} / {g.get('memory', '?')} / 驱动 {g.get('driver', '?')}")
        log(f"CUDA上限: {g.get('cuda_max', '未知')}（驱动能支持的最高版本）")
    else:
        log("GPU     : 没有 nvidia-smi（无卡模式或 CPU 机器）")
    log("=" * 62)

    info = probe_torch(base)
    mode, need_install, why = "image", False, ""

    if info is None:
        need_install, why = True, "当前解释器里没有 torch"
    elif info.get("ok"):
        mode = "image-cuda"
    elif g:
        need_install, why = True, f"有卡，但 torch 是 CPU 版（{info.get('torch')}）"
    else:
        mode = "cpu-only"

    if info:
        log(f"torch   : {info.get('torch')} / wheel CUDA {info.get('cuda')} / 可用 {info.get('ok')}")
    if mode == "cpu-only":
        log("[bootstrap] 这台上没有 GPU：只用 CPU 跑 labs 是正常的（python labs/run.py all --device cpu）。")
        if args.report:
            return 0
    elif need_install:
        log(f"[bootstrap] 需要安装：{why}")
        if args.report:
            log("[bootstrap] --report 模式，未做任何修改。")
            return 0
        if platform.system() != "Linux":
            log("[bootstrap] 只在 Linux 实例上自动安装；本机请用现有 Python 环境。")
            return 3
        index = pick_index(g.get("cuda_max"))
        if not index:
            log(f"[bootstrap] 驱动 CUDA 版本 {g.get('cuda_max')} 太老，装不了 cu121+ 的 torch。")
            return 3
        make_venv(base)
        if not install(base, index):
            log("[bootstrap] 安装失败。检查网络，或换镜像后用 bash server.sh setup。")
            return 1
        info = probe_torch(str(VENV_PY))
        if not info or not info.get("ok"):
            log(f"[bootstrap] 装完 CUDA 仍不可用：{info}")
            return 1
        mode = "venv-cuda"
        log(f"[bootstrap] 装好：torch {info.get('torch')} / CUDA {info.get('cuda')} / {info.get('gpu')}")
    else:
        log("[bootstrap] 镜像自带的 torch 就能用，不安装任何东西。")

    py = str(VENV_PY) if mode == "venv-cuda" else base
    use_cuda = mode in ("image-cuda", "venv-cuda")

    ok = None
    if not args.skip_smoke:
        ok = smoke(py, use_cuda)

    if not args.report:
        STATE.write_text(json.dumps({
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "mode": mode,
        "python": py,
        "torch": (info or {}).get("torch"),
        "wheel_cuda": (info or {}).get("cuda"),
        "gpu": (info or {}).get("gpu"),
        "nvidia_smi": g,
        "smoke": ok,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log("-" * 62)
    if ok is None:
        log(f"结果：{mode}，未跑冒烟")
    else:
        log(f"结果：{mode}" + ("，冒烟通过" if ok else "，冒烟未通过"))
    log("下一步：bash server.sh            # 验证 GPU")
    log("        bash server.sh all        # 五个阶段")
    log("        bash server.sh bench      # 4.2M 模型计时")
    if args.report:
        log(f"--report 只读：没有写 {STATE.name}，也没有跑冒烟")
    else:
        log(f"机器指纹已写入 {STATE.name}（不进 git）")
    return 0 if ok is not False else 1


if __name__ == "__main__":
    sys.exit(main())
