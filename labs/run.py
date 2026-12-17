"""CPU / 单卡实验入口。机型差异放在 machines/<型号>/profile.json，换机器只换 profile。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {"device": "cuda", "batch": 8, "bench_batch": 32, "steps": 200, "threads": 4}
META = {"name", "gpu", "machines", "notes"}


def load_profile(path):
    """profile 只覆盖 DEFAULTS 里的参数，其余字段是给人看的元信息。"""
    if path is None:
        return dict(DEFAULTS), None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        sys.exit(f"profile 不是合法 JSON（{path}）：{exc}")
    unknown = set(data) - set(DEFAULTS) - META
    if unknown:
        sys.exit(f"profile 里有不认识的字段：{sorted(unknown)}")
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in data.items() if k in DEFAULTS})
    return merged, data.get("name")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["smoke", "all", "1", "2", "3", "4", "5", "bench", "train"],
                        default="smoke", nargs="?")
    parser.add_argument("--profile", type=Path, help="机型配置，machines/<型号>/profile.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--batch", type=int, default=None, help="覆盖 profile 的 batch")
    parser.add_argument("--bench-batch", type=int, default=None)
    parser.add_argument("--text", type=Path, help="train 使用的 UTF-8 纯文本")
    parser.add_argument("--steps", type=int, help="train 目标总步数，默认取 profile")
    parser.add_argument("--resume", type=Path, help="从自己保存的 checkpoint 继续训练")
    args = parser.parse_args()
    if args.job == "train":
        if not args.text or not args.text.is_file() or (args.steps is not None and args.steps < 1):
            parser.error("train 需要 --text 文件，可选 --steps 正整数")
    elif any(v is not None for v in (args.steps, args.text, args.resume)):
        parser.error("仅 train 支持 --steps、--text、--resume")

    profile, name = load_profile(args.profile)
    device_value = args.device or profile["device"]
    batch = args.batch or profile["batch"]
    bench_batch = args.bench_batch or profile["bench_batch"]

    try:
        import torch
    except ImportError as exc:
        sys.exit(f"PyTorch 导入失败，请使用 PyTorch 镜像或先运行 bash bootstrap.sh。\n{exc}")
    device = torch.device(device_value)
    from basics import task2, task3, task4
    from minigpt import small_run, timing

    torch.set_num_threads(int(profile["threads"]))
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | "
          f"wheel CUDA {torch.version.cuda} | device={device}")
    if name:
        print(f"profile={name} | batch={batch} | bench_batch={bench_batch}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("未找到可用 CUDA。检查有卡模式、nvidia-smi 和 PyTorch 版本。未转为 CPU 训练。")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name}, {props.total_memory / 2**30:.2f} GiB, "
              f"compute capability {props.major}.{props.minor}")
        x = torch.ones((16, 16), device=device, requires_grad=True)
        (x @ x).sum().backward()
        assert x.grad.is_cuda and x.grad[0, 0].item() == 32
        print("CUDA forward/backward OK")

    def chapter1(_):
        print("Chapter 1/2 reference checks on CPU (float64)")
        for script in ["batches.py", "checks.py"]:
            subprocess.run([sys.executable, "-B", str(ROOT / "task01" / script)], check=True)

    def train(selected):
        from train_text import fit
        fit(selected, args.text, args.steps or profile["steps"], args.resume,
            Path(os.environ.get("DL_RUN_DIR", ROOT / "runs")), batch)

    jobs = {"1": chapter1, "2": task2, "3": task3, "4": task4,
            "5": lambda d: small_run(d, batch), "smoke": lambda d: small_run(d, batch),
            "bench": lambda d: timing(d, bench_batch), "train": train}
    for key in ("12345" if args.job == "all" else [args.job]):
        torch.manual_seed(87)
        print(f"\n== {key} ==", flush=True)
        cuda = device.type == "cuda" and key != "1"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        jobs[key](device)
        if cuda:
            torch.cuda.synchronize()
            print(f"Peak tensor memory: {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
        print(f"Elapsed: {time.perf_counter()-start:.3f}s")
    print("PASS", args.job)


if __name__ == "__main__":
    main()
