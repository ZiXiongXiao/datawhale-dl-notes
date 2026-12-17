"""CPU / 单卡实验入口。默认在服务器验证 CUDA，CPU 需明确指定。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["smoke", "all", "1", "2", "3", "4", "5", "bench", "train"],
                        default="smoke", nargs="?")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--text", type=Path, help="train 使用的 UTF-8 纯文本")
    parser.add_argument("--steps", type=int, help="train 目标总步数，默认 200")
    parser.add_argument("--resume", type=Path, help="从自己保存的 checkpoint 继续训练")
    args = parser.parse_args()
    if args.job == "train":
        if not args.text or not args.text.is_file() or (args.steps is not None and args.steps < 1):
            parser.error("train 需要 --text 文件，可选 --steps 正整数")
    elif any(v is not None for v in (args.steps, args.text, args.resume)):
        parser.error("仅 train 支持 --steps、--text、--resume")

    try:
        import torch
    except ImportError as exc:
        sys.exit(f"PyTorch 导入失败，请使用 PyTorch 镜像或参考 docs/server.md 配置独立环境。\n{exc}")
    from basics import task2, task3, task4
    from minigpt import small_run, timing

    torch.set_num_threads(4)
    device = torch.device(args.device)
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | "
          f"wheel CUDA {torch.version.cuda} | device={device}")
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
        fit(selected, args.text, args.steps or 200, args.resume,
            Path(os.environ.get("DL_RUN_DIR", ROOT / "runs")))

    jobs = {"1": chapter1, "2": task2, "3": task3, "4": task4, "5": small_run,
            "smoke": small_run, "bench": timing, "train": train}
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
