"""短文本实验，用独立验证段观察过拟合。适用于自己准备的小型 UTF-8 数据。"""

import hashlib
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from minigpt import MiniGPT, train_step


def fit(device, text: Path, steps, resume, out: Path, batch=8):
    if text.stat().st_size > 16 * 1024**2:
        raise SystemExit("演示脚本只接收 16 MiB 以内的文本。")
    raw = text.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    content = raw.decode("utf-8-sig")
    vocab = sorted(set(content))
    if len(content) < 1024 or not 2 <= len(vocab) <= 8192:
        raise SystemExit("请用至少 1024 字符，且包含 2 至 8192 个不同字符的 UTF-8 文件。")
    lookup = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([lookup[c] for c in content], device=device)
    split = int(0.9 * len(ids))
    length = 64
    windows = ids[:split].unfold(0, length + 1, 1)
    # 验证用尾部滑动窗（步长 1，最多 64 个）：语料小的时候，非重叠窗只剩一两个，
    # 验证损失抖得看不出趋势；滑动窗让每个验证位置都被覆盖到。
    valid = ids[split:].unfold(0, length + 1, 1)[:64]
    model = MiniGPT(len(vocab), length, 128, 2, 4, 0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(87)
    start = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["sha256"] != digest:
            raise SystemExit("文本与检查点不一致。请使用原文件，或去掉 --resume 重新训练。")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        start = state["step"]
        if start >= steps:
            raise SystemExit(f"检查点已到 {start} 步，请调高 --steps 总步数。")

    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="text-", dir=out))
    dest = folder / "last.pt"
    print(f"vocab={len(vocab)}, train windows={len(windows)}, valid windows={len(valid)}, "
          f"parameters={sum(p.numel() for p in model.parameters())}")
    print(f"Start={start}, goal={steps}, batch={batch}, checkpoint={dest}", flush=True)
    for step in range(start + 1, steps + 1):
        model.train()
        indices = torch.randint(len(windows), (batch,), generator=rng).to(device)
        loss = train_step(model, opt, windows[indices])
        if step == start + 1 or step % 50 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                pred = model(valid[:, :-1])
                val = F.cross_entropy(pred.flatten(0, 1), valid[:, 1:].reshape(-1)).item()
            tmp = folder / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "rng": rng.get_state(), "sha256": digest}, tmp)
            tmp.replace(dest)
            print(f"step={step} train_batch={loss:.5f} valid={val:.5f}", flush=True)
