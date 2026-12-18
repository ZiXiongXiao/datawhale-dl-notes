"""字符级 MiniGPT 训练与合成数据基准。通过 run.py 选择设备。"""

import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.att_out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width), nn.Dropout(dropout)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, d = x.shape
        packed = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.att_out(out))
        return x + self.mlp(self.norm2(x))


class MiniGPT(nn.Module):
    def __init__(self, vocab, context, width, layers, heads, dropout):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.token.weight
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        assert ids.size(1) <= self.context
        h = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return self.head(self.norm(self.blocks(self.drop(h))))


def train_step(model, opt, windows):
    opt.zero_grad(set_to_none=True)
    logits = model(windows[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def small_run(device, batch=8):
    # 只考察短序列的拟合与生成能力，不能用于评估语言能力。
    repeat = "春风吹过山谷，溪水流向大海。"
    vocab = sorted(set(repeat))
    sequence = torch.tensor([vocab.index(c) for c in repeat * 30], device=device)
    context = 16
    windows = sequence.unfold(0, context + 1, 1)
    model = MiniGPT(len(vocab), context, 32, 2, 4, 0.0).to(device)
    print("tiny model, parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    losses = []
    begin = time.perf_counter()
    for _ in range(80):
        ids = torch.randint(len(windows), size=(batch,), device=device)
        losses.append(train_step(model, opt, windows[ids]))
    print(f"80 steps, batch={batch}, T=16, train time={time.perf_counter()-begin:.3f}s, "
          f"loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    model.eval()
    with torch.no_grad():
        ids = sequence[:2][None, :]
        for _ in range(len(repeat) - 2):
            logits = model(ids[:, -context:])[:, -1, :]
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), 1)
        text = "".join(vocab[i] for i in ids[0].tolist())
        print("greedy completion:", text)
    assert losses[-1] < 0.1 * losses[0]
    assert model.token.weight is model.head.weight


def timing(device, batch=32):
    # 合成 token、FP32 与 PyTorch 内置算子。规模参考第 11.5 节，未加载教材数据和 dnnlpy。
    model = MiniGPT(4096, 128, 256, 4, 4, 0.1).to(device)
    print("reference shape, parameters:", sum(p.numel() for p in model.parameters()),
          f"| batch={batch}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    elapsed = []
    for i in range(6):
        windows = torch.randint(4096, (batch, 129), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        before = time.perf_counter()
        loss = train_step(model, opt, windows)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - before
        print(f"step {i+1}: {sec:.4f}s, loss={loss:.4f}", flush=True)
        assert math.isfinite(loss)
        if i:
            elapsed.append(sec)
    med = statistics.median(elapsed)
    print(f"{batch * 128/med:.0f} tokens/s (synthetic FP32)")
    print(f"median={med:.4f}s, 2000-step estimate={med*2000/60:.1f} minutes (excluding evaluation and I/O)")
