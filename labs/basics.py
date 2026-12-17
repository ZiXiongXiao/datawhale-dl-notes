"""第 2–4 阶段独立小实验。无需网络、下载数据或 CUDA。"""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


def task2(device):
    # 只有四个点。给两种网络完全相同的初始权重，比较有无非线性。
    x = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = torch.tensor([0, 1, 1, 0])
    x, y = x.to(device), y.to(device)
    for activation in (nn.Identity, nn.Tanh):
        for opt_type, lr in [(torch.optim.SGD, 0.2), (torch.optim.Adam, 0.03)]:
            torch.manual_seed(87)
            net = nn.Sequential(nn.Linear(2, 8), activation(), nn.Linear(8, 2)).to(device)
            opt = opt_type(net.parameters(), lr=lr)
            for _ in range(200):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x), y)
                loss.backward()
                opt.step()
            with torch.no_grad():
                logits = net(x)
                loss = F.cross_entropy(logits, y).item()
                correct = int((logits.argmax(-1) == y).sum())
                print(activation.__name__, opt_type.__name__, f"lr={lr}, loss={loss:.6f}, train={correct}/4")
                if activation == nn.Identity:
                    assert correct < 4
                if activation == nn.Tanh and opt_type == torch.optim.Adam:
                    assert correct == 4


def stripes(n):
    # 带噪声的横线和竖线，随机放在 16x16 图像上。
    x = 0.13 * torch.randn(n, 1, 16, 16)
    y = torch.arange(n) % 2
    for i, pos in enumerate(torch.randint(2, 13, (n,)).tolist()):
        if y[i] == 0:
            x[i, 0, pos:pos + 2, :] += 1
        else:
            x[i, 0, :, pos:pos + 2] += 1
    return x, y


def task3(device):
    torch.manual_seed(87)
    x, y = stripes(128)
    val, labels = stripes(64)
    x, y, val, labels = (t.to(device) for t in (x, y, val, labels))
    net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8),
                        nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(60):
        ids = torch.randperm(len(y), device=device)[:32]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x[ids]), y[ids])
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        print("held-out synthetic images:", int((net(val).argmax(1) == labels).sum()), "/ 64")
        # 保持第 0 张不变，只改变同批其余三张的亮度。用相同的卷积层观察归一化输出。
        a, b = val[:4].clone(), val[:4].clone()
        b[1:] += 2
        conv, bn = net[0], net[1]
        ha, hb = conv(a), conv(b)
        def delta(norm):
            return (norm(ha)[0] - norm(hb)[0]).abs().max().item()
        err_eval = delta(bn.eval())
        err_train = delta(bn.train())
        err_group = delta(nn.GroupNorm(2, 8).to(device).train())
        print(f"first image max abs change: BN(train) {err_train:.6f}, BN(eval) {err_eval:.6f}, GN {err_group:.6f}")
        assert err_train > 1e-3 and err_eval < 1e-6 and err_group < 1e-6


def online_attention(q, k, v, block_size):
    # 分块更新每行的最大值、分母与加权和。仅模拟前向数学，不测 GPU 内核。
    m = torch.full_like(q[..., :1], -torch.inf)
    den = torch.zeros_like(m)
    num = torch.zeros_like(q)
    for keys, values in zip(k.split(block_size, dim=-2), v.split(block_size, dim=-2)):
        s = (q @ keys.transpose(-1, -2)) / sqrt(q.shape[-1])
        new_m = torch.maximum(m, s.amax(-1, keepdim=True))
        factor = (m - new_m).exp()
        p = (s - new_m).exp()
        den = den * factor + p.sum(-1, keepdim=True)
        num = num * factor + p @ values
        m = new_m
    return num / den


def task4(device):
    torch.manual_seed(87)
    q, k, v = torch.randn(3, 2, 4, 96, 32, dtype=torch.float64, device=device)
    ref = torch.softmax(q @ k.transpose(-1, -2) / sqrt(32), dim=-1) @ v
    for chunk in (7, 16, 48):
        trial = online_attention(q, k, v, chunk)
        print(f"chunk {chunk}, max abs error={(ref - trial).abs().max().item():.3e}")
        torch.testing.assert_close(trial, ref, rtol=1e-11, atol=1e-12)
    # 保持前 48 个位置不变，扰动未来的 V。
    changed = v.clone()
    changed[:, :, 48:] += 5
    for mask in (False, True):
        a = F.scaled_dot_product_attention(q, k, v, is_causal=mask)
        b = F.scaled_dot_product_attention(q, k, changed, is_causal=mask)
        diff = (a[:, :, :48] - b[:, :, :48]).abs().max().item()
        print(f"causal={mask}, change in prefix={diff:.6f}")
        assert (diff < 1e-10) == mask
