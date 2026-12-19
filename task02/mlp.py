"""第 3 章：多层感知机的结构与梯度检查。所有实验 CPU 上跑，不依赖数据集下载。

运行：python task02/mlp.py
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def blobs(n, seed):
    """XOR 四团高斯点：中心在 (±1, ±1)，对角同标签，噪声 0.25，四类等量。"""
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[1., 1.], [-1., -1.], [1., -1.], [-1., 1.]], dtype=torch.float64)
    labels = torch.tensor([1, 1, 0, 0])
    idx = torch.arange(n) % 4
    x = centers[idx] + 0.25 * torch.randn(n, 2, generator=g, dtype=torch.float64)
    return x, labels[idx]


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).double().mean().item()


def train_classifier(model, x, y, steps=300, lr=0.05):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return loss.item()


def structure():
    """线性堆叠是否等价于单层，加激活之后是否不再等价。"""
    x, y = blobs(400, seed=87)
    xt, yt = blobs(400, seed=88)

    torch.manual_seed(87)
    one = nn.Sequential(nn.Linear(2, 2, dtype=torch.float64))
    two = nn.Sequential(nn.Linear(2, 16, dtype=torch.float64), nn.Linear(16, 2, dtype=torch.float64))
    act = nn.Sequential(nn.Linear(2, 16, dtype=torch.float64), nn.ReLU(),
                        nn.Linear(16, 2, dtype=torch.float64))

    # 结构等价性：两层线性可以合并成一个线性层，参数重排后输出必须一致
    with torch.no_grad():
        w1, b1 = two[0].weight, two[0].bias
        w2, b2 = two[1].weight, two[1].bias
        # Linear 的权重形状是 (out, in)，两层合并为 W' = W2 @ W1
        folded = x @ (w2 @ w1).T + (b1 @ w2.T + b2)
        direct = two(x)
        err = (folded - direct).abs().max().item()

        w1a, b1a = act[0].weight, act[0].bias
        w2a, b2a = act[2].weight, act[2].bias
        folded_act = x @ (w2a @ w1a).T + (b1a @ w2a.T + b2a)
        err_act = (folded_act - act(x)).abs().max().item()

    results = {}
    for name, model in [("1 层线性", one), ("2 层线性（无激活）", two), ("2 层 ReLU", act)]:
        loss = train_classifier(model, x, y)
        results[name] = (loss, accuracy(model, xt, yt))

    print(f"[A] 两层线性折叠到一层，最大绝对误差 {err:.3e}")
    print(f"[A] 同样折叠 ReLU 网络，最大绝对误差 {err_act:.3e}（不再等价）")
    for name, (loss, acc) in results.items():
        n = sum(p.numel() for p in (one if name == "1 层线性" else (two if "无激活" in name else act)).parameters())
        print(f"[A] {name:16s} 参数={n:4d} 末步 loss={loss:.4f} 测试准确率={acc:.3f}")

    assert err < 1e-12 and err_act > 1e-2
    assert results["2 层线性（无激活）"][1] < 0.75
    assert results["2 层 ReLU"][1] > 0.9


# ---------- 手写前反向，用于梯度检查 ----------

def forward(X, y, W1, b1, W2, b2):
    H = X @ W1 + b1
    A = H.clamp_min(0)
    Z = A @ W2 + b2
    logp = Z - torch.logsumexp(Z, dim=1, keepdim=True)
    loss = -logp[torch.arange(len(y)), y].mean()
    return H, A, Z, loss


def backward(X, y, W1, b1, W2, b2, H, A, Z):
    B = len(X)
    dZ = torch.softmax(Z, dim=1)
    dZ[torch.arange(B), y] -= 1
    dZ /= B
    dW2 = A.T @ dZ
    db2 = dZ.sum(0)
    dA = dZ @ W2.T
    dH = dA * (H > 0)
    dW1 = X.T @ dH
    db1 = dH.sum(0)
    return dW1, db1, dW2, db2


def params_loss(X, y, W1, b1, W2, b2):
    return forward(X, y, W1, b1, W2, b2)[3]


def numeric_grad(X, y, W1, b1, W2, b2, which, idx, eps):
    """中心差分：对第 idx 个元素在 ±eps 处各算一次前向。"""
    t = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}[which]
    old = t[idx].item()
    with torch.no_grad():
        t[idx] = old + eps
        up = params_loss(X, y, W1, b1, W2, b2).item()
        t[idx] = old - eps
        down = params_loss(X, y, W1, b1, W2, b2).item()
        t[idx] = old
    return (up - down) / (2 * eps)


def gradient_check():
    torch.manual_seed(87)
    X = torch.randn(8, 3, dtype=torch.float64)
    y = torch.randint(0, 4, (8,))
    W1 = torch.randn(3, 5, dtype=torch.float64) / math.sqrt(3) * 0.8
    b1 = torch.zeros(5, dtype=torch.float64)
    W2 = torch.randn(5, 4, dtype=torch.float64) / math.sqrt(5) * 0.8
    b2 = torch.zeros(4, dtype=torch.float64)

    H, A, Z, loss = forward(X, y, W1, b1, W2, b2)
    manual = backward(X, y, W1, b1, W2, b2, H, A, Z)

    W1g = W1.clone().requires_grad_()
    b1g = b1.clone().requires_grad_()
    W2g = W2.clone().requires_grad_()
    b2g = b2.clone().requires_grad_()
    forward(X, y, W1g, b1g, W2g, b2g)[3].backward()
    auto = (W1g.grad, b1g.grad, W2g.grad, b2g.grad)

    diff = max((m - a).abs().max().item() for m, a in zip(manual, auto))
    print(f"[B] 手写 backward 与 autograd 的最大绝对差 {diff:.3e}")
    assert diff < 1e-14

    # 中心差分扫 epsilon：太大有截断误差，太小有相消误差
    ana = manual[0][0, 0].item()
    row = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12):
        num = numeric_grad(X, y, W1, b1, W2, b2, "W1", (0, 0), eps)
        rel = abs(num - ana) / max(1e-12, abs(num) + abs(ana))
        row.append((eps, num, rel))
    for eps, num, rel in row:
        print(f"[B] eps={eps:7.0e}  数值={num:+.10f}  相对误差={rel:.3e}")
    best = min(r[2] for r in row)
    print(f"[B] 最小相对误差 {best:.3e}；再看 eps=1e-12 与 1e-4 的对比")
    assert best < 1e-6
    assert row[-1][2] > 1e-4  # 相消误差

    # ReLU 在 0 处不可导：把某个隐藏单元的前激活固定为 0，解析梯度给 0，中心差分给一半
    Xc = torch.ones(4, 3, dtype=torch.float64)
    W1c = torch.zeros(3, 2, dtype=torch.float64)
    b1c = torch.zeros(2, dtype=torch.float64)
    W2c = torch.eye(2, dtype=torch.float64)  # 让两个隐藏单元分别影响两个类别
    b2c = torch.zeros(2, dtype=torch.float64)
    yc = torch.zeros(4, dtype=torch.long)  # 全选类别 0，保证该隐藏单元对损失有一阶影响
    Hc, Ac, Zc, _ = forward(Xc, yc, W1c, b1c, W2c, b2c)
    assert (Hc == 0).all()
    dc = backward(Xc, yc, W1c, b1c, W2c, b2c, Hc, Ac, Zc)[0]
    num = numeric_grad(Xc, yc, W1c, b1c, W2c, b2c, "W1", (0, 0), 1e-6)
    print(f"[B] ReLU 在 0 处：解析 {dc[0,0].item():+.6f}，中心差分 {num:+.6f}")
    assert abs(num) > 1e-3 and abs(dc[0, 0].item()) < 1e-12


if __name__ == "__main__":
    torch.set_num_threads(1)
    structure()
    gradient_check()
    print("PASS mlp")
