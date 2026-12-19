"""第 3、4 章十道练习题：每题一个函数，先算再断言。

运行：python task02/checks.py
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def q3_1():
    """线性层堆叠仍等价于一层，加激活后不再等价。"""
    torch.manual_seed(87)
    X = torch.randn(5, 3, dtype=torch.float64)
    lin1 = nn.Linear(3, 8, dtype=torch.float64)
    lin2 = nn.Linear(8, 4, dtype=torch.float64)
    with torch.no_grad():
        folded = X @ (lin2.weight @ lin1.weight).T + (lin1.bias @ lin2.weight.T + lin2.bias)
        direct = lin2(lin1(X))
        err = (folded - direct).abs().max().item()
        act = nn.Sequential(nn.Linear(3, 8, dtype=torch.float64), nn.ReLU(),
                            nn.Linear(8, 4, dtype=torch.float64))
        a1, a2 = act[0], act[2]
        folded_a = X @ (a2.weight @ a1.weight).T + (a1.bias @ a2.weight.T + a2.bias)
        err_a = (folded_a - act(X)).abs().max().item()
    print(f"[3-1] 两层线性折叠最大误差 {err:.3e}；换成 ReLU 后 {err_a:.3e}")
    assert err < 1e-12 and err_a > 1e-3


def q3_2():
    """CrossEntropyLoss 接收 logits。"""
    torch.manual_seed(87)
    logits = torch.randn(4, 3, dtype=torch.float64)
    y = torch.tensor([0, 2, 1, 1])
    ce = F.cross_entropy(logits, y)
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    manual = -logp[torch.arange(4), y].mean()
    wrong = F.cross_entropy(F.softmax(logits, 1), y)
    print(f"[3-2] cross_entropy(logits)={ce:.6f}  手写={manual:.6f}  先 softmax 再传={wrong:.6f}")
    assert torch.allclose(ce, manual, atol=1e-12) and abs(wrong - ce) > 1e-3


def q3_3():
    """Y=XW+b 的三个梯度。"""
    torch.manual_seed(87)
    X = torch.randn(6, 3, dtype=torch.float64)
    W = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, dtype=torch.float64, requires_grad=True)
    Y = X @ W + b
    target = torch.randn(6, 4, dtype=torch.float64)
    loss = ((Y - target) ** 2).mean()
    loss.backward()
    G = 2 * (Y.detach() - target) / Y.numel()
    dX, dW, db = G @ W.detach().T, X.T @ G, G.sum(0)
    print(f"[3-3] dX {tuple(dX.shape)} dW {tuple(dW.shape)} db {tuple(db.shape)}")
    print(f"[3-3] 与 autograd 最大差: dW {abs(dW - W.grad).max():.3e}  db {abs(db - b.grad).max():.3e}")
    assert torch.allclose(dW, W.grad, atol=1e-12) and torch.allclose(db, b.grad, atol=1e-12)


def q3_4():
    """数值梯度检查用中心差分。"""
    def f(x):
        return (x - 1.5) ** 3 + torch.sin(x)

    x = torch.tensor(0.7, dtype=torch.float64)
    eps = 1e-6
    analytic = 3 * (x - 1.5) ** 2 + torch.cos(x)
    numeric = (f(x + eps) - f(x - eps)) / (2 * eps)
    rel = abs(numeric - analytic) / (abs(analytic) + 1e-12)
    print(f"[3-4] 解析 {analytic.item():.8f} 数值 {numeric.item():.8f} 相对误差 {rel.item():.2e}")
    assert rel < 1e-7


def q3_5():
    torch.manual_seed(87)
    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10))
    x = torch.randn(32, 1, 28, 28)
    logits = model(x)
    print(f"[3-5] logits.shape: {tuple(logits.shape)}  weight.shape: {tuple(model[1].weight.shape)}")
    assert tuple(logits.shape) == (32, 10) and tuple(model[1].weight.shape) == (128, 784)


def q4_1():
    """动量：v_t = β v_{t-1} + g_t，θ 减去 η v_t。"""
    beta, lr, g = 0.9, 0.1, 1.0
    v, theta = 0.0, 0.0
    for t in range(1, 6):
        v = beta * v + g
        theta -= lr * v
        if t in (1, 5):
            closed = (1 - beta ** t) / (1 - beta)
            print(f"[4-1] t={t} v={v:.6f}（公式 {closed:.6f}） θ={theta:.4f}")
            assert abs(v - closed) < 1e-12
    print(f"[4-1] 同向梯度累加因子 1/(1-β)={1 / (1 - beta):.1f}，所以学习率要相应调小")


def q4_2():
    """AdaGrad 累积全部平方梯度；RMSProp 用指数滑动平均。"""
    rho, lr, eps = 0.9, 0.1, 1e-8
    s, v, theta_a, theta_r = 0.0, 0.0, 0.0, 0.0
    steps = []
    for t in range(1, 81):
        g = 10.0 if t <= 50 else 0.1
        s += g ** 2
        v = rho * v + (1 - rho) * g ** 2
        sa = lr * g / (math.sqrt(s) + eps)
        sr = lr * g / (math.sqrt(v) + eps)
        theta_a -= sa
        theta_r -= sr
        if t in (50, 51, 80):
            steps.append((t, s, v, sa, sr))
    for t, s, v, sa, sr in steps:
        print(f"[4-2] t={t:2d}  AdaGrad 步长 {sa:.2e}（累计 {s:.0f}）  RMSProp 步长 {sr:.2e}（v={v:.3f}）")
    last = steps[-1]
    assert last[3] < last[4]  # 梯度变小后，AdaGrad 的有效步长仍被历史压着
    assert last[2] < 10 < last[1]  # RMSProp 的 v 跟着新梯度回落，AdaGrad 的 s 只增不减


def q4_3():
    """Adam 的一阶矩、二阶矩与偏差修正。"""
    w = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.Adam([w], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    g = 0.5
    w.grad = torch.tensor(g, dtype=torch.float64)
    opt.step()
    state = opt.state[w]
    m, v, t = state["exp_avg"].item(), state["exp_avg_sq"].item(), state["step"].item()
    m_hat, v_hat = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
    expected = 1.0 - 0.1 * m_hat / (math.sqrt(v_hat) + 1e-8)
    print(f"[4-3] m={m:.4f} v={v:.4f} step={t}  m̂={m_hat:.4f} v̂={v_hat:.4f}")
    print(f"[4-3] 参数 {w.item():.8f}（解析 {expected:.8f}）")
    assert abs(m - 0.05) < 1e-12 and abs(v - 0.00025) < 1e-12  # 未修正前被 (1-β) 缩小
    assert abs(m_hat - 0.5) < 1e-12 and abs(v_hat - 0.25) < 1e-12
    assert abs(w.item() - expected) < 1e-12


def q4_4():
    """AdamW 把 weight decay 解耦：θ ← (1-ηλ)θ - η·adam_step。"""
    torch.manual_seed(87)
    X = torch.randn(8, 3, dtype=torch.float64)
    y = torch.randn(8, 1, dtype=torch.float64)
    lr, lam = 0.05, 0.1

    w0 = torch.randn(3, 1, generator=torch.Generator().manual_seed(5), dtype=torch.float64)

    def step(kind):
        w = nn.Parameter(w0.clone())
        cls = torch.optim.AdamW if kind == "AdamW" else torch.optim.Adam
        opt = cls([w], lr=lr, weight_decay=lam if kind == "AdamW" else 0.0)
        opt.zero_grad(set_to_none=True)
        F.mse_loss(X @ w, y).backward()
        opt.step()
        return w.detach().clone()

    wa, ww = step("Adam"), step("AdamW")
    expected = wa - lr * lam * w0  # 解耦衰减直接作用在参数上，不进入矩估计
    err = (ww - expected).abs().max().item()
    print(f"[4-4] AdamW 与 Adam − ηλ·θ₀ 的最大差 {err:.3e}；参数范数 Adam {wa.norm():.4f} AdamW {ww.norm():.4f}")
    assert err < 1e-12
    assert ww.norm() < wa.norm()


def q4_5():
    """OneCycleLR 必须每个 mini-batch 调一次 step()。"""
    torch.manual_seed(87)
    model = nn.Linear(10, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    epochs, per = 3, 10
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=per)
    lrs = []
    for _ in range(epochs * per):
        X, y = torch.randn(16, 10), torch.randn(16, 2)
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(X), y).backward()
        opt.step()
        lrs.append(opt.param_groups[0]["lr"])
        sched.step()
    print(f"[4-5] 共 {len(lrs)} 步，lr 从 {lrs[0]:.2e} 升到峰值 {max(lrs):.2e}，最后 {lrs[-1]:.2e}")
    print(f"[4-5] 第 1/16/21 步 lr: {lrs[0]:.2e}, {lrs[15]:.2e}, {lrs[20]:.2e}")
    assert len(lrs) == epochs * per and abs(max(lrs) - 1e-3) < 5e-5
    assert lrs[15] != lrs[16]  # 同步更新，lr 每个 batch 都在变
    assert lrs[-1] < 0.01 * max(lrs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for fn in (q3_1, q3_2, q3_3, q3_4, q3_5, q4_1, q4_2, q4_3, q4_4, q4_5):
        fn()
    print("PASS checks")
