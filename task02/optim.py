"""第 4 章：优化算法。病态二次型、mini-batch 噪声、AdamW 与学习率调度。

运行：python task02/optim.py
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

KAPPA = 100.0
TOL = 1e-8


def quadratic(theta):
    return 0.5 * (KAPPA * theta[0] ** 2 + theta[1] ** 2)


def run_quadratic(kind, steps=3000):
    theta = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
    root = math.sqrt(KAPPA)
    if kind == "SGD":
        opt = torch.optim.SGD([theta], lr=2 / (KAPPA + 1))
    elif kind == "Momentum":
        opt = torch.optim.SGD([theta], lr=4 / (root + 1) ** 2, momentum=((root - 1) / (root + 1)) ** 2)
    elif kind == "AdaGrad":
        opt = torch.optim.Adagrad([theta], lr=0.1)
    elif kind == "RMSProp":
        opt = torch.optim.RMSprop([theta], lr=0.01, alpha=0.99)
    elif kind == "Adam":
        opt = torch.optim.Adam([theta], lr=0.1)
    else:
        raise ValueError(kind)
    curve, hit = [], None
    for t in range(steps):
        opt.zero_grad(set_to_none=True)
        f = quadratic(theta)
        f.backward()
        opt.step()
        curve.append(f.item())
        if hit is None and f.item() < TOL:
            hit = t + 1
    return curve, hit


def slope(curve, a, b):
    """ln f 在 [a, b) 上每步的平均下降率。"""
    return (math.log(curve[b]) - math.log(curve[a])) / (b - a)


def conditioned():
    rho = (KAPPA - 1) / (KAPPA + 1)
    r = (math.sqrt(KAPPA) - 1) / (math.sqrt(KAPPA) + 1)
    rows = []
    for kind in ("SGD", "Momentum", "AdaGrad", "RMSProp", "Adam"):
        curve, hit = run_quadratic(kind)
        rows.append((kind, hit, curve))
        print(f"[C] {kind:9s} 到 f<{TOL:g} 的步数={hit!s:>5}  3000 步后 f={curve[-1]:.3e}")
    curves = {k: c for k, _, c in rows}
    hit = {k: h for k, h, _ in rows}

    s_sgd = slope(curves["SGD"], 200, 400)
    s_mom = slope(curves["Momentum"], 200, 400)  # 前 200 步还有重根带来的多项式瞬态
    print(f"[C] 条件数 κ={KAPPA:g}；f 的渐近下降率：SGD 实测 {s_sgd:.4f}（理论 {2 * math.log(rho):.4f}），"
          f"Momentum 实测 {s_mom:.4f}（理论 {2 * math.log(r):.4f}）")
    print(f"[C] SGD {hit['SGD']} 步、Momentum {hit['Momentum']} 步到容差；"
          f"Momentum 的理论渐近值只算下降率，不等同于步数")
    assert abs(s_sgd - 2 * math.log(rho)) / abs(2 * math.log(rho)) < 0.05
    assert abs(s_mom - 2 * math.log(r)) / abs(2 * math.log(r)) < 0.05
    assert hit["Momentum"] < hit["SGD"] / 5

    # PyTorch 的 SGD momentum 在第一步直接用梯度当 buffer（等价于 v_0=0），不是 (1+beta)*g
    theta = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
    beta = ((math.sqrt(KAPPA) - 1) / (math.sqrt(KAPPA) + 1)) ** 2
    eta = 4 / (math.sqrt(KAPPA) + 1) ** 2
    opt = torch.optim.SGD([theta], lr=eta, momentum=beta)
    quadratic(theta).backward()
    g0 = theta.grad.clone()
    opt.step()
    extra = (theta.detach() - (torch.tensor([1.0, 1.0], dtype=torch.float64) - eta * g0)).abs().max().item()
    print(f"[C] PyTorch 动量第一步等价于 v_1=g 的检验误差 {extra:.2e}；"
          f"ηλmax={eta * KAPPA:.2f}（>2 会过冲，前几十步 f 先变大）")
    assert extra < 1e-12
    assert eta * KAPPA > 2
    return curves, hit


def grad_noise():
    g = torch.Generator().manual_seed(87)
    N, d = 512, 8
    X = torch.randn(N, d, generator=g, dtype=torch.float64)
    w_true = torch.randn(d, generator=g, dtype=torch.float64)
    y = X @ w_true + 0.5 * torch.randn(N, generator=g, dtype=torch.float64)
    full = X.T @ (X @ w_true - y) / N
    rows = []
    for b in (1, 2, 4, 8, 16, 32, 64):
        errs = []
        for _ in range(200):
            idx = torch.randint(0, N, (b,), generator=g)
            gb = X[idx].T @ (X[idx] @ w_true - y[idx]) / b
            errs.append(((gb - full) ** 2).mean().item())
        rows.append((b, sum(errs) / len(errs)))
    xs = [math.log(b) for b, _ in rows]
    ys = [math.log(v) for _, v in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    for b, v in rows:
        print(f"[D] batch={b:3d}  与全量梯度的均方误差={v:.3e}")
    print(f"[D] log-log 斜率 {slope:.3f}（理论 −1）")
    assert -1.2 < slope < -0.8
    return rows


def weight_decay():
    g = torch.Generator().manual_seed(87)
    X = torch.randn(64, 4, generator=g, dtype=torch.float64)
    y = torch.randn(64, 1, generator=g, dtype=torch.float64)
    lam, lr = 0.05, 0.1

    def run_sgd(decoupled, steps=100):
        w = nn.Parameter(torch.zeros(4, 1, dtype=torch.float64))
        opt = torch.optim.SGD([w], lr=lr, weight_decay=lam if decoupled else 0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(X @ w, y)
            if not decoupled:
                loss = loss + 0.5 * lam * (w ** 2).sum()
            loss.backward()
            opt.step()
        return w.detach().clone()

    a = run_sgd(True)
    b = run_sgd(False)
    diff = (a - b).abs().max().item()
    print(f"[E] SGD：weight_decay 参数与 L2 正则两种写法，参数最大差 {diff:.3e}")
    assert diff < 1e-12

    def run_adam(kind, steps=200):
        w = nn.Parameter(torch.zeros(4, 1, dtype=torch.float64))
        cls = torch.optim.AdamW if kind == "AdamW" else torch.optim.Adam
        opt = cls([w], lr=0.05, weight_decay=0.1)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(X @ w, y).backward()
            opt.step()
        return w.detach().clone()

    wa, wb = run_adam("Adam"), run_adam("AdamW")
    na, nb = wa.norm().item(), wb.norm().item()
    print(f"[E] Adam  参数范数 {na:.6f}；AdamW 参数范数 {nb:.6f}；相对差 {abs(na - nb) / na:.2%}")
    assert abs(na - nb) / na > 1e-3
    return na, nb


def schedule():
    torch.manual_seed(87)
    model = nn.Linear(10, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    epochs, per = 3, 10
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=per)
    lrs = []
    for _ in range(epochs * per):
        x = torch.randn(16, 10)
        y = torch.randn(16, 2)
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(x), y).backward()
        opt.step()
        lrs.append(opt.param_groups[0]["lr"])
        sched.step()
    print(f"[F] OneCycleLR：{len(lrs)} 步，lr 从 {lrs[0]:.2e} 升到 {max(lrs):.2e}，回落到 {lrs[-1]:.2e}")
    print(f"[F] 第 1/8/15/22/30 步的 lr: " + ", ".join(f"{lrs[i]:.2e}" for i in (0, 7, 14, 21, 29)))
    assert len(lrs) == epochs * per
    assert abs(max(lrs) - 1e-3) / 1e-3 < 0.05
    assert lrs[-1] < 0.3 * max(lrs)
    return lrs


if __name__ == "__main__":
    torch.set_num_threads(1)
    curves, hits = conditioned()
    grad_noise()
    weight_decay()
    schedule()
    torch.save(curves, "/tmp/quad_curves.pt")
    print("PASS optim")
