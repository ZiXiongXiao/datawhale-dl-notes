"""Task 2 的两张图：决策边界（线性 vs ReLU）与病态二次型上的优化轨迹。

运行：python task02/plot.py
"""

import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mlp
import optim

folder = Path(__file__).resolve().parent
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei",
                         "WenQuanYi Micro Hei", "SimHei", "Noto Sans CJK JP"] if f in fonts), None)
if not font:
    raise SystemExit("绘图需要中文字体。Debian/Ubuntu：apt-get install -y fonts-wqy-zenhei")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "axes.unicode_minus": False})
ink, slate, blue, rust, green = "#112B44", "#4F6279", "#007664", "#B5411E", "#6B46C1"

# ---------- 图 1：三种模型的决策边界 ----------
torch.manual_seed(87)
x, y = mlp.blobs(400, seed=87)
xt, yt = mlp.blobs(400, seed=88)
models = [
    ("1 层线性", nn.Sequential(nn.Linear(2, 2, dtype=torch.float64))),
    ("2 层线性（等价于 1 层）", nn.Sequential(nn.Linear(2, 16, dtype=torch.float64),
                                          nn.Linear(16, 2, dtype=torch.float64))),
    ("2 层 ReLU", nn.Sequential(nn.Linear(2, 16, dtype=torch.float64), nn.ReLU(),
                                 nn.Linear(16, 2, dtype=torch.float64))),
]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), facecolor="white")
grid = torch.stack(torch.meshgrid(torch.linspace(-2.2, 2.2, 201), torch.linspace(-2.2, 2.2, 201),
                                  indexing="ij"), dim=-1).reshape(-1, 2).to(torch.float64)
for ax, (name, model) in zip(axes, models):
    mlp.train_classifier(model, x, y)
    acc = mlp.accuracy(model, xt, yt)
    with torch.no_grad():
        prob = F.softmax(model(grid), 1)[:, 1].reshape(201, 201)
    ax.contourf(grid[:, 0].reshape(201, 201).numpy(), grid[:, 1].reshape(201, 201).numpy(),
                prob.numpy(), levels=[0, 0.5, 1], colors=["#E8EEF5", "#D9EFE9"], alpha=0.9)
    ax.contour(grid[:, 0].reshape(201, 201).numpy(), grid[:, 1].reshape(201, 201).numpy(),
               prob.numpy(), levels=[0.5], colors=[ink], linewidths=1.2)
    ax.scatter(xt[yt == 0, 0], xt[yt == 0, 1], s=9, color=blue, alpha=0.65, linewidths=0)
    ax.scatter(xt[yt == 1, 0], xt[yt == 1, 1], s=9, color=rust, alpha=0.65, linewidths=0)
    ax.set_title(f"{name}\n测试准确率 {acc:.3f}", fontsize=11, color=ink)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    for s in ax.spines.values():
        s.set_color("#CBD5E1")
    ax.tick_params(colors=slate, labelsize=9)
fig.suptitle("四团 XOR 数据：没有激活函数时，两层线性仍是直线分界", fontsize=14, color=ink, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(folder / "boundaries.png", dpi=160, facecolor="white")

# ---------- 图 2：病态二次型上的收敛 ----------
names = ["SGD", "Momentum", "AdaGrad", "RMSProp", "Adam"]
colors = {"SGD": ink, "Momentum": rust, "AdaGrad": green, "RMSProp": "#B7791F", "Adam": blue}
fig = plt.figure(figsize=(12.4, 4.6), facecolor="white")
ax1 = fig.add_axes([0.07, 0.16, 0.52, 0.68])
ax2 = fig.add_axes([0.67, 0.16, 0.29, 0.68])
for name in names:
    curve, hit = optim.run_quadratic(name, steps=1200)
    ax1.semilogy(range(1, 601), curve[:600], color=colors[name], lw=1.7,
                 label=f"{name}（{hit} 步到 1e-8）" if hit else name)
ax1.set_xlabel("迭代步数", color=slate, fontsize=10)
ax1.set_ylabel("f(θ)（对数轴）", color=slate, fontsize=10)
ax1.set_title("κ=100 的二次型：SGD 受条件数限制，动量与自适应方法更快", fontsize=11, color=ink)
ax1.grid(axis="y", color="#E2E8F0", lw=0.8)
ax1.legend(fontsize=9, frameon=False, loc="upper right")
ax1.set_ylim(1e-12, 1e3)
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"1e{int(round(math.log10(v)))}" if v > 0 else "0"))
ax1.tick_params(colors=slate, labelsize=9)

for name, color in (("SGD", ink), ("Momentum", rust)):
    theta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    if name == "SGD":
        opt = torch.optim.SGD([torch.nn.Parameter(theta)], lr=2 / (optim.KAPPA + 1))
    else:
        root = math.sqrt(optim.KAPPA)
        opt = torch.optim.SGD([torch.nn.Parameter(theta)], lr=4 / (root + 1) ** 2,
                              momentum=((root - 1) / (root + 1)) ** 2)
    path = [theta.detach().numpy().copy()]
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        f = optim.quadratic(opt.param_groups[0]["params"][0])
        f.backward()
        opt.step()
        path.append(opt.param_groups[0]["params"][0].detach().numpy().copy())
    path = torch.tensor(np.array(path))
    ax2.plot(path[:, 0], path[:, 1], color=color, lw=1.1, marker="o", markersize=2, alpha=0.75, label=name)
ax2.scatter([1], [1], color=ink, s=40, zorder=5)
ax2.set_xlabel("θ₁（陡方向，κ=100）", color=slate, fontsize=10)
ax2.set_ylabel("θ₂（平方向）", color=slate, fontsize=10)
ax2.set_title("参数空间：SGD 在陡方向来回震荡", fontsize=11, color=ink)
ax2.grid(color="#E2E8F0", lw=0.8)
ax2.legend(fontsize=9, frameon=False)
ax2.tick_params(colors=slate, labelsize=9)
fig.savefig(folder / "optim_curves.png", dpi=160, facecolor="white")
print("saved task02/boundaries.png, task02/optim_curves.png")
