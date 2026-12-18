"""Optional: plot the analytical sample MSE and measured points in one_step.csv."""

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

folder = Path(__file__).resolve().parent
with (folder / "one_step.csv").open(encoding="utf-8") as src:
    results = list(csv.DictReader(src))
font_names = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "SimHei",
                             "Noto Sans CJK JP"]
             if f in font_names), None)
if not font:
    raise SystemExit("绘图需要中文字体。Debian/Ubuntu：apt-get install -y fonts-wqy-zenhei")
mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False})
ink, slate, blue, rust = "#112B44", "#4F6279", "#007664", "#B5411E"
fig = plt.figure(figsize=(10, 4.65), facecolor="#FFFFFF")
ax = fig.add_axes([.085, .165, .875, .635])
fig.text(.03, .90, "从同一个 w = 0 出发，一步更新走向了哪里？", size=17, color=ink, weight="bold")
fig.text(.03, .833, "曲线表示全部三条样本的均方误差。两个终点取自 PyTorch 实测值。", size=11, color=slate)
w = np.linspace(-.225, .43, 401)
ax.plot(w, 7 - 2*w + 14*w*w/3, color=ink, linewidth=2.2, zorder=2)
ax.set(xlim=(-.23, .43), ylim=(6.70, 7.70), yticks=[6.8, 7, 7.2, 7.4, 7.6])
ax.set_xticks([-.15, 0, .20, .40], ["-0.15", "0", "0.20", "0.40"])
ax.set_ylabel("全体样本 MSE", color=slate, fontsize=10, labelpad=9)
ax.set_xlabel("参数 w", color=slate, fontsize=10, labelpad=6)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, labelsize=10, labelcolor=slate, pad=6)
ax.grid(axis="y", color="#DDE5EB", lw=.8)
ax.set_axisbelow(True)
ax.scatter(0, 7, s=64, edgecolors="white", lw=1.5, color=ink, zorder=5)
ax.text(0, 7.080, "起点  7.0000", ha="center", color=ink, fontsize=10.5)
for i, label, color, xy in [(1, "两批等权", rust, (-.116, 7.49)), (2, "按样本加权", blue, (.255, 7.30))]:
    x, y = (float(results[i][key]) for key in ("w_after", "sample_mse_after"))
    ax.plot([x, x], [6.70, y], lw=1.2, color=color, ls=":")
    ax.scatter(x, y, s=95, edgecolors="white", lw=1.8, color=color, zorder=5)
    ax.annotate(f"{label}   {y:.4f}", xy=(x, y), xytext=xy, color=color, size=11.5,
                weight="bold", ha="left" if i == 1 else "center",
                arrowprops=dict(arrowstyle="-", color=color, lw=1.15, shrinkB=7, shrinkA=4))
fig.savefig(folder / "loss.png", dpi=165, facecolor=fig.get_facecolor())
