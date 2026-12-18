# 最后一批只有一个样本，梯度为什么反了？

[深度学习笔记](../README.md) / Task 1 · 第 1、2 章

假设内存只够放两条样本，手里却有三条。先算前两条的平均损失，再算最后一条的损失，两次各除以 2 做反向传播，最后统一更新一次。这样能代替三条一起训练吗？

**这组数据上，连更新方向都反了。** 整批训练让均方误差从 7 降到 6.7867，两批等权却让它升到 7.4050。

![同一起点 w=0，两批等权使 w 变成 -0.15，按样本加权使 w 变成 0.2](loss.png)

## 把问题缩到一个参数

选一个没有偏置的线性层 $\hat y=wx$，从 $w=0$ 出发。每条样本的平方误差是 $(wx-y)^2$。沿计算图反推，先对预测值求导，再乘上预测值对 $w$ 的导数，得到 $2(wx-y)x$。

| 样本 | $x$ | $y$ | 初始平方误差 | 对 $w$ 的梯度 |
| :-- | --: | --: | --: | --: |
| A | 1 | 1 | 1 | −2 |
| B | 2 | 4 | 16 | −16 |
| C | 3 | −2 | 4 | +12 |

A 和 B 放在第一批，平均梯度为 $(-2-16)/2=-9$。第二批只有 C，梯度为 $+12$。

- **两批等权**，梯度为 $(-9+12)/2=+1.5$。A、B、C 的权重分别变成了 1/4、1/4、1/2。
- **三条样本等权**，梯度为 $(-9\times2+12)/3=-2$。每条样本都占 1/3。

C 单独成批后，一条样本就占了一半。优化器按这个新目标往下走，原来关心的全体样本误差却可能上升。

## 只改分批方式，其他条件固定

用普通 SGD，学习率 0.1，不加动量。每次从相同的参数出发，全部数据只调用一次 `step()`，更新后都用三条样本一起计算 MSE。

| 分批方式 | 累积梯度 | 更新后的 $w$ | 更新后全体 MSE |
| :-- | --: | --: | --: |
| 3，整批基准 | −2.0 | 0.20 | 6.7867 |
| 2 + 1，两批等权 | +1.5 | −0.15 | 7.4050 |
| 2 + 1，按样本数加权 | −2.0 | 0.20 | 6.7867 |
| 1 + 1 + 1，三批等权 | −2.0 | 0.20 | 6.7867 |

**再换一下顺序。** 把 B 单独留到最后，两批等权的梯度变成 −5.5。把 A 留到最后，梯度恰好是 −2，和整批完全相同。只跑最后这一种顺序，测试就会漏掉这个问题。按样本数加权时，三种顺序都得到 −2。[查看换序结果](order.csv)

## 训练循环里改哪一行？

`DataLoader` 保留最后一个小批次。这里每条样本只有一个输出，直接把每批平方误差**求和，再除以这次更新的总样本数**。这样就不用猜最后一批有多大。

```python
# 本例一个累积窗口刚好遍历整个数据集
opt.zero_grad(set_to_none=True)
for xb, yb in loader:
    squared_error = (model(xb) - yb).square()
    (squared_error.sum() / len(data)).backward()
opt.step()
```

`backward()` 把梯度累加到参数的 `.grad`，这时检查 $w$ 仍然是 0。执行 `step()` 以后，$w$ 才变成 $0-0.1\times(-2)=0.2$。脚本里也写了断言来检查这一点。

这里有两个容易忽略的前提。

1. **分母跟着目标走。** 如果只累积几批，分母就取这几批的总量。换成按有效词元求平均的语言模型损失，要数参与计算的词元，跳过被屏蔽的位置。PyTorch 的默认 MSE 对所有输出元素取平均。
2. **期间没有更新参数。** 每批都调用一次 `step()`，下一批就在新参数上求梯度了。另外，训练态 BatchNorm 会依赖批内统计量，也可能打破等价性。

## 复现与延伸

从仓库根目录运行以下命令。把 C 的标签从 −2 改成 0，两个梯度分别变成 −6 和 −4.5。此时方向相同，步幅仍有区别。

```bash
python task01/batches.py
python task01/batches.py --last-target 0
python task01/checks.py
```

[主实验代码](batches.py) · [原始记录](one_step.csv) · [绘图脚本](plot.py) · [章节自测与断点续训](checks.md) · [每一步的实验记录](../docs/experiments.md)

课程来源为 Datawhale [《深度学习笔记》](https://github.com/datawhalechina/deep-learning-notes) 的[第 1 章](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh/ch1-introduction)与[第 2 章](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh/ch2-pytorch-introduction)。实现细节可查 [PyTorch 的 MSELoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MSELoss.html) 和 [backward](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.backward.html)。
