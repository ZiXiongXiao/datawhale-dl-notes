# 四个能用代码核对的问题

[回到 Task 1](README.md) · [测试代码](checks.py) · [课程原仓库](https://github.com/datawhalechina/deep-learning-notes)

## 1. 网络究竟学了什么？

助教第 1 题选 **B**。结构确定之后，神经网络可以写成 $f(x;\theta)$。训练会用样本调整参数 $\theta$，于是同一个输入在训练前后能得到不同的预测。

深度学习让多层变换一起学习有用的表示。例如要识别手写数字，笔画可以组合成弯折和闭环，闭环的位置又能帮助区分 6 和 9。只有线性层时，多层仍可合并成一次线性变换。加入非线性后，层与层的组合才有机会表示更复杂的关系。

## 2. 梯度都出来了，为什么参数还没变？

对 $L=(\theta-3)^2$，在 $\theta=5$ 处的梯度为 4。脚本先执行 `backward()`，读到的参数依旧是 5。SGD 用 0.1 的学习率执行一次 `step()` 后，参数变成 4.6，损失从 4 降到 2.56。

这个例子还能直接算出步长的影响。距最优点的偏差每步乘以 $1-2\eta$。取 $\eta=1$，参数在 5 和 1 之间来回跳，损失一直是 4。换成更复杂的函数，梯度为零也可能对应鞍点，例如 $x^2-y^2$ 在原点沿两个坐标轴弯向相反方向。

## 3. 有梯度就一定归优化器管吗？

在自定义 `nn.Module` 里，让一个 `nn.Parameter` 和一个打开 `requires_grad` 的普通张量一起参与前向计算。对输出求导后，两者分别拿到了 3 和 1 的梯度，但 `named_parameters()` 只列出 `param`。把 `model.parameters()` 交给优化器时，普通张量不在更新名单里。

同一模型调用 `eval()` 后，输出仍有梯度记录。再包上 `torch.no_grad()`，记录才关闭。前者切换 Dropout 等模块的行为，后者控制这一段前向计算是否建反向图。

## 4. 存了权重，为什么续训会走到别处？

沿用[主实验](README.md)的三条样本。Adam 学习率设为 0.1，固定整批输入，在第 4 步把状态保存到内存，第 8 步比较同一个权重。

| 跑法 | 第 8 步的 $w$ | 与连续训练的绝对差 |
| :-- | --: | --: |
| 连续跑 8 步 | 0.26868057 | 0 |
| 第 4 步恢复权重，重建 Adam | 0.15711378 | 0.11156680 |
| 同时恢复模型、Adam 状态和进度 | 0.26868057 | 0 |

只恢复权重时，Adam 的历史梯度统计和步数丢失了。这里没有随机层，也没有打乱数据。实际训练若要精确续跑，还要检查随机数状态、采样进度和学习率调度器等。

```bash
python task01/checks.py
```

题目来源为 Datawhale [第 1 章练习](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.6-exercises.qmd)与[第 2 章练习](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.8-exercises.qmd)。上面的数值由脚本在 CPU 上计算。
