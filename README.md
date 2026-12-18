# 深度学习笔记 · PyTorch 实验记录

Datawhale 第 87 期组队学习 · [课程材料](https://github.com/datawhalechina/deep-learning-notes) · [中文在线教材](https://datawhalechina.github.io/deep-learning-notes/zh/)

## 已完成的实验

**[01　最后一批只有一个样本，梯度为什么反了？](task01/README.md)**

同样的三条数据，整批算梯度是 −2，拆成两批、把两个平均损失等权相加再除以 2，梯度变成 +1.5。换一条样本留到最后，结果又变了。[手算与实测](task01/README.md) · [代码](task01/batches.py) · [原始数据](task01/one_step.csv)

第 1、2 章九道练习题逐题答案与核对代码：[九道题](task01/checks.md)。完整的配置、命令、原始输出和结论：[实验报告](docs/experiments.md)。

## 运行实验

**[实验报告](docs/experiments.md)** · [服务器环境与 GitHub 同步指南](docs/server.md) · [实验代码](labs/) · [启动脚本](server.sh)

环境有问题时先跑 `bash bootstrap.sh`（自动判断要不要装 CUDA 版 torch，幂等），再跑 `bash server.sh` 验证单卡，`bash server.sh all` 跑五个阶段的小实验。仅用 CPU 可以运行 `python labs/run.py all --device cpu`。字符级训练用仓库自带的小语料：`bash server.sh train --text data/corpus.txt --steps 300`。后续阶段的代码用于预习，正式笔记会单独发布。

每个实验怎么配置、命令敲下去原始输出长什么样、数字拿什么核对、哪些地方改了，都写在 **[实验报告](docs/experiments.md)** 里。想复现又对不上数，先看这一篇。

## 复现 Task 1

进入仓库根目录，在已装 PyTorch 的 Python 环境中运行以下命令。所有数据都在脚本内，无需 GPU。

```bash
python task01/batches.py        # 四种分批方式各一步
python task01/checks.py         # 九道练习题，每题都有断言
python task01/plot.py           # 重绘插图，需要中文字体
```

测试环境为 Python 3.12.3、PyTorch 2.5.1+cu124，task01 全部在 CPU 上跑（float64）。用 `python -m pip install -r requirements.txt` 安装依赖。重绘插图另需 Matplotlib 和中文字体，Debian/Ubuntu 上是 `apt-get install -y fonts-wqy-zenhei`。

## 课程路线

| 阶段 | 章节 | 主题 |
| --- | --- | --- |
| [Task 1](task01/README.md) | 1、2 | 神经网络与 PyTorch 训练流程 |
| Task 2 | 3、4 | 多层感知机和优化算法 |
| Task 3 | 5、6 | 卷积神经网络和归一化 |
| Task 4 | 9、10 | Attention、Transformer 和高效注意力 |
| Task 5 | 11 | 从零实现 GPT-2 |

笔记、代码和图表由 Codex 辅助整理，实验数值来自本地运行。课程原文与配套资料请查阅 [Datawhale 原仓库](https://github.com/datawhalechina/deep-learning-notes)。
