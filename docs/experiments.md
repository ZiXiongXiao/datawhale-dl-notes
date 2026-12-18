# 实验记录：每个实验怎么搭、怎么跑、跑出什么

[返回首页](../README.md) · [Task 1 结论页](../task01/README.md) · [服务器指南](server.md)

README 和各任务页写的是结论和数字。这一篇只记过程：用的哪台机器、什么版本、每一步参数是多少、命令怎么敲、原始输出长什么样、数字拿什么核对、哪些地方对不上。

数值来自 2026-12-18 在这台 335 机（vGPU-48GB）上的重跑，一共五份 `run.log`：两遍 `all`（`runs/20261218T061218Z-6YAbJ7` 用默认 profile，`runs/20261218T061255Z-U4GifD` 带 `vgpu-48g` profile）、两遍 `bench`（`runs/20261218T061226Z-gN28pT` 是默认 batch 32，`runs/20261218T061303Z-62glsU` 是 batch 128）、一遍 CPU 冒烟（`runs/20261218T061229Z-uK7KWT`），再加当天 12:39 留下的四份。task01 的六位小数在各轮之间完全一致。

路径提醒：这台机器把仓库放在数据盘 `/root/autodl-tmp/datawhale-dl-notes`，而 [server.md](server.md) 里的命令假设在 `~/datawhale-dl-notes`。下面的命令一律在仓库根目录执行，路径按实际位置改。

## 1. 机器和版本

先跑只读的探测，确认环境再用：

```bash
bash bootstrap.sh --report
```

实际输出（主机名里的实例 ID 换成了占位符，其余原样）：

    机器    : autodl-container-<实例 ID> / Linux x86_64
    解释器  : /root/miniconda3/bin/python3
    GPU     : NVIDIA vGPU-48GB / 49140 MiB / 驱动 580.76.05
    CUDA上限: 13.0（驱动能支持的最高版本）
    torch   : 2.5.1+cu124 / wheel CUDA 12.4 / 可用 True
    [bootstrap] 镜像自带的 torch 就能用，不安装任何东西。
    结果：image-cuda，冒烟通过

对应关系：

| 项 | 实测值 | 怎么查 |
| :-- | :-- | :-- |
| 卡 | NVIDIA vGPU-48GB，49140 MiB，算力 8.9 | `nvidia-smi`、`torch.cuda.get_device_properties(0)` |
| 驱动 | 580.76.05 | `nvidia-smi` |
| 驱动支持的 CUDA 上限 | 13.0 | `nvidia-smi` 右上角 |
| torch | 2.5.1+cu124 | `torch.__version__` / `torch.version.cuda` |
| Python | 3.12.3 | `python3 --version` |
| 线程 | `OMP_NUM_THREADS=20`，脚本里再 `torch.set_num_threads(4)` | 环境变量 + profile |

驱动报 13.0、wheel 是 12.4，这两个数不用对上：前者是驱动能支持的最高版本，后者是 PyTorch 编译时链接的版本。判断有没有卡只看 `torch.cuda.is_available()`。

顺便说一处不一致。`--report` 最后那行打印「机器指纹已写入 .machine.json」，但跑完 `ls .machine.json` 是没有这个文件的。`tools/bootstrap.py` 里写盘那段被 `if not args.report:` 包着，`--report` 模式下不执行，可最后那行 `log(...)` 在外面，照样打印。要修的是一行缩进，不过先记在这儿。

## 2. 三种入口，先弄清调的是哪一个

| 命令 | 实际执行的东西 | 有没有 run.log |
| :-- | :-- | :-- |
| `python task01/batches.py` | 单独跑脚本，CPU、float64 | 没有 |
| `python labs/run.py all --device cpu` | `labs/run.py`，不经过 `server.sh` | 没有 |
| `bash server.sh all` | `server.sh` 建 run 目录 → `labs/run.py` | 有，`runs/<UTC 时间>-随机/run.log` |
| `bash machines/vgpu-48g/run.sh all` | 上一条加上 `--profile machines/vgpu-48g/profile.json` | 有 |

`server.sh` 在调 `labs/run.py` 之前做了这些事：导出 `PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1`，`umask 077`，用 `mktemp -d runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX` 建目录，把当前 HEAD 和「Modified tracked files」写进日志头，最后用 `tee` 同时写屏幕和 `run.log`。有 `.venv-gpu/bin/python` 就自动换过去，除非显式设了 `DL_PYTHON`。

`labs/run.py` 每次开工前做四件事：

1. 按 profile 设线程数，打印 Python、torch、device。
2. `device=cuda` 时查 `torch.cuda.is_available()`，不可用直接退出，不偷偷回退 CPU。
3. 打印卡名、显存、算力，然后跑一段自检：`x = ones(16,16, requires_grad=True)`，`(x @ x).sum().backward()`，断言 `x.grad[0,0] == 32`。这个 32 是手算的：`(x@x)[i,k] = Σ_j x_ij x_jk`，对 `x_ab` 求导得到「第 a 行的和 + 第 b 列的和」= 16 + 16。能过，说明前向、反向、CUDA 三样都通了。
4. 每个阶段开始前 `torch.manual_seed(87)`，`cuda` 阶段前后 `synchronize()` 并 `reset_peak_memory_stats()`，跑完打印峰值张量显存和耗时。

种子放在循环里而不是循环外，所以 `all` 和单独跑 `bash server.sh 2` 得到的数一样。

第 1 段是唯一不用卡的一段：`run.py` 里 `cuda = device.type == "cuda" and key != "1"`，第 1 段固定用 `subprocess` 在 CPU 上跑 `task01/batches.py` 和 `task01/checks.py`，日志里也就没有那两行显存和「CUDA forward/backward OK」。

## 3. 实验一：不等长批次，梯度为什么会反

### 3.1 数据、模型、优化器

| 项 | 值 | 为什么这么定 |
| :-- | :-- | :-- |
| 输入 x | `[1.], [2.], [3.]` | 只有一个特征，方便把梯度写成一个数 |
| 标签 y | `1, 4, -2` | 前两条拟合同一条直线，第三条故意反着来 |
| 模型 | `nn.Linear(1, 1, bias=False)` | 去掉偏置后整张网络只有一个参数 w |
| 初始化 | `nn.init.zeros_` | 从 w=0 出发，手算的每一项都能对着数字看 |
| 前向 | ŷ = w·x | 没有激活，平方误差对 w 的导数是 `2(wx-y)x` |
| 损失 | `nn.MSELoss()` 默认 mean | 对 batch×1 个输出元素取平均 |
| 优化器 | `SGD(lr=0.1)`，无动量、无 weight decay | 步长就是「−0.1 × 梯度」，好核对 |
| 批大小 | 3 / 2 / 1 | 三种分批方式 |
| DataLoader | `shuffle=False, drop_last=False` | 顺序固定；`drop_last=False` 才会出现长度为 1 的末批 |
| 更新次数 | 1 | 四种分组都只 `step()` 一次 |
| 精度 | float64 | 断言用 `atol=1e-12`，float32 的梯度本身只精确到 1e-7 量级，过不了 |
| 线程 | 1 | 三个样本的小运算，多线程反而更慢 |
| 种子 | 17 | 这个脚本其实用不上：数据写死、初始化 0、没有随机层。写它是和 `checks.py` 保持一致 |

### 3.2 四个分组在代码里怎么写

`one_step(data, batch_size, average)` 是唯一的入口。三种分组共用同一份数据和同一个起点，区别只在 `loss` 乘的权重：

```python
for xb, yb in loader:
    loss = mse(model(xb), yb)
    weight = 1 / len(loader) if average == "batches" else len(xb) / len(data)
    (loss * weight).backward()
```

`backward()` 在循环里，`step()` 在循环外，所以四批梯度累加在 `.grad` 上，只更新一次。`weight` 的分母是 `len(data)` 而不是 `len(xb)`，因为这次更新覆盖的是整个数据集，每条样本在目标函数里的占比应该按总量算。

循环结束后有一行 `assert model.weight.item() == 0.0`。这是精确比较，不是近似：只要 `step()` 还没执行，w 就必须还是 0。这条断言比读文档可靠，它同时证明了「梯度是 backward 写进 .grad 的，参数没动」。

### 3.3 结果和手算对照

每条样本在 w=0 处的梯度：

| 样本 | x | y | 初始平方误差 | 梯度 2(wx−y)x |
| :-- | --: | --: | --: | --: |
| A | 1 | 1 | 1 | −2 |
| B | 2 | 4 | 16 | −16 |
| C | 3 | −2 | 4 | +12 |

实测输出：

    Initial sample MSE = 7.000000
    full                         grad=-2.000000  w=+0.200000  MSE=6.786667
    2+1, equal batch weight      grad=+1.500000  w=-0.150000  MSE=7.405000
    2+1, sample weight           grad=-2.000000  w=+0.200000  MSE=6.786667
    1+1+1, equal batch weight    grad=-2.000000  w=+0.200000  MSE=6.786667

四行都能手算出来：

- 整批：`(−2−16+12)/3 = −2`。脚本里另外算了一遍 `-2 * (x*y).mean()`，`mean(x*y) = (1+8−6)/3 = 1`，也是 −2。两条独立路径对上，才说明 autograd 没算错。
- 2+1 等权：第一批 `(−2−16)/2 = −9`，第二批 `+12`，再平均 `(−9+12)/2 = +1.5`。
- 2+1 按样本数加权：`−9 × 2/3 + 12 × 1/3 = −2`。和整批逐位相等。
- 1+1+1 等权：`(−2−16+12)/3 = −2`，也和整批相等。

更新后的 w 是「0 减 0.1 倍梯度」，于是 0.2 和 −0.15。全体 MSE 用解析式核对：`MSE(w) = mean((wx−y)²) = (14/3)w² − 2w + 7`，代进去 `w=0.2` 得 6.786667，`w=−0.15` 得 7.405。和打印出来的六位小数一致。

这也是 `plot.py` 里那条抛物线 `7 - 2*w + 14*w*w/3` 的来历。

### 3.4 换顺序：让 B、A 也各当一次末批

`run()` 末尾再跑三次，每次只改样本顺序：

    Position of the final sample (1-based) | equal batches | equal samples
                                       3  |     +1.500000 |     -2.000000
                                       2  |     -5.500000 |     -2.000000
                                       1  |     -2.000000 |     -2.000000

B 留最后：第一批 A、C，梯度 `(−2+12)/2 = 5`，第二批 −16，等权 `(5−16)/2 = −5.5`。A 留最后：第一批 B、C，`(−16+12)/2 = −2`，第二批 −2，等权 `(−2−2)/2 = −2`，和整批恰好相同。按样本数加权时三种顺序都是 −2，因为「每批梯度乘批大小再求和、除以总样本数」和切法无关。

这组结果说明的是一件不太舒服的事：只跑「A 留最后」这一种顺序，测试会显示「等权也没问题」，问题被掩盖掉。三个顺序都得跑。

### 3.5 脚本里那几个断言

复现靠的是断言，不是靠眼睛比对数。`batches.py` 里有四条：

1. 整批梯度必须等于 `-2 * (x*y).mean()`，`abs_tol=1e-12`。这是不经过 autograd 的独立算法。
2. 按样本加权、1+1+1 两种结果必须和整批 `assert_close(rtol=0, atol=1e-12)`，逐位相同，不是「差不多」。
3. 参考数据下，2+1 等权必须是 +1.5，且「整批后 MSE < 初始 7 < 两批等权后 MSE」。这条只对这组数成立，换了数据会失败，这正是它该做的事。
4. 三种顺序下，按样本加权都必须等于整批的梯度。

第 1、2、4 条是数学恒等式，换数据也成立；第 3 条是这组数据特有的结论。混在一起写容易让人以为所有断言都那么「牢」，分开看才清楚哪条在守结论、哪条在守实现。

### 3.6 把 C 的标签改成 0 再看一次

```bash
python task01/batches.py --last-target 0
```

输出：

    Initial sample MSE = 5.666667
    full                         grad=-6.000000  w=+0.600000  MSE=3.746667
    2+1, equal batch weight      grad=-4.500000  w=+0.450000  MSE=3.911667
    2+1, sample weight           grad=-6.000000  w=+0.600000  MSE=3.746667
    1+1+1, equal batch weight    grad=-6.000000  w=+0.600000  MSE=3.746667

手算：`mean(x*y) = (1+8+0)/3 = 3`，整批梯度 −6；C 的梯度是 `2(0−0)×3 = 0`，所以第一批仍是 −9，等权 `(−9+0)/2 = −4.5`。MSE 解析式代 `w=0.6` 得 3.746667，代 `w=0.45` 得 3.911667。

这一步的作用是划清结论的边界。方向反不反，取决于最后一条样本把梯度往哪边拉；换成 0 以后方向一致，但步幅只有整批的 75%，还是不对。所以准确的说法是「不等权会改变目标函数，方向可能反、步幅一定偏」，而不是「不等权一定会反」。

### 3.7 checks.py 的四道题怎么搭

**(1)** `L = (θ−3)²`，θ 从 5 出发，SGD lr=0.1。`backward()` 之后读到的 θ 还是 5、梯度是 4；`step()` 之后 θ=4.6，损失 4 → 2.56。断言写死这两个数，顺便证明「参数是 step 改的」。

**(2)** 自定义模块 `Scale`：一个 `nn.Parameter(2.)`，一个 `torch.tensor(1., requires_grad=True)`，前向是 `param*x + tensor`，输入 x=3。求导后两个都拿到梯度（3 和 1），但 `named_parameters()` 只返回 `['param']`。把 `model.parameters()` 交给优化器，第二个张量就不在更新名单里。这一题配了 `eval()` 和 `no_grad()` 的对照：`eval()` 之后输出仍然 `requires_grad=True`，再套 `no_grad()` 才关掉。前者换的是 Dropout、BN 的行为，后者管的是建不建反向图。

**(3)** 续训那题用的是同一组三条样本，Adam 学习率 0.1，整批固定输入，没有随机层，也没有打乱。流程是：连续训练 4 步 → 把 `model.state_dict()` 和 `optimizer.state_dict()` 连同 `step=4` 存进 `BytesIO`（内存里，不落盘）→ 接着再跑 4 步到第 8 步，记下 0.26868057 → 新建模型，只 `load_state_dict` 权重，重跑 4 步得 0.15711378 → 再新建一次，权重和优化器状态都恢复，得 0.26868057。

差别 0.11156680 全部来自 Adam 的 `exp_avg`、`exp_avg_sq` 和 `step` 计数。挑第 4 步存档是因为这时两个矩估计已经积累了几步梯度，丢掉的后果最明显；存档太早，差别会被初始状态掩盖。

断言是 `isclose(ref, w, abs_tol=1e-12) == restore_opt`，两个方向都测了：恢复优化器必须完全一致，不恢复必须不一致。只测前一半的话，代码把 `optimizer.state_dict()` 清空也能过。

`torch.save` 到 `BytesIO` 而不写文件，是为了避免测试在仓库里留下 `.pt`（`.gitignore` 里也挡了）。`torch.load(..., weights_only=True)` 是现在的默认要求，不加会报警告。

### 3.8 图怎么来的

`plot.py` 读 `one_step.csv` 里的 `w_after` 和 `sample_mse_after` 两个点，曲线用解析式画，横轴取 −0.225 到 0.43，纵轴 6.70 到 7.70。标题、注记、颜色都是手调的常量，和数值无关。

它在有中文字体时才跑得动。这台机器 `fc-list :lang=zh` 是空的，于是：

    $ python3 task01/plot.py
    Plot requires a Chinese font, e.g. Noto Sans CJK SC.
    exit=1

`loss.png` 是在本机 Windows 上生成的。服务器上要重绘，得先装 `fonts-noto-cjk`，否则这条命令是白跑一趟。README 里写「重绘插图另需 Matplotlib、NumPy 和中文字体」，指的就是这个。

## 4. 实验二到五（labs）

这四段的共同点：数据全是脚本现造的合成数据，不下载、不读盘；每个阶段开头重设 `manual_seed(87)`；都带断言，不是只打印。它们在 CPU 上也能跑，`--device cpu` 只是把张量放到 CPU。

### 4.1 Task 2：XOR，有非线性和没有非线性

数据是四个点 `(−1,−1), (−1,1), (1,−1), (1,1)`，标签 `0,1,1,0`，就是异或。网络 `Linear(2,8) → 激活 → Linear(8,2)`，全批 4 个点，交叉熵，跑 200 步，四个组合各跑一次：激活用 `Identity` 或 `Tanh`，优化器用 `SGD lr=0.2` 或 `Adam lr=0.03`。每次开跑前重设一次种子，保证四种组合的初始权重相同。

    Identity SGD lr=0.2, loss=0.693147, train=2/4
    Identity Adam lr=0.03, loss=0.693147, train=2/4
    Tanh SGD lr=0.2, loss=0.020027, train=4/4
    Tanh Adam lr=0.03, loss=0.000785, train=4/4

0.693147 就是 ln 2，两类各半。两层线性中间夹 `Identity`，合起来还是一个 2×2 的线性映射，XOR 线性不可分，只能停在「都猜一半」。加上 Tanh 之后能分对，SGD 停在 0.020027，Adam 停在 0.000785。断言只写了两条：`Identity` 必须小于 4/4，`Tanh + Adam` 必须 4/4；中间两格只记录不判定，因为 Tanh+SGD 能不能分对取决于步数和初始化。

`Elapsed: 1.06s` 这个数有点扎眼：800 次更新、每次 4 个样本，用不了任何算力。时间基本都花在 kernel 启动上（每步十几个小 kernel，每次 1.3 ms 左右），不是计算。

### 4.2 Task 3：条纹 CNN 和 BatchNorm

`stripes(n)` 造 16×16 单通道图：先 `0.13 * randn` 铺噪声，标签取「序号模 2」，位置在 `[2, 13)` 里均匀取，标签 0 画一条两像素高的横条，标签 1 画一条两像素宽的竖条。训练 128 张，验证 64 张，两次调用是连续的，所以验证集是新造的一批，不是训练集的切片。

网络是 `Conv2d(1,8,3,padding=1,bias=False) → BatchNorm2d(8) → ReLU → AdaptiveAvgPool2d(1) → Linear(8,2)`，Adam lr=0.03，60 步，每步从 128 张里随机抽 32。

    held-out synthetic images: 64 / 64
    first image max abs change: BN(train) 4.620878, BN(eval) 0.000000, GN 0.000000

后半段那个扰动才是这个实验的重点：取验证集前 4 张，复制两份，后 3 张整体加 2（亮度），把两份都过一遍卷积（不经过池化和分类头），再比较第 0 张的归一化输出。第 0 张自己没改，卷积又是无偏置的，所以两份的卷积输出逐元素完全相同；能变的只有归一化那一步。

- `BN(train)` 用当前批的均值和方差，同批另外 3 张变亮把统计量拉走了，第 0 张的输出跟着变，最大绝对差 4.620878。
- `BN(eval)` 用训练时累计的 `running_mean` / `running_var`，与当前批无关，差 0。
- `GroupNorm(2,8)` 按单样本分组归一化，也与同批别人无关，差 0。

三条断言对应这三个数：`> 1e-3`、`< 1e-6`、`< 1e-6`。和 Task 1 是同一类问题：梯度、归一化里混进了「这一批」的量，批次怎么切就不再无关紧要。

### 4.3 Task 4：分块 softmax 和因果掩码

`q, k, v` 形状 `(3, 2, 4, 96, 32)`，float64，含义是 batch 3、头 2、序列 96、每头 32 维。参考值是整段算的 `softmax(qkᵀ/√32)v`。

`online_attention` 按块累加：维护每行的当前最大值 `m`、分母 `den`、加权和 `num`，来了新块先算 `new_m = max(m, 块内最大)`，再把旧结果乘 `exp(m − new_m)` 缩回来。块大小取 7、16、48，7 和 96 不整除（`96 = 13×7 + 5`），故意让最后一块短。

    chunk 7, max abs error=8.882e-16
    chunk 16, max abs error=1.110e-15
    chunk 48, max abs error=8.882e-16
    causal=False, change in prefix=3.551884
    causal=True, change in prefix=0.000000

误差在 1e-15 附近，就是 float64 的舍入量级，断言用 `rtol=1e-11, atol=1e-12`。因果那一段是：把 v 的第 48 位之后整体加 5，比较前 48 个位置的输出。不加掩码时前缀输出变了 3.551884，加了掩码后是 0。断言写成 `(diff < 1e-10) == mask`，两个方向都验，避免「掩码关掉也能过」。

这段只核对前向数学，不测速度。真正的 flash attention 省的是显存和 HBM 读写，用 PyTorch 写的这个循环反而更慢，所以不拿它做性能对比。

### 4.4 Task 5：tiny MiniGPT

语料是「春风吹过山谷，溪水流向大海。」重复 30 遍，420 个字符，14 个不重复的字，字符级词表就是这 14 个。context 取 16，`unfold(0, 17, 1)` 得到 404 个训练窗。

模型 `MiniGPT(vocab=14, context=16, width=32, layers=2, heads=4, dropout=0)`，脚本打印 26432 个参数。词嵌入和输出头共享权重（`head.weight = token.weight`），脚本里用 `assert` 查了这层绑定，因为抄漏一行会让参数量对不上，却不会报错。

训练 80 步，batch 从 profile 来（`vgpu-48g` 是 16），AdamW lr=0.005，每步随机抽窗。生成是贪心的：拿序列前 2 个字做提示，一次接一个字，接满 12 个。

    == 5 ==
    tiny model, parameters: 26432
    80 steps, batch=16, T=16, train time=0.300s, loss 2.6463 -> 0.0109
    greedy completion: 春风吹过山谷，溪水流向大海。
    Peak tensor memory: 18.6 MiB
    Elapsed: 0.308s

初始损失 2.6463 约等于 ln 14 = 2.6391，也就是还没学会时「均匀猜 14 个字」。断言是「末步损失小于首步的 0.1 倍」，外加权重绑定那条。

同一段用默认 batch=8 跑（不带 profile）是 `loss 2.6444 -> 0.0138`，0.373s。这两个 loss 不能直接比，抽到的窗口不一样；只能说都收敛到 0.01 量级。

### 4.5 bench：4.2M 模型单步计时

模型是 `MiniGPT(4096, 128, 256, 4, 4, 0.1)`，也就是词表 4096、上下文 128、宽 256、4 层 4 头、dropout 0.1，实测 4240896 个参数。输入是随机 token，不读数据。AdamW lr=3e-4，betas=(0.9, 0.95)，weight decay 0.1，跑 6 步。

第一步单独列出来，因为它包含 CUDA 初始化、cuBLAS 选 kernel，0.22 秒，不具代表性；统计的是后 5 步的中位数。

`vgpu-48g` profile（bench_batch=128）：

    step 1: 0.2265s, loss=8.3663
    step 2: 0.0197s, loss=8.3619
    ...
    step 6: 0.0192s, loss=8.3513
    212975 tokens/s (synthetic FP32)
    median=0.0192s, 2000-step estimate=0.6 minutes (excluding evaluation and I/O)
    Peak tensor memory: 2183.0 MiB

不带 profile（bench_batch=32）：

    step 1: 0.2252s, loss=8.3666
    step 2: 0.0067s, loss=8.3666
    ...
    median=0.0058s
    701599 tokens/s
    Peak tensor memory: 594.4 MiB

loss 停在 8.36 附近，比 ln 4096 = 8.318 高一点点。也就是说 6 步之后模型还停在「均匀猜 4096 个 token」的位置，本来就是为了测速度，不指望它学到什么。

**先说要小心的地方。**我一开始拿这两份输出比，觉得「batch 32 比 batch 128 快 3 倍多，是不是 profile 配错了」。其实比的是不同的东西：batch 128 每步处理 16384 个 token，batch 32 只处理 4096 个。按 token 算，前者 853k tokens/s，后者 706k tokens/s，还是 128 快一些。

**再说 tokens/s 那行的算法。**`minigpt.py` 里写的是 `4096/med`，4096 是 `bench_batch × context = 32 × 128`，只在 bench_batch=32 时成立。batch=128 时每步实际是 16384 个 token，打印出来的 212975 少算了 4 倍，真值约 85 万。这一处没改：旧 `run.log` 里记的就是这个数，改了就对不上。要改的话，把 `4096/med` 换成 `batch*128/med`，并且把旧数当历史记录看。

**算力核对。**按 6N·T 粗估，N=4.24M，T 是每步 token 数：batch 128 每步 417 GFLOP，0.0192 秒对应 21.7 TFLOPS，约是这张卡 FP32 峰值 82.58 TFLOPS 的 26%；batch 32 每步 104 GFLOP，0.0058 秒对应 18 TFLOPS，22%。这个模型太小，FP32 只用到两成多的算力，瓶颈在访存和 kernel 启动，换张卡也不会有数量级的差别。

**抖动。**同一配置两轮跑下来，中位数 0.0197 和 0.0192，差 2.5%。vGPU 是切分卡，邻居一忙步时就会跳。所以只报中位数，不当成机器基准。

## 5. 一次跑完

从仓库根目录：

```bash
python task01/batches.py                    # 4.1 s 左右，纯 CPU
python task01/batches.py --last-target 0
python task01/checks.py
bash bootstrap.sh --report                  # 环境对不对
bash machines/vgpu-48g/run.sh all           # 五个阶段，约 6 s
bash machines/vgpu-48g/run.sh bench         # 4.2M 模型计时，约 1 s
```

各阶段的耗时（这台机器，`vgpu-48g`）：

| 阶段 | 内容 | Elapsed | 峰值张量显存 |
| :-- | :-- | --: | --: |
| 1 | `batches.py` + `checks.py`（CPU） | 4.13 s | 无（不用卡） |
| 2 | XOR 四组 | 1.06 s | 17.3 MiB |
| 3 | 条纹 CNN | 0.30 s | 18.0 MiB |
| 4 | 分块注意力 | 0.10 s | 19.8 MiB |
| 5 | tiny MiniGPT | 0.31 s | 18.6 MiB |
| bench | 4.2M 模型 6 步 | 0.89 s | 2183.0 MiB |

看到最后的 `PASS all` 就算跑通了。每一步都有断言，断言失败会带 traceback 直接退出，不会只打印一行红字。

## 6. 没跑的部分

- `train_text.py`（`bash server.sh train --text ...`）没跑：它要一份至少 1024 字符、2 到 8192 个不同字符的 UTF-8 文本，仓库里没有 `data/`。配置抄在这儿，以后跑的时候照着对：vocab 取字符集，`context=64`，`width=128`，2 层 4 头，dropout 0，AdamW lr=1e-3，batch 8，训练窗步长 1，验证窗步长 64 取 8 个，每 50 步存一次 `last.pt`（先写 `last.pt.tmp` 再 `replace`），存档里带 `step`、`rng` 状态和文本的 sha256。`--resume` 会先比 sha256，文本变了直接拒绝，不会悄悄从零开始。
- 254（4090）、336、987 都没开机，跨卡对比没做。那张 4090 与 vGPU-48GB 的对比倍数，是按公开规格算的，不是在这台机器上测出来的。

## 7. 对不上的地方

按发现顺序列，都没改，先记下来：

1. `--report` 最后两行都不准：打印「机器指纹已写入 .machine.json」，实际没写（`if not args.report` 只包住了写盘，没包住打印）；同时打印「冒烟通过」，其实 `--report` 会把 `skip_smoke` 设成真，冒烟根本没跑。已确认：跑完 `ls .machine.json` 不存在。
2. `bench` 的 `tokens/s` 把分母写死成 4096，只有 bench_batch=32 时对，见 4.5。
3. 335 机没有中文字体，`python task01/plot.py` 直接 `exit=1`，`loss.png` 只能在有字体的机器上重绘。
4. 版本号有三个：`requirements.txt` 写 `torch==2.15.0`（作者本机 CPU 环境），这台机器镜像是 2.5.1+cu124，`server.sh setup` 装的是 2.11.0。不是冲突，但读的时候容易以为是同一件事。
5. 仓库实际在 `/root/autodl-tmp/datawhale-dl-notes`，`docs/server.md` 的 `cd ~/datawhale-dl-notes` 在这台机器上会失败。
6. 旧 `run.log` 开头有 `libgomp: Invalid value for environment variable OMP_NUM_THREADS`，这次重跑没有。多半是当时那个环境里 `OMP_NUM_THREADS` 被设成了空串，和数值无关；现在的值是 20，脚本里又会 `set_num_threads(4)`。
7. `run.py` 的 `smoke` 和 `5` 指向同一个 `small_run`，日志里两段输出一模一样，看的时候别以为是两次不同的实验。
