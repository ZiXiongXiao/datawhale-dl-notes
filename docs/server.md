# 服务器环境与 GitHub 同步指南

适用：AutoDL 北京 B 区现有 4 台实例（单卡、Linux、root）。配套：`server.sh`、`labs/`。目标：**本机 `git push` → 服务器 `git pull` → `bash server.sh` 就能跑**。

## 0. 一步到位

```powershell
# ① 本机（Windows）：提交并推送
cd D:\datawhale\DL\datawhale-dl-notes
git add -A
git commit -m "Task 2 | ..."
git push
```

```bash
# ② 服务器（正常开机 / 有卡时）
cd ~/datawhale-dl-notes
git pull --ff-only
bash server.sh          # 1) 验证 CUDA，跑 tiny MiniGPT
bash server.sh all      # 2) 五个阶段的小实验
```

第一次用（或换了实例）：跑一次 `bash bootstrap.sh`，它自己判断要不要装 CUDA 版 torch，见 [换机器只跑一条命令](switch-machine.md)。

## 1. 第一次：把仓库拉到服务器

```bash
cd ~
git clone https://github.com/ZiXiongXiao/datawhale-dl-notes.git
cd datawhale-dl-notes
```

已经 clone 过就只做 `git pull --ff-only`。

- 代码放系统盘 `~/datawhale-dl-notes`（很小）。
- 大数据、checkpoint 放数据盘 `/root/autodl-tmp/`。
- SSH 别名已在 `~/.ssh/config`：`autodl-335`、`bjb1-987`；端口会随实例重建而变化，以控制台「复制 SSH 登录指令」为准。

## 2. 配环境（三档，从简到繁）

先看镜像自带的够不够：

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 方案 A（推荐）：用镜像自带的 PyTorch

AutoDL 选带 PyTorch 的镜像（PyTorch 2.x / CUDA 12.x）。只要上面 `torch.cuda.is_available()` 是 `True`，**什么都不用装**，直接：

```bash
bash server.sh
```

看到 `CUDA forward/backward OK` 和 `PASS smoke` 就通了。

### 方案 B：独立环境，不动镜像

```bash
bash server.sh setup    # 新建 .venv-gpu，装 torch 2.11.0+cu128（约 6–8GB 系统盘）
bash server.sh          # 之后自动优先使用 .venv-gpu/bin/python
```

- 需要驱动支持 CUDA 12.8+；控制台显示「CUDA版本 ≤ 13.2」的可以。
- 不用了：`rm -rf .venv-gpu`。
- 也可以在一条命令里指定解释器：`DL_PYTHON=/path/to/python bash server.sh`。

### 方案 C：自己装 CUDA 版 PyTorch

```bash
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
```

### 三个坑

1. **不要**直接 `pip install torch`（不带 `--index-url`）——默认会装 CPU 版，把镜像里的 CUDA 版覆盖掉。
2. `nvidia-smi` 右上角的「CUDA Version」是**驱动支持的上限**，不代表装了哪个 CUDA 版 PyTorch。以 `torch.version.cuda` 为准。
3. **无卡模式没有 GPU**：`nvidia-smi` 失败、`bash server.sh` 报「未找到可用 CUDA」都正常。要跑 GPU 必须**正常开机**。

> 版本说明：`requirements.txt` 里的 `torch==2.15.0` 是**本机 CPU 环境**用的；服务器 `server.sh setup` 装的是 cu128 的 `torch==2.11.0`（当前 cu128 源最高版本）。`labs/` 只用基础 API，两边都能跑。

## 3. 跑实验

```bash
bash server.sh                 # 默认 smoke：先验 CUDA，再跑 tiny MiniGPT
bash server.sh all             # 五个阶段（Task 1 内部用 CPU）
bash server.sh 2               # 只跑 Task 2（1–5 / smoke / bench / train）
bash server.sh bench           # 4.2M 参考模型 6 步计时
bash server.sh train --text data/corpus.txt --steps 200
bash server.sh train --text data/corpus.txt --resume runs/<...>/step-200.pt --steps 400
python labs/run.py all --device cpu   # 明确只用 CPU（不走 server.sh）
```

- `server.sh` 默认 `--device cuda`，**找不到 GPU 会直接报错退出，不会偷偷回退 CPU**；只用 CPU 请显式 `--device cpu`。
- 每次运行都会在 `runs/<UTC 时间>-随机/` 留一份 `run.log`（已在 `.gitignore` 里）。
- `bash server.sh 1`（Task 1）是 CPU·float64 复现，不需要卡。

## 4. 数据放哪、同步什么

| 内容 | 放哪 | 进 git？ |
|---|---|---|
| 代码、笔记、小数据 | `~/datawhale-dl-notes` | 是 |
| `runs/`、`*.pt`、`data/`、`.venv-gpu/` | 服务器本地 | 否（.gitignore） |
| 大数据、checkpoint | `/root/autodl-tmp/`（数据盘） | 否 |

- 训练结果拿回本机：`scp -P <端口> root@connect.bjb1.seetacloud.com:~/datawhale-dl-notes/runs/<目录>/run.log D:\datawhale\DL\work\`
- 服务器上**不要**改仓库本身要提交的内容；要改就在本机改完 push，再在服务器 `git pull --ff-only`。

## 5. 关机前

- 训练完去控制台点「关机」——按量计费是开机才扣。
- **关机不要超过 15 天**（连续关机 15 天释放实例、清空数据）→ 见 [GPU 实例选择与保活方案](gpu-plan.md)。
- 重要结果先 `git push` 或 `scp` 回来；`runs/` 不进 git。

## 6. 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `未找到可用 CUDA` | 无卡模式，或装成 CPU 版 torch | 正常开机；`python -c "import torch;print(torch.version.cuda)"` 应为 12.x |
| `nvidia-smi: command not found` | 同上 | 正常开机 |
| `PyTorch 导入失败` | 镜像没 torch | 方案 B / C |
| `git pull` 冲突 | 服务器上改过文件 | `git status` 看；服务器上 `git checkout -- .` 后 `git pull --ff-only` |
| 装完 torch 变 CPU | 被默认源覆盖 | 重装 cu128 版（方案 C） |
| 端口连不上 | 实例关机，或端口已变 | 控制台确认「运行中」并复制新 SSH 指令 |

配套：[GPU 实例选择与保活方案](gpu-plan.md) · [启动脚本](../server.sh) · [实验代码](../labs/)
