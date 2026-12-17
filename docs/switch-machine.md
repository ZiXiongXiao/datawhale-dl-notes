# 换机器只跑一条命令

目标：**任何一台实例**（同区换机、换区新租，甚至以后换平台），只要 `git clone` + `bash bootstrap.sh` 就能跑；**代码里不用改任何 GPU 配置**。

## 一条命令

```bash
cd ~
git clone https://github.com/ZiXiongXiao/datawhale-dl-notes.git
cd datawhale-dl-notes
bash bootstrap.sh
```

已经 clone 过：

```bash
cd ~/datawhale-dl-notes && git pull --ff-only && bash bootstrap.sh
```

`bootstrap.sh` 只做四件事：

1. 探测机器：`nvidia-smi`、显存、驱动、驱动支持的 CUDA 上限、当前解释器里的 torch。
2. **能用镜像自带的 CUDA 版 torch 就一行不装**。
3. 不能用（没 torch / 装成 CPU 版）就建独立 `.venv-gpu`，按驱动支持的 CUDA 装 CUDA 版 torch。
4. 跑一次 `labs/run.py smoke` 冒烟，并把机器指纹写进 `.machine.json`（不进 git）。

最后一行会告诉你三种结果之一：`image-cuda`（镜像自带，零安装）、`venv-cuda`（新建环境）、`cpu-only`（这台上没卡）。

环境好了以后，**按机型进对应的文件夹**（见 [machines/](../machines/README.md)）：

```bash
bash machines/vgpu-48g/run.sh        # 335 / 336
bash machines/rtx4090-24g/run.sh     # 254
bash machines/vgpu-32g/run.sh        # 987
bash machines/cpu/run.sh             # 本机 / 无卡模式
```

只看不动：`bash bootstrap.sh --report`；只配环境不冒烟：`bash bootstrap.sh --skip-smoke`。

## 四台的对照表

| 机器 | SSH | GPU | 现在 |
|---|---|---|---|
| 254 机 | 控制台复制 | RTX 4090 · 24GB | 关机，**12-21 00:00** 前要保活 |
| 335 机 | `autodl-335` · 13096 | vGPU-48GB | 关机，12-29 前保活 |
| 336 机 | 控制台复制 | vGPU-48GB | 关机，12-22 前保活 |
| 987 机 | `bjb1-987` · 35519 | vGPU-32GB | 关机，12-29 前保活 |

端口会随实例重建而变化，一律以控制台「复制 SSH 登录指令」为准。

## 为什么换机不用改代码

- **不写死卡号**：`labs/run.py --device cuda` 自动用第 0 张卡；换到哪台都一样。
- **不写死精度/显存假设**：全程 FP32，24GB 和 48GB 都能跑（差别见 [gpu-plan.md 第 9 节](gpu-plan.md)）。
- **结果可复现**：`torch.manual_seed(87)` 固定，CPU/GPU 跑同一份逻辑。
- **环境由脚本重建**，不依赖「上一台手工装过什么」。

## 换机时唯一要搬的东西

| 内容 | 怎么搬 |
|---|---|
| 代码、笔记 | `git push` / `git pull` |
| 小数据（≤16 MiB 文本） | 直接进仓库，或 `--text` 指到路径 |
| checkpoint / `runs/` | 不进 git → `scp` 或网盘 |
| 大数据 | 放 `/root/autodl-tmp`，换机后重下 |

训练中断、换台机器接着跑：

```bash
# A 机：把检查点拉回本机
scp -P <端口> root@connect.bjb1.seetacloud.com:~/datawhale-dl-notes/runs/<目录>/last.pt D:\datawhale\DL\work\
# B 机：传上去继续
scp -P <端口> D:\datawhale\DL\work\last.pt root@connect.bjb1.seetacloud.com:/root/
bash server.sh train --text data/corpus.txt --resume /root/last.pt --steps 400
```

`--resume` 会校验文本 sha256，换了数据会直接拒绝，不会悄悄从零开始。

## 平台级「一步到位」：保存镜像（可选）

以后真要换区或新租，最省事的做法：在已经配好的实例上「保存镜像」，新实例直接选这个镜像。
这样连 `bootstrap.sh` 都不用跑（`git clone` 仍然要做），环境一秒到位。
注意镜像有容量配额，只保存环境，别把数据和 checkpoint 打进去。

## 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 提示「需要安装」但没装 | 当前不是 Linux | 本机用现有环境；服务器上跑 |
| 结果是 `cpu-only` | 无卡模式没有 GPU | 正常；跑 GPU 要正常开机 |
| 装完还是 CPU 版 | 装到了别的解释器 | 直接 `bash server.sh`，它会自动选 `.venv-gpu` |
| 驱动太老装不上 | 低于 CUDA 12.1 | 换镜像/换机器 |
| `.machine.json` 出现在 git status | 漏了忽略规则 | 已写进 `.gitignore`，不会提交 |

配套：[服务器环境与 GitHub 同步指南](server.md) · [GPU 实例排序与保活方案](gpu-plan.md) · [启动脚本](../server.sh)
