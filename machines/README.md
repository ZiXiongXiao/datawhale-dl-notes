# machines/：按 GPU 型号分文件夹

**为什么不是 4 份代码**：实验逻辑都在 [`labs/`](../labs/)，这四个文件夹里只有「这台机器的默认参数」和一个入口脚本。改 bug 只改 `labs/` 一处，换机器只换文件夹——两件事都不容易漏。

## 目录对照

| 文件夹 | 对应机器 | 卡 | batch | bench_batch |
|---|---|---|---|---|
| [`rtx4090-24g/`](rtx4090-24g/profile.json) | 254 机 `16494bbe83-4f5c0bc6` | RTX 4090 · 24GB | 16 | 64 |
| [`vgpu-48g/`](vgpu-48g/profile.json) | 335 机 `0c0340adb1-7482023b`、336 机 `5fb545beac-819e3f2a` | vGPU-48GB | 16 | 128 |
| [`vgpu-32g/`](vgpu-32g/profile.json) | 987 机 `4v5vvcc7kl-79d12678` | vGPU-32GB | 8 | 64 |
| [`cpu/`](cpu/profile.json) | 本机 / 无卡模式 | 无 | 8 | 32 |

## 用法

```bash
cd ~/datawhale-dl-notes
git pull --ff-only
bash machines/vgpu-48g/run.sh            # 冒烟（先验 CUDA）
bash machines/vgpu-48g/run.sh all        # 五个阶段
bash machines/vgpu-48g/run.sh bench      # 4.2M 模型计时
bash machines/vgpu-48g/run.sh train --text data/corpus.txt --steps 200
```

`run.sh` 等价于 `bash server.sh --profile machines/<型号>/profile.json`，其余用法与 [server.sh](../server.sh) 完全一样。

`bash machines/<型号>/run.sh setup` 会转去 [bootstrap.sh](../bootstrap.sh)，防止在无 GPU 时误装环境。

## profile.json 能改什么

| 字段 | 含义 |
|---|---|
| `device` | `cuda` 或 `cpu` |
| `batch` | 训练 batch（`train` / `smoke`） |
| `bench_batch` | 计时用的 batch |
| `steps` | `train` 的默认步数 |
| `threads` | CPU 线程数 |

命令行优先级最高：`--device`、`--batch`、`--bench-batch`、`--steps` 都会盖过 profile。
**做 A/B 对比时请统一在命令行写死参数**，别用各机器的默认值，否则比的是 batch 不是卡。

## 加一台新机器

1. 看它是什么卡，复制最接近的文件夹改名（例如 `machines/rtx-pro-6000/`）。
2. 改 `profile.json` 里的 `name` / `gpu` / `machines` / `notes`。
3. `bash machines/<新名字>/run.sh` 跑一次冒烟。
4. 把新机器补进上面的对照表。

## 两个注意

- **别跨型号比时间**：4090 是实体整卡，vGPU 是切分卡，同一物理卡上可能有邻居，步时会抖 20–50%。
- **比速度必须固定 `--bench-batch`**，否则 64 和 128 的差异会被当成机器差异。

## 和换机流程的关系

新机器分两步：`bash bootstrap.sh`（环境，一次性）→ `bash machines/<型号>/run.sh`（跑实验）。
完整说明见 [换机器只跑一条命令](../docs/switch-machine.md)。
