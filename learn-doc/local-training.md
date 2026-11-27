# MiniMind 本地模型训练准备与操作步骤

本文档适用于当前 MiniMind 项目，建议先使用 mini 数据集跑通“预训练（Pretrain）→ 有监督微调（SFT）”流程。初次尝试时，暂时不需要涉及 MoE、强化学习或重新训练 Tokenizer。

## 1. 本机环境情况

当前机器检查结果：

- GPU：NVIDIA GeForce RTX 4060，8GB 显存，驱动正常
- 内存：62GB
- 磁盘：约 145GB 可用空间
- Python：3.12.3；项目参考环境为 Python 3.10.16
- PyTorch：检查时尚未安装
- 训练数据：检查时 `dataset/` 下尚无 `.jsonl` 文件

该配置适合尝试 MiniMind 的 mini 训练流程，但 8GB 显存不宜直接照搬 RTX 3090 的默认批次大小。

## 2. 创建独立 Python 环境

为减少依赖兼容问题，建议使用 Python 3.10。以下命令假设已经可以通过 `python3.10` 使用该版本：

```bash
cd /home/linux/note/minimind

python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

如果系统中没有 `python3.10`，需要先安装 Python 3.10，或者使用 Conda 创建 Python 3.10 环境。

## 3. 安装 PyTorch 和项目依赖

PyTorch 在 `requirements.txt` 中被注释，需要单独安装。当前显卡驱动可以兼容下面的 CUDA 12.4 版本：

```bash
python -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install -r requirements.txt
```

安装完成后检查 PyTorch 是否识别 GPU：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

预期输出中应包含：

```text
CUDA: True
GPU: NVIDIA GeForce RTX 4060
```

RTX 4060 支持项目默认的 `bfloat16`。对于不原生支持该类型的显卡，训练工具会回退到 `float16`，相关逻辑位于 `trainer/trainer_utils.py`。

## 4. 下载最小训练数据

打开 MiniMind 数据集页面：

- ModelScope：https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files
- Hugging Face：https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main

只需单独下载以下两个文件：

| 文件 | 大小 | 用途 |
|---|---:|---|
| `pretrain_t2t_mini.jsonl` | 约 1.2GB | 轻量预训练 |
| `sft_t2t_mini.jsonl` | 约 1.6GB | 轻量有监督微调 |

将文件放到：

```text
/home/linux/note/minimind/dataset/
```

预期目录结构：

```text
dataset/
├── pretrain_t2t_mini.jsonl
└── sft_t2t_mini.jsonl
```

初次尝试不需要下载完整版 `pretrain_t2t.jsonl` 和 `sft_t2t.jsonl`，这两份数据合计约 24GB。

Tokenizer 已包含在 `model/` 目录中。从零开始预训练时，不需要另外下载模型权重。

## 5. 启动预训练

训练脚本使用相对路径，应按照项目约定进入 `trainer/` 目录执行。

针对 8GB 显存，先使用较小的批次：

```bash
cd /home/linux/note/minimind/trainer

python train_pretrain.py \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 8
```

默认参数还包括：

- 隐藏层维度：768
- 隐藏层数量：8
- 最大序列长度：340 tokens
- 初始学习率：`5e-4`
- 预训练数据：`../dataset/pretrain_t2t_mini.jsonl`

训练成功后，权重保存为：

```text
out/pretrain_768.pth
```

这里的 `out/` 是项目根目录下的 `/home/linux/note/minimind/out/`。

## 6. 启动有监督微调（SFT）

仍在 `trainer/` 目录中运行：

```bash
python train_full_sft.py \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 8
```

该阶段默认读取上一阶段生成的 `out/pretrain_768.pth`，并使用 `dataset/sft_t2t_mini.jsonl` 作为训练数据。

默认最大序列长度为 768 tokens。如果出现显存不足，可适当减小 `--max_seq_len`。

训练成功后，权重保存为：

```text
out/full_sft_768.pth
```

## 7. 测试训练后的模型

回到项目根目录执行：

```bash
cd /home/linux/note/minimind
python eval_llm.py --weight full_sft
```

`--weight full_sft` 对应 `out/full_sft_768.pth`。

## 8. 断点保存与恢复

训练过程会在项目根目录的 `checkpoints/` 中保存完整检查点，包括模型、优化器和训练进度。

训练中断后，在原来的训练命令末尾添加：

```bash
--from_resume 1
```

例如：

```bash
cd /home/linux/note/minimind/trainer
python train_pretrain.py \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 8 \
  --from_resume 1
```

首次从零训练时不需要添加该参数。

## 9. 显存不足时的调整顺序

如果出现 CUDA out of memory，可按以下顺序调整：

1. 降低 `--batch_size`，例如改为 `1`。
2. 降低 `--max_seq_len`，减少单个样本的 token 数。
3. 关闭其他占用显存的程序，再重新启动训练。
4. 保持较小的模型配置，初次尝试不要启用 `--use_moe 1`。

梯度累积可以控制有效批次大小，但其本身不能降低单次前向计算的显存峰值，因此不能只靠增加 `--accumulation_steps` 解决显存溢出。

## 10. 训练时间预期

项目给出的 mini 数据预训练加 SFT 时间约为 2.31 小时，但这是单张 RTX 3090 上的经验估算。

RTX 4060 使用更小批次后通常会更慢，实际时间还会受到数据加载、序列长度、GPU 占用和磁盘速度等因素影响，不应按两小时作为确定预期。

## 11. 可选：使用 LoRA 做领域适配

如果目标只是让现有模型适配自己的领域数据，而不是学习完整的从零训练流程，可以选择 LoRA。

需要准备：

1. 基础 PyTorch 权重 `out/full_sft_768.pth`，可以由前述 SFT 阶段生成，也可以下载项目提供的 PyTorch 权重。
2. 符合项目多轮对话格式的 JSONL 数据。
3. 通过 `--data_path` 指定数据，通过 `--lora_name` 指定 LoRA 权重名称。

示例：

```bash
cd /home/linux/note/minimind/trainer

python train_lora.py \
  --data_path ../dataset/lora_medical.jsonl \
  --lora_name lora_medical \
  --batch_size 1 \
  --accumulation_steps 8
```

注意：`minimind-3/model.safetensors` 是 Transformers 格式，`train_lora.py` 默认不会直接读取它；默认基础权重路径是 `out/full_sft_768.pth`。

## 推荐操作顺序

1. 创建 Python 3.10 虚拟环境。
2. 安装匹配 CUDA 的 PyTorch 和项目依赖。
3. 确认 `torch.cuda.is_available()` 返回 `True`。
4. 下载两份 mini 数据并放入 `dataset/`。
5. 使用小批次运行 Pretrain。
6. 基于预训练权重运行 SFT。
7. 使用 `eval_llm.py` 验证最终模型。
8. 跑通基础流程后，再考虑 LoRA、完整数据、MoE 或强化学习。
