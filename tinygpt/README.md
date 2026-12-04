# 极简语言模型训练方案

> 对应学习路线：[第二阶段：Tokenizer 与训练数据](../learn-doc/learning-roadmap.md#3-第二阶段tokenizer-与训练数据) · [第三阶段：模型架构与前向计算](../learn-doc/learning-roadmap.md#4-第三阶段模型架构与前向计算) · [第四阶段：预训练与 Base Model](../learn-doc/learning-roadmap.md#5-第四阶段预训练与-base-model) · [第五阶段：SFT 与后训练体系](../learn-doc/learning-roadmap.md#6-第五阶段sft-与后训练体系)

本文记录一个以“完整跑通训练流程”为目标、完全不追求最终模型能力的极简实验方案。方案保留 Tokenizer、因果 Transformer、预训练、监督微调、checkpoint 和自回归生成，不追求通用对话能力。

实验代码计划放在独立的 `tinygpt/` 目录中，从零实现与 MiniMind 结构等价的模型，不导入或修改现有模型、数据集和训练代码。

文中源码路径均相对于项目根目录。**当前只完成方案设计和参数量核算；`tinygpt/` 代码尚未创建，完整训练、权重保存和生成实验尚未执行。**

## 1. 实验目标与边界

目标不是训练一个有实用能力的助手，而是验证以下闭环：

```text
文本语料
→ Tokenizer 编码
→ input_ids 与错位 labels
→ 模型前向计算
→ 下一 Token 交叉熵损失
→ 反向传播与参数更新
→ checkpoint 保存与重新加载
→ 自回归生成
→ Tokenizer 解码为文本
```

如果还希望演示“预训练 → 指令微调 → 对话生成”，则在此基础上增加一次小规模有监督微调（Supervised Fine-Tuning，SFT）。严格来说，SFT 不是训练语言模型的必要环节，但可用于演示 Base Model 到对话模型的流程。

本实验不引入混合专家（Mixture of Experts，MoE）、分组查询注意力（Grouped-Query Attention，GQA）、LoRA、知识蒸馏、DPO、PPO、GRPO、工具调用和分布式训练。

实施时按“每一步独立验证，通过后再继续”的顺序推进，不一次性写完所有代码。

## 2. 独立文件组织

只新增一个顶层 `tinygpt/` 目录，不向现有 `model/`、`dataset/`、`trainer/` 中添加实验文件：

```text
minimind/
├── model/                       # 原有内容，不动
├── dataset/                     # 原有内容，不动
├── trainer/                     # 原有内容，不动
├── learn-doc/                     # 原有通用学习文档，不动
│
└── tinygpt/                     # 本实验唯一新增的主目录
    ├── __init__.py              # Python 包标记，不放训练逻辑
    ├── config.py                # 模型配置及参数校验
    ├── model.py                 # 从零实现 Transformer
    ├── tokenizer.py             # 259 词表的字节 Tokenizer
    ├── dataset.py               # 预训练、SFT 数据和 labels
    ├── trainer.py               # 通用训练循环与 checkpoint
    ├── train.py                 # pretrain/SFT 统一命令入口
    ├── generate.py              # 加载权重并自回归生成
    ├── README.md                # 本文档：方案、步骤、命令和实验记录
    ├── .gitignore               # 只忽略本实验的 runs/
    │
    ├── data/                    # 很小的玩具语料，可纳入 Git
    │   ├── pretrain.jsonl
    │   └── sft.jsonl
    │
    └── runs/                    # 训练生成，不提交 Git
        ├── pretrain.pt
        └── sft.pt
```

`tinygpt/.gitignore` 只需：

```gitignore
runs/
```

根目录已有 `__pycache__/` 和 `*.pyc` 规则，不需要修改根目录 `.gitignore`。

各模块职责如下：

| 文件 | 职责 |
|---|---|
| `config.py` | `TinyGPTConfig`、参数检查和配置序列化 |
| `model.py` | RMSNorm、单头因果注意力、SwiGLU、Block、完整模型 |
| `tokenizer.py` | UTF-8 字节与 Token ID 的双向转换 |
| `dataset.py` | JSONL 读取、编码、Padding、预训练和 SFT 标签 |
| `trainer.py` | 训练循环、AdamW、梯度裁剪、日志和 checkpoint |
| `train.py` | 解析 pretrain/SFT 参数并调用通用训练流程 |
| `generate.py` | 加载 checkpoint，执行 greedy decoding 并解码文本 |

新代码只允许形成以下内部依赖：

```text
train.py
  → trainer.py
      → dataset.py → tokenizer.py
      → model.py   → config.py

generate.py
  → model.py
  → tokenizer.py
```

不出现以下导入：

```python
from model.model_minimind import ...
from dataset.lm_dataset import ...
from trainer.trainer_utils import ...
```

统一使用 `python -m` 从仓库根目录运行，不修改 `sys.path`。实现只使用当前环境已有的 PyTorch 和 Python 标准库，不新增依赖，也不修改 `requirements.txt`。

## 3. 推荐模型配置

从零实现一个 Decoder-only 因果 Transformer，将其缩减为一层、单头、32 维隐藏状态。结构与 MiniMind 的对应模块保持等价，但代码和配置类完全独立。

| 配置 | 数值 |
|---|---:|
| 词表大小 `V` | 259 |
| 隐藏维度 `d` | 32 |
| Transformer 层数 `L` | 1 |
| Query 注意力头数 | 1 |
| Key/Value 注意力头数 | 1 |
| 前馈神经网络中间维度 `F` | 64 |
| 最大上下文长度 `T` | 64 |
| 前馈网络 | 普通 Dense SwiGLU |
| 位置编码 | 旋转位置编码（Rotary Position Embedding，RoPE） |
| Embedding / LM Head | 共享权重 |
| Dropout | 0 |
| Linear bias | 不使用 |
| MoE | 不使用 |

`config.py` 中定义：

```python
@dataclass
class TinyGPTConfig:
    vocab_size: int = 259
    hidden_size: int = 32
    num_layers: int = 1
    num_heads: int = 1
    ffn_hidden_size: int = 64
    max_seq_len: int = 64
    dropout: float = 0.0
```

配置类同时负责：

- 检查 `hidden_size % num_heads == 0`。
- 提供 `head_dim` 派生属性。
- 检查词表、层数、头数和序列长度为合法正数。
- 在配置与字典、JSON 之间转换，供 checkpoint 使用。

前向数据流为：

```text
Token IDs
→ Token Embedding
→ 1 × Transformer Block
   ├─ RMSNorm → 单头因果自注意力 → 残差连接
   └─ RMSNorm → SwiGLU FFN → 残差连接
→ 最终 RMSNorm
→ 与 Embedding 共享权重的 LM Head
→ 下一 Token logits
```

即使只有一层和一个注意力头，该模型仍然具有 Embedding、因果注意力、前馈神经网络（Feed-Forward Network，FFN）、归一化、残差和语言模型输出头，适合观察完整训练过程。

## 4. 词表设计

### 4.1 第一版：259 个 Token 的 UTF-8 字节词表

使用 256 个原始字节值，加 PAD、BOS、EOS 三个特殊 Token：

```text
V = 256 + 3 = 259
```

映射方式：

| ID | 含义 |
|---|---|
| 0 | PAD |
| 1 | BOS |
| 2 | EOS |
| 3～258 | 原始字节值加 3 |

这种方式不需要训练字节对编码（Byte Pair Encoding，BPE）分词器，并且可以无损覆盖任意 UTF-8 中文、英文、符号和代码，不会出现无法表示的未收录字符。

代价是序列更长：常见汉字的 UTF-8 编码通常占 3 个字节，因此 64 Token 的上下文大约只能容纳二十来个汉字。减少词表会降低 Embedding 和 logits 开销，但不保证训练总计算量一定下降，因为注意力计算会随序列长度增长。

第一版固定使用该词表，并保证：

```text
config.vocab_size == tokenizer.vocab_size == 259
```

不读取原 `model/tokenizer.json`，也不复用原有 6400 词表模型的 Embedding、LM Head 或完整训练权重。

### 4.2 后续可选：小型 BPE

如果后续希望增加 BPE 学习环节，可以再实现 320 或 512 词表的 ByteLevel BPE。它不属于第一轮实现范围。

| 词表方案 | 词表大小 | 同一模型的参数量 | 特点 |
|---|---:|---:|---|
| 原始 UTF-8 字节 | 259 | 18,688 | 最简单，无须训练 BPE，但序列最长 |
| 小型 ByteLevel BPE | 320 | 20,640 | 保留分词器训练，合并规则很少 |
| 小型 ByteLevel BPE | 512 | 26,784 | 仍然极小，中文序列相对更短 |

不能只把模型的 `vocab_size` 改小后继续直接使用原 Tokenizer，否则可能产生超出 Embedding 范围的 ID。更换词表后，原模型权重也不能直接复用。

当前仓库的 BPE 训练入口位于 `trainer/train_tokenizer.py:45`，默认词表大小位于 `trainer/train_tokenizer.py:9`，仅供后续对照，不属于独立 `tinygpt/` 的依赖。

## 5. 参数量计算

以下计算口径与当前 MiniMind 实现一致，包含 Block 内 RMSNorm、Q/K RMSNorm 和最终 RMSNorm。对照实现见 `model/model_minimind.py:93-103`、`model/model_minimind.py:134-189` 和 `model/model_minimind.py:244-301`。

对于 `L=1`、单头、`head_dim=d` 的本方案：

```text
P = Vd + 4d² + 3dF + 5d
```

各项含义如下：

| 部分 | 计算 | 参数量 |
|---|---:|---:|
| Token Embedding | `V × d = 259 × 32` | 8,288 |
| Q/K/V/O 投影 | `4 × d² = 4 × 32²` | 4,096 |
| SwiGLU FFN | `3 × d × F = 3 × 32 × 64` | 6,144 |
| Block 的两个 RMSNorm | `2 × d` | 64 |
| Q/K 两个 RMSNorm | `2 × d` | 64 |
| 最终 RMSNorm | `d` | 32 |
| LM Head | 与 Embedding 共享权重 | 0 |
| **总计** | `8,288 + 4,096 + 6,144 + 64 + 64 + 32` | **18,688** |

因此推荐配置的总参数量为：

```text
18,688 = 18.688K ≈ 0.0187M
```

RoPE 的 sin/cos 表通过 buffer 保存，不是可训练参数，所以上下文长度不进入上述参数量公式。输入 Embedding 与输出 LM Head 共享同一个参数对象，不重复计数。当前 MiniMind 中对应配置位于 `model/model_minimind.py:60`，绑定位于 `model/model_minimind.py:289-290`。

如果继续压缩为 `V=128、d=16、F=32、L=1、单头`，同一结构只有 **4,688 个参数**。但该词表只适合字符种类固定的玩具语料，不作为本实验的默认选择。

## 6. 分步实施方案

### 6.1 第一步：建立目录和配置

1. 创建第 2 节列出的 `tinygpt/` 目录。
2. 先实现 `config.py` 和空的 `__init__.py`，其他文件随实现逐步补充。
3. 添加 `tinygpt/.gitignore`，忽略 `runs/`。
4. 验证合法配置可以创建，非法配置会明确报错。
5. 确认此阶段没有导入原仓库的模型或训练模块。

完成标准：配置创建、属性计算和序列化可用，原仓库文件没有变化。

### 6.2 第二步：实现字节 Tokenizer

在 `tokenizer.py` 中实现 `ByteTokenizer`：

```text
PAD = 0
BOS = 1
EOS = 2
原始字节 b → Token ID b + 3
```

提供：

```python
vocab_size = 259
encode(text, add_special_tokens=True) -> list[int]
decode(token_ids) -> str
```

行为约定：

- `encode()` 将文本转换为 UTF-8 字节，按需添加 BOS/EOS。
- `decode()` 忽略 PAD/BOS/EOS，将剩余 ID 减 3，收集为字节后统一解码。
- 对生成中可能出现的不完整 UTF-8 字节，最终解码使用 `errors="replace"`。
- 不训练 BPE，不读取原 Tokenizer，也不需要保存 Tokenizer 文件。

完成标准：

```python
texts = ["你好", "hello", "你好，世界！", "123", "🙂"]

for text in texts:
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert all(0 <= token_id < 259 for token_id in ids)
```

中文、英文、标点、数字和 emoji 都能往返还原后再继续。

### 6.3 第三步：从零实现模型

在 `model.py` 中只依赖 PyTorch，实现：

```text
RMSNorm
CausalSelfAttention
SwiGLUFeedForward
TinyGPTBlock
TinyGPT
```

注意力部分：

- Q/K/V/O 都使用 `bias=False` 的 Linear。
- Q/K 各带一个 RMSNorm。
- 使用 RoPE 提供位置信息。
- 使用上三角因果遮罩，禁止关注未来 Token。
- 第一版不实现 GQA、KV Cache 和 Flash Attention。

张量形状：

```text
input_ids        [B, T]
embedding        [B, T, 32]
Q/K/V            [B, 1, T, 32]
attention scores [B, 1, T, T]
output           [B, T, 32]
logits           [B, T, 259]
```

FFN 包含：

```text
gate_proj: 32 → 64
up_proj:   32 → 64
down_proj: 64 → 32
```

Block 使用 Pre-Norm：

```python
x = x + attention(rms_norm_1(x))
x = x + feed_forward(rms_norm_2(x))
```

完整模型要求：

- Embedding、Linear 可采用标准差 `0.02` 的正态初始化。
- LM Head 与 Embedding 共享权重。
- RoPE sin/cos 注册为 buffer，不计入参数。
- `forward(input_ids, labels=None)` 返回 `(logits, loss)`。
- 训练时将 `logits[:, :-1]` 与 `labels[:, 1:]` 对齐，交叉熵使用 `ignore_index=-100`。
- 生成时不传 labels。

使用随机 Token 做真实的前向和反向验证：

```python
model = TinyGPT(TinyGPTConfig())
input_ids = torch.randint(0, 259, (2, 64))
labels = input_ids.clone()

logits, loss = model(input_ids, labels)
loss.backward()

assert logits.shape == (2, 64, 259)
assert loss.ndim == 0
assert torch.isfinite(loss)
assert sum(p.numel() for p in model.parameters()) == 18_688
```

完成标准：形状、有限 loss、反向梯度和参数量全部正确，Embedding 与 LM Head 是同一个参数对象。

### 6.4 第四步：实现数据集和标签

在 `dataset.py` 中实现：

```text
PretrainDataset
SFTDataset
collate_fn
```

统一使用右侧 Padding，最大长度为 64。第一版玩具语料应保持短小；遇到超过 64 Token 的样本，直接报出数据行号并拒绝训练，避免静默截断导致回答或 EOS 丢失。

预训练数据格式：

```json
{"text": "今天天气很好。"}
```

编码结果：

```text
input_ids = [BOS, 正文..., EOS, PAD, PAD...]
labels    = [BOS, 正文..., EOS, -100, -100...]
```

SFT 数据格式：

```json
{"prompt": "今天天气怎么样？", "response": "今天天气很好。"}
```

SFT 标签规则：

```text
[BOS + prompt] 部分 → -100
[response + EOS]    → 对应 Token ID
[Padding]           → 对应位置为 -100
```

这样模型不学习复述问题，只学习回答和结束。模型使用错位标签后，最后一个问题 Token 的位置仍然负责预测第一个回答 Token。

右侧 Padding 下，真实 Token 不会关注未来的 PAD；PAD 位置的标签又被忽略，因此第一版不必额外实现 Padding Attention Mask。

当前仓库的预训练样本构造可参考 `dataset/lm_dataset.py:40-58`，SFT 标签逻辑可参考 `dataset/lm_dataset.py:91-107`，但新代码独立实现，不导入这些类。

完成标准：逐 Token 打印一条预训练样本和一条 SFT 样本，检查 BOS/EOS、Padding、错位关系和 SFT 回答掩码。

### 6.5 第五步：实现训练循环和 checkpoint

在 `trainer.py` 中实现预训练和 SFT 共用的训练函数：

```python
train(model, dataloader, optimizer, config, ...)
```

包含：

- 固定随机种子。
- 自动选择 CUDA 或 CPU。
- AdamW 优化器。
- 梯度裁剪，初始可设为 `1.0`。
- 按固定间隔打印 loss。
- checkpoint 保存和可选断点恢复。

checkpoint 内容：

```python
{
    "stage": "pretrain",
    "config": asdict(config),
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "epoch": epoch,
    "step": global_step,
}
```

区分两种加载方式：

- `--init-from`：只加载配置和模型权重，用于预训练后开始 SFT。
- `--resume`：同时加载优化器和训练位置，用于中断续训。

完成标准：训练几个 step 后保存并重新加载；相同输入在加载前后的 logits 一致或处于合理浮点误差内。

### 6.6 第六步：打通预训练入口

在 `train.py` 中实现预训练命令。以下命令是待实现后的目标接口，不代表当前已经可运行：

```bash
.venv/bin/python -m tinygpt.train \
  --stage pretrain \
  --data tinygpt/data/pretrain.jsonl \
  --output tinygpt/runs/pretrain.pt \
  --batch-size 4 \
  --epochs 1 \
  --learning-rate 1e-3
```

先准备少量短文本，运行 1 个 epoch，只验证流程不报错。成功后可增加到约 20 个 epoch，观察玩具语料上的 loss 是否总体下降。

上述学习率和 epoch 数只是初始实验值，不是调优结论；如果 loss 发散，应降低学习率并记录实际调整。

完成标准：

- 能完整读取数据并训练。
- loss 为有限值，没有 NaN。
- 参数确实发生变化。
- 能生成 `tinygpt/runs/pretrain.pt`。
- 重新加载后可以继续训练。

### 6.7 第七步：从预训练权重进行 SFT

复用同一个模型和训练循环，只替换数据集：

```bash
.venv/bin/python -m tinygpt.train \
  --stage sft \
  --data tinygpt/data/sft.jsonl \
  --init-from tinygpt/runs/pretrain.pt \
  --output tinygpt/runs/sft.pt \
  --batch-size 4 \
  --epochs 10 \
  --learning-rate 5e-4
```

要求：

- 从 checkpoint 恢复完全相同的模型结构。
- 使用 `strict=True` 加载模型权重，避免静默漏加载。
- SFT 使用新的优化器状态，不继承预训练优化器。
- 只计算回答和 EOS 部分的损失。
- 预训练和 SFT 权重分别保存，不相互覆盖。

完成标准：能完成一次真实 SFT，并分别保留 `pretrain.pt` 和 `sft.pt`。

### 6.8 第八步：实现最简单的文本生成

在 `generate.py` 中先只实现 greedy decoding：

1. 加载 checkpoint 和配置。
2. 对 prompt 添加 BOS，但不添加 EOS。
3. 每一步将完整序列重新送入模型。
4. 取最后一个位置的 logits。
5. 选择 logits 最大的 Token。
6. 遇到 EOS 或达到长度限制后停止。
7. 收集生成的字节 Token，最后一次性解码。

目标命令接口：

```bash
.venv/bin/python -m tinygpt.generate \
  --checkpoint tinygpt/runs/sft.pt \
  --prompt "今天天气怎么样？" \
  --max-new-tokens 32
```

第一版不实现 KV Cache、temperature、top-k、top-p 和流式输出，它们不是验证训练闭环的必要条件。

完成标准：能加载保存的 SFT 权重，从 prompt 生成一段 Token，遇到 EOS 或长度限制正常停止，并成功解码。

### 6.9 第九步：端到端验收与文档回填

按真实使用顺序完整执行：

```text
Tokenizer 中文往返
→ 参数量等于 18,688
→ 前向和反向成功
→ 预训练并保存
→ checkpoint 重新加载
→ SFT 并另存
→ 加载 SFT 权重生成文本
```

确认原仓库没有被改动：

```bash
git diff -- model dataset trainer requirements.txt .gitignore
```

最后回填实际结果：

- 在本文档中补充实际可运行命令、数据版本、样本数、超参数、权重路径、loss 变化和生成样例，不再新建重复的方案文档。
- 清理本次运行产生且不需要保留的日志和临时文件。
- 第一轮完成后停止扩展，暂不加 BPE、多轮对话、采样、KV Cache 和复杂训练功能。

## 7. 验收标准与已知限制

本实验按以下标准验收，而不是以通用问答能力验收：

- Tokenizer 对测试文本执行 encode/decode 后内容一致。
- 模型参数量与配置推导一致。
- 一条样本可以完成前向计算，logits 形状为 `[batch, seq_len, vocab_size]`。
- loss 能反向传播，模型参数确实发生更新。
- 小规模训练后 loss 总体下降，允许中间波动。
- checkpoint 能保存并重新加载，加载前后的相同输入输出一致。
- 模型能续写或记住训练语料中的部分固定模式。
- 如果执行 SFT，模型能对少量训练内模板表现出一定模仿迹象。
- 原模型、原 Tokenizer、原数据和原训练脚本均未修改。

需要明确以下限制：

- 一层、32 维、单头模型不具备实用语言理解和推理能力。
- 小词表不代表小计算量；字节级编码会显著增加中文序列长度。
- loss 下降和背诵训练样本不等于获得泛化能力。
- 本方案的重点是验证训练闭环，不设置能力评测指标。

## 8. 实验记录状态

| 项目 | 状态 |
|---|---|
| 极简模型配置与参数量核算 | 已完成方案核算 |
| 独立文件组织与分步实施方案 | 已完成方案记录 |
| `tinygpt/` 目录、数据与输出路径、方案文档迁移 | 已完成 |
| `tinygpt/` 模型与训练代码 | 待实现 |
| 新 Tokenizer 构建与一致性验证 | 待执行 |
| 模型前向、反向和参数量验证 | 待执行 |
| 小规模预训练 | 待执行 |
| checkpoint 保存、恢复与生成 | 待执行 |
| 小规模 SFT | 待执行 |
| 训练数据版本、样本数、权重名称和实际结果 | 待实验后补充 |

模型通用结构说明见[模型网络结构学习笔记](../learn-doc/模型网络结构.md)，BPE 与字节级编码原理见[Tokenizer 与 ByteLevel BPE 学习笔记](../learn-doc/分词器与字节对编码.md)，预训练与 SFT 的关系见[预训练与后训练：概念、流程和能力关系](../learn-doc/预训练与后训练.md)。
