# MiniMind 模型网络结构学习笔记

本文整理 MiniMind 默认预训练模型的网络结构、可视化方法和源码阅读路径，配合 `images/LLM-structure.jpg` 学习。

文中源码路径均相对于项目根目录。内容对应当前仓库代码，默认使用 Dense 模型，不涉及 MoE。

## 1. 预训练前，网络结构是否已经确定

**按照默认命令启动预训练时，网络结构已经确定。训练过程只更新参数权重，不会自动搜索或改变网络结构。**

但“已经确定”不等于完全写死。启动预训练前，可以通过命令行参数修改隐藏维度、Transformer Block 数量和是否使用 MoE：

```text
--hidden_size 768
--num_hidden_layers 8
--use_moe 0
```

参数定义位于 `trainer/train_pretrain.py:89`，模型配置在 `trainer/train_pretrain.py:109` 创建，模型在 `trainer/train_pretrain.py:128` 初始化。

首次从零预训练使用默认的 `--from_weight none`，因此：

- 网络的形状、连接方式和层数已经确定。
- 模型权重会随机初始化，而不是已经训练好。
- 预训练学习的是这些权重，不会改变网络架构。

### 1.1 默认结构参数

| 配置 | 默认值 |
|---|---:|
| 模型类型 | Dense、Decoder-only 因果语言模型 |
| 词表大小 | 6400 |
| 隐藏维度 `hidden_size` | 768 |
| Transformer Block 数量 | 8 |
| Query 注意力头数 | 8 |
| Key/Value 注意力头数 | 4 |
| 每个注意力头的维度 | 96 |
| FFN 中间维度 | 2432 |
| 是否使用 MoE | 否 |
| 总参数量 | 63,912,192，约 63.9M |
| 可训练参数量 | 63,912,192 |

输入 Embedding 和输出 LM Head 默认共享权重。

`--max_seq_len 340` 是**训练样本的最大截断长度**，不是 Transformer 层数，也不是模型配置中的 `max_position_embeddings`。后者默认为 32768，定义于 `model/model_minimind.py:27`。

## 2. 整体架构与数据流

项目提供的 Dense 模型结构图：

![MiniMind Dense 模型结构](../images/LLM-structure.jpg)

这张图可以从下往上阅读。忽略实现细节后，数据流可以简化为：

```text
文本
  ↓
Tokenizer：文本 → Token IDs
  ↓
Embedding：6400 词表 → 768 维向量
  ↓
8 × Transformer Block
  ├─ RMSNorm → GQA 注意力 → 残差连接
  └─ RMSNorm → SwiGLU 前馈网络（768 ↔ 2432）→ 残差连接
  ↓
RMSNorm
  ↓
LM Head：768 → 6400
  ↓
下一个 Token 的 logits
  ↓
训练：计算交叉熵损失
生成：Softmax / 采样 → Token ID → Tokenizer Decoder → 文本
```

模型配置集中在 `model/model_minimind.py:10`，主要模块包括：

- `RMSNorm`：归一化。
- `Attention`：GQA 因果注意力。
- `FeedForward`：SwiGLU 前馈网络。
- `MiniMindBlock`：组织一个 Transformer Block。
- `MiniMindModel`：Embedding、8 个 Block 和最终 RMSNorm。
- `MiniMindForCausalLM`：输出 logits、计算损失和生成文本。

## 3. 可视化网络结构的方法

### 3.1 查看项目已有架构图

最适合先建立整体认识：

- Dense 模型：`images/LLM-structure.jpg`
- MoE 模型：`images/LLM-structure-moe.jpg`
- 对应说明：`README.md:590`

默认预训练只看 Dense 模型图即可。

README 还收录了社区制作的交互式可视化页面：

<https://llm-visualization-minimind.vercel.app/>

来源见 `README.md:1956`。

### 3.2 使用 PyTorch 打印真实模块结构

不需要安装额外依赖，也不读取训练数据、不加载已有权重、不启动训练：

```bash
cd /home/linux/note/minimind

.venv/bin/python - <<'PY'
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

config = MiniMindConfig(
    hidden_size=768,
    num_hidden_layers=8,
    use_moe=False
)
model = MiniMindForCausalLM(config)

print(model)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n总参数量: {total:,}")
print(f"可训练参数量: {trainable:,}")
PY
```

参数量输出为：

```text
总参数量: 63,912,192
可训练参数量: 63,912,192
```

`print(model)` 展示的是真实模块结构树，包括 Embedding、Linear、RMSNorm 和 8 个 Block。它不是数据流图，而且 8 个 Block 会全部展开，所以输出较长。

### 3.3 其他工具

- `torchinfo`：查看每层输入、输出张量形状和参数量表格。
- TensorBoard：查看由 PyTorch 跟踪或记录的计算图。
- ONNX + Netron：查看导出的图形化网络结构。

这些都属于额外工具，不是预训练的必要条件。尤其是 Netron，通常需要 ONNX 等包含结构信息的文件；单独的 `.pth` 权重文件并不等于完整网络结构。

初学阶段优先使用“项目结构图 + `print(model)` + 源码断点调试”，不必为了可视化修改训练代码。

## 4. 左侧主流程的源码位置

### 4.1 Tokenizer Encoder：文本 → Token ID

预训练样本的编码位于 `dataset/lm_dataset.py:50`：

```python
tokens = self.tokenizer(
    str(sample['text']),
    add_special_tokens=False,
    max_length=self.max_length - 2,
    truncation=True
).input_ids
tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
```

后续代码负责 Padding、生成 `input_ids` 和复制 `labels`，并将 Padding 位置的标签设为 `-100`，使这些位置不参与损失计算。

相关文件：

- `model/tokenizer.json`：已经训练好的词表和 BPE 规则。
- `trainer/trainer_utils.py:146`：通过 `AutoTokenizer` 加载 Tokenizer。
- `trainer/train_tokenizer.py:45`：BPE Tokenizer 的训练实现，仅供学习，当前流程不用重新训练。

这里可以学习文本分词、Token ID、BOS、EOS、Padding 和标签掩码。

### 4.2 Input Embedding：Token ID → 向量

定义位于 `model/model_minimind.py:206`：

```python
self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
```

实际调用位于 `model/model_minimind.py:219`：

```python
hidden_states = self.dropout(self.embed_tokens(input_ids))
```

默认形状变化：

```text
input_ids:      [batch, seq_len]
hidden_states:  [batch, seq_len, 768]
```

Embedding 本质上是一个可学习的查表过程：每个 Token ID 对应一个 768 维向量。

### 4.3 Transformer Layer × K

创建 Block 的代码位于 `model/model_minimind.py:208`：

```python
self.layers = nn.ModuleList([
    MiniMindBlock(l, config) for l in range(self.num_hidden_layers)
])
```

依次执行它们的循环位于 `model/model_minimind.py:226`。

图中的 `×K` 在默认配置下就是 `×8`，由 `--num_hidden_layers 8` 决定。

### 4.4 最后的 RMSNorm

- RMSNorm 实现：`model/model_minimind.py:50`
- 最后一层 Norm 的定义：`model/model_minimind.py:209`
- 实际执行：`model/model_minimind.py:235`

核心计算位于 `model/model_minimind.py:56`：

```python
x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

`forward()` 还会乘以可学习的缩放参数 `weight`，并转换回输入的数据类型。

### 4.5 Linear：输出词表 logits

输出层定义于 `model/model_minimind.py:246`，执行于 `model/model_minimind.py:253`：

```python
logits = self.lm_head(hidden_states[:, slice_indices, :])
```

默认形状变化：

```text
[batch, seq_len, 768] → [batch, seq_len, 6400]
```

`model/model_minimind.py:247` 将输出层与输入 Embedding 的权重绑定：

```python
self.model.embed_tokens.weight = self.lm_head.weight
```

这就是权重共享，模型不需要分别保存两份同样形状的参数。

### 4.6 Softmax 和 Tokenizer Decoder

**模型的 `forward()` 不直接执行图中最上方的最终 Softmax，而是返回 logits。**

- 训练时：`model/model_minimind.py:255` 使用 `F.cross_entropy`。它直接接收 logits，不需要提前手动 Softmax。
- 生成时：`model/model_minimind.py:273` 开始处理 logits，`model/model_minimind.py:283` 使用 Softmax 采样，或者直接通过 `argmax` 选择下一个 Token。
- Token ID 转回文字：`eval_llm.py:90` 的 `tokenizer.decode(...)`。

训练标签还会错开一个位置，见 `model/model_minimind.py:256`：模型根据前面的 Token 学习预测下一个 Token。

## 5. 中间部分：一个 Transformer Block

完整实现是 `MiniMindBlock`，位于 `model/model_minimind.py:183`。

最值得阅读的是 `model/model_minimind.py:191` 的 `forward()`：

```python
residual = hidden_states

hidden_states, present_key_value = self.self_attn(
    self.input_layernorm(hidden_states),
    position_embeddings,
    past_key_value,
    use_cache,
    attention_mask
)

hidden_states += residual

hidden_states = hidden_states + self.mlp(
    self.post_attention_layernorm(hidden_states)
)
```

它对应图中的两个子结构：

```text
输入
 ├──────────────────────────────┐
 ↓                              │
RMSNorm → GQA                   │
 ↓                              │
 ⊕ ←────────────────────────────┘  残差相加
 ├──────────────────────────────┐
 ↓                              │
RMSNorm → FFN                   │
 ↓                              │
 ⊕ ←────────────────────────────┘  残差相加
 ↓
输出
```

图中的 `⊕` 对应 `model/model_minimind.py:197` 和 `model/model_minimind.py:198` 的加法。

这种“先 RMSNorm，再进入注意力或 FFN”的方式叫 **Pre-Norm**。残差连接让输入信息可以绕过当前子层直接向后传递，也是深层网络稳定训练的重要结构。

## 6. 右侧 (a)：GQA 注意力

实现集中在 `Attention` 类：`model/model_minimind.py:91`。

### 6.1 Q、K、V 的 Linear 投影

定义位于 `model/model_minimind.py:100`：

```python
self.q_proj = nn.Linear(...)
self.k_proj = nn.Linear(...)
self.v_proj = nn.Linear(...)
self.o_proj = nn.Linear(...)
```

计算和拆分多头位于 `model/model_minimind.py:113`：

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)

xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
```

默认形状：

```text
Q: [batch, seq_len, 8, 96]
K: [batch, seq_len, 4, 96]
V: [batch, seq_len, 4, 96]
```

Q、K、V 是同一输入经过不同线性变换得到的三种表示：

- Q（Query）：当前 Token 要寻找什么信息。
- K（Key）：每个 Token 提供什么可被匹配的特征。
- V（Value）：匹配后真正参与加权汇总的内容。

### 6.2 Q/K 上方的 N：归一化

- 定义：`model/model_minimind.py:104`
- 执行：`model/model_minimind.py:117`

```python
xq, xk = self.q_norm(xq), self.k_norm(xk)
```

这里的 `N` 也是对 Q、K 使用 RMSNorm。

### 6.3 RoPE：旋转位置编码

分三部分阅读：

- 预计算 sin/cos：`model/model_minimind.py:62`
- 将旋转应用到 Q/K：`model/model_minimind.py:80`
- 在注意力里调用：`model/model_minimind.py:118`

```python
xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
```

`cos` 和 `sin` 的准备及按序列位置切片位于 `model/model_minimind.py:210` 和 `model/model_minimind.py:224`。

RoPE 的作用是让注意力计算感知 Token 的位置和相对距离。V 不使用 RoPE。

### 6.4 R：重复 K/V 头

这是 GQA 的关键。实现位于 `model/model_minimind.py:86`，调用位于 `model/model_minimind.py:124`。

当前 Q 有 8 个头，K/V 只有 4 个头，因此：

```python
n_rep = 8 // 4  # 2
```

`repeat_kv` 会将每个 K/V 头重复两次，使每组两个 Q 头共享一个 K/V 头。

相比每个 Q 头都配一套 K/V 的多头注意力，GQA 可以减少 K/V 参数量和推理时的 KV Cache。

### 6.5 Mask、Softmax、与 V 相乘

最容易理解的手工实现位于 `model/model_minimind.py:128`：

```python
scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)

if self.is_causal:
    scores[:, :, :, -seq_len:] += torch.full(
        (seq_len, seq_len),
        float("-inf"),
        device=scores.device
    ).triu(1)

output = self.attn_dropout(
    F.softmax(scores, dim=-1).type_as(xq)
) @ xv
```

核心计算可以写为：

```text
Attention(Q, K, V) = Softmax(Q @ K.T / sqrt(head_dim) + Mask) @ V
```

分别对应：

- `Q @ K.T`：计算 Token 之间的相关性。
- 除以 `sqrt(head_dim)`：缩放点积，避免分数过大。
- `triu(1)`：构造因果 Mask，防止当前 Token 看到未来 Token。
- `Softmax`：将分数转换为注意力权重。
- `@ V`：按照权重汇总 Value 信息。

注意力分数的形状是：

```text
[batch, 8, seq_len, seq_len]
```

实际满足条件时，`model/model_minimind.py:125` 会调用：

```python
F.scaled_dot_product_attention(...)
```

它完成相同的核心注意力计算，但使用 PyTorch 的融合实现。因此调试时不一定会逐行进入手工的 Softmax 分支。

### 6.6 合并多头与输出投影

代码位于 `model/model_minimind.py:132`：

```python
output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
output = self.resid_dropout(self.o_proj(output))
```

先将各个注意力头的结果合并回 768 维，再通过 `o_proj` 做输出投影。

推理时还可以保存和复用 K/V，即 KV Cache，相关代码位于 `model/model_minimind.py:120`。它不是理解第一次前向计算的前置知识，可以在掌握基本注意力后再学习。

## 7. 右侧 (b)：FFN / SwiGLU

完整实现位于 `model/model_minimind.py:136`：

```python
self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
self.act_fn = ACT2FN[config.hidden_act]
```

计算公式位于 `model/model_minimind.py:145`：

```python
return self.down_proj(
    self.act_fn(self.gate_proj(x)) * self.up_proj(x)
)
```

对应图中：

- 左下 Linear：`gate_proj`
- 右下 Linear：`up_proj`
- SiLU：`self.act_fn`
- `⊙`：两个结果的逐元素乘法 `*`
- 上方 Linear：`down_proj`
- 最上方 `⊕`：不在 `FeedForward` 内，而是在 `MiniMindBlock` 中完成残差相加

默认张量变化：

```text
                 ┌─ gate_proj → SiLU ─┐
[B, L, 768] ─────┤                    ├─ 逐元素相乘 → down_proj → [B, L, 768]
                 └─ up_proj ──────────┘
                    中间维度均为 2432
```

这里 `B` 是批次大小，`L` 是序列长度。

## 8. 架构图与当前代码的两处差异

架构图是概念示意图，并非所有细节都与代码一一对应。

### 8.1 最终 Softmax

`forward()` 返回的是 logits：

- 训练由交叉熵内部处理，不需要提前手动 Softmax。
- 生成时才显式进行 Softmax、采样或 `argmax`。

### 8.2 FFN 中的 Dropout

图中 FFN 画了 Dropout，但当前 `FeedForward` 类中没有 FFN Dropout。

Dropout 主要出现在 Embedding 和注意力路径中；而默认 `dropout=0.0`，见 `model/model_minimind.py:17`，所以默认训练时实际上不会丢弃神经元。

学习具体行为时，应以当前代码为准。

## 9. 一次前向计算的形状速查

以下使用默认配置，`B` 表示批次大小，`L` 表示序列长度：

| 阶段 | 张量形状 |
|---|---|
| `input_ids` | `[B, L]` |
| Embedding 输出 | `[B, L, 768]` |
| Q 拆分多头后 | `[B, L, 8, 96]` |
| K/V 拆分多头后 | `[B, L, 4, 96]` |
| K/V 重复并转置后 | `[B, 8, L, 96]` |
| 手工路径的注意力分数 | `[B, 8, L, L]` |
| 注意力输出合并后 | `[B, L, 768]` |
| FFN 的 gate/up 中间结果 | `[B, L, 2432]` |
| FFN 输出 | `[B, L, 768]` |
| 最终 logits | `[B, L, 6400]` |

阅读代码时，优先跟踪形状变化，通常比直接钻研每一行张量运算更容易建立整体理解。

## 10. 推荐阅读与断点顺序

不要一次性从文件第一行读到最后一行，建议跟着一个训练样本走：

1. **`dataset/lm_dataset.py:50` — `PretrainDataset.__getitem__`**  
   看文本如何变成 `input_ids` 和 `labels`。

2. **`model/model_minimind.py:250` — `MiniMindForCausalLM.forward`**  
   看模型主体如何被调用，以及 logits 和 loss 如何产生。

3. **`model/model_minimind.py:214` — `MiniMindModel.forward`**  
   看 Embedding、位置编码准备和 8 层 Block 循环。

4. **`model/model_minimind.py:191` — `MiniMindBlock.forward`**  
   理解 Pre-Norm、GQA、FFN 和两次残差连接。

5. **`model/model_minimind.py:111` — `Attention.forward`**  
   理解 Q/K/V、Q/K Norm、RoPE、GQA、Mask 和注意力输出。

6. **`model/model_minimind.py:145` — `FeedForward.forward`**  
   理解 SwiGLU 的两路线性变换、门控乘法和降维输出。

其中最值得优先精读的是 `MiniMindBlock.forward()` 和 `Attention.forward()`：前者解释 Transformer Block 如何组织，后者解释架构图中计算最密集的 GQA 部分。

预训练的启动、显存调整和断点恢复流程见 [本地模型训练准备与操作步骤](local-training.md)。

## 11. 如何继续缩小模型规模

默认的 64M 模型已经很小，但仍然可以继续缩小。最简单的方式不需要修改模型代码，只需调整：

- `hidden_size`：降低隐藏维度，使网络变窄。
- `num_hidden_layers`：减少 Transformer Block 数量，使网络变浅。

缩小模型更适合学习原理、快速验证流程和降低计算资源消耗，但通常会牺牲模型的表达能力和最终对话效果。

### 11.1 已验证的缩小配置

以下配置已使用当前源码实例化，并通过一次 `[1, 8]` 输入的前向计算检查，均能输出形状为 `[1, 8, 6400]` 的 logits：

| 隐藏维度 | Transformer 层数 | FFN 中间维度 | 实际参数量 | 适合用途 |
|---:|---:|---:|---:|---|
| 768 | 8 | 2432 | 63,912,192，约 63.9M | 当前默认配置 |
| 512 | 8 | 1664 | 30,025,216，约 30.0M | 适度缩小，保留原来的深度 |
| 512 | 4 | 1664 | 16,651,264，约 16.7M | 学习、快速训练、降低资源消耗 |
| 256 | 4 | 832 | 4,983,296，约 4.98M | 玩具模型、验证代码和训练流程 |

前向检查只说明这些结构可以运行，不代表训练效果已经验证。

配置选择建议：

- 希望尽量复现 MiniMind 的原始效果：保留默认 64M。
- 希望适度降低资源消耗：选择 512 维、8 层，约 30M。
- 希望学习架构并快速跑通 Pretrain → SFT：推荐 512 维、4 层，约 16.7M。
- 只希望验证模型和训练代码：可以尝试 256 维、4 层的 5M 模型，不宜期待较好的通用对话能力。

在保留默认 `num_attention_heads=8` 时，`hidden_size` 应保持为 8 的倍数，例如 512、256，避免注意力头拆分后出现维度不匹配。

### 11.2 示例：训练 16.7M 模型

预训练时增加 `--hidden_size 512` 和 `--num_hidden_layers 4`：

```bash
cd /home/linux/note/minimind/trainer

python train_pretrain.py \
  --hidden_size 512 \
  --num_hidden_layers 4 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 8
```

预训练权重默认保存为：

```text
out/pretrain_512.pth
```

SFT 必须使用相同的结构参数：

```bash
cd /home/linux/note/minimind/trainer

python train_full_sft.py \
  --hidden_size 512 \
  --num_hidden_layers 4 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 8
```

SFT 默认读取 `out/pretrain_512.pth`，输出 `out/full_sft_512.pth`。

推理测试同样要保持结构一致：

```bash
cd /home/linux/note/minimind

python eval_llm.py \
  --weight full_sft \
  --hidden_size 512 \
  --num_hidden_layers 4
```

**Pretrain、SFT 和 eval 三个阶段的 `hidden_size`、`num_hidden_layers`、`use_moe` 必须一致。** 结构不一致的权重不能直接混用。

权重文件名只包含隐藏维度，不包含层数。例如，512 维 8 层和 512 维 4 层都会默认使用 `pretrain_512.pth`。同时进行多组实验时，应通过 `--save_weight` 和 `--from_weight` 设置不同名称，避免覆盖或混用权重与检查点。

### 11.3 进一步缩小：需要修改配置或代码

以下方法可以进一步减少参数，但当前阶段不如调整隐藏维度和层数方便：

1. **减小 FFN 中间维度**  
   FFN 是模型参数量的主要来源之一。`MiniMindConfig` 支持 `intermediate_size`，定义位于 `model/model_minimind.py:26`，但预训练脚本目前没有提供对应的命令行参数，需要修改脚本配置。

2. **减少 KV 头数**  
   例如将 `num_key_value_heads` 从 4 减到 2，可以减少 K/V 投影参数和推理时的 KV Cache。配置位于 `model/model_minimind.py:23`，需要同时确保 Query 头数能被 KV 头数整除。

3. **减少词表大小**  
   默认 6400 词表的 Embedding 在 768 维时约占 4.9M 参数。缩小词表需要重新训练 Tokenizer，并从头训练模型，还会影响模型权重的复用，当前学习阶段不建议。

4. **删除 RMSNorm、RoPE 或残差连接**  
   不建议。这些结构的参数量很小，删除后不会明显缩小模型，却会破坏归一化、位置建模或训练稳定性。

### 11.4 哪些方法不会减少参数量

- 减小 `--max_seq_len`：减少序列激活的显存和计算量，不改变模型参数量。
- 减小 `--batch_size`：降低单批数据的激活显存，不改变模型参数量。
- 调整 `--accumulation_steps`：改变有效批次大小，不改变模型参数量，也不能单独解决单次前向计算的显存峰值。
- 量化：降低模型存储和推理时的数值精度，不减少参数个数，也不是缩小从零预训练模型的主要方法。
- 启用 `--use_moe 1`：会增加总参数量，不属于模型缩小方案。

对学习阶段而言，最干净的缩小方案是：**保留完整的 Transformer 组件，只调整 `hidden_size` 和 `num_hidden_layers`，并确保所有训练和推理阶段使用同一套结构参数。**
