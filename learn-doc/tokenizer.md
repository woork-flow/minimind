# MiniMind Tokenizer 与 ByteLevel BPE 学习笔记

本文整理 MiniMind 的词表位置、查看方法、中文编码原理、生僻字与新词的处理方式，以及 ByteLevel BPE 在其他知名模型中的应用。

文中源码路径均相对于项目根目录。

## 1. MiniMind 的原始词表在哪里

主要文件如下：

| 文件 | 内容 |
|---|---|
| `model/tokenizer.json` | 完整词表、Token → ID 映射、BPE 合并规则 |
| `model/tokenizer_config.json` | BOS、EOS、Padding 等特殊 Token 配置和对话模板 |
| `minimind-3/tokenizer.json` | 随发布的 Transformers 格式模型附带的 Tokenizer 文件 |
| `minimind-3/tokenizer_config.json` | 发布模型附带的 Tokenizer 配置 |

当前从零训练流程默认加载 `model/` 下的 Tokenizer，相关代码位于 `trainer/trainer_utils.py:145`：

```python
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
```

其中 `tokenizer_path` 默认为 `../model`。

Tokenizer 的训练实现位于 `trainer/train_tokenizer.py:45`：

```python
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
```

默认词表大小定义于 `trainer/train_tokenizer.py:9`：

```python
VOCAB_SIZE = 6400
```

当前项目已经附带训练好的 Tokenizer，正常进行 Pretrain 和 SFT 时不需要重新训练它。

## 2. 当前词表的实际大小

使用当前环境检查后，结果为：

```text
len(tokenizer)       = 6400
tokenizer.vocab_size = 6400
get_vocab()          = 6400
```

三者都表示当前 Tokenizer 可以使用的 Token 总数为 6400。

其中几个重要 Token 为：

| Token | ID | 当前用途 |
|---|---:|---|
| `<|endoftext|>` | 0 | Padding、未知 Token |
| `<|im_start|>` | 1 | BOS，序列开始 |
| `<|im_end|>` | 2 | EOS，序列结束 |

前 36 个 ID（0～35）主要是控制和保留 Token。词表开头为：

```text
0     '<|endoftext|>'
1     '<|im_start|>'
2     '<|im_end|>'
3     '<|object_ref_start|>'
...
35    '<|buffer9|>'
36    '!'
37    '"'
38    '#'
39    '$'
```

## 3. 如何查看完整词表

`tokenizer.json` 通常被保存为一整行 JSON，直接打开不方便阅读。推荐使用 Hugging Face `AutoTokenizer` 按 ID 查看：

```bash
cd /home/linux/note/minimind

.venv/bin/python - <<'PY'
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./model")
vocab = tokenizer.get_vocab()

for token, token_id in sorted(vocab.items(), key=lambda item: item[1]):
    print(f"{token_id:4d}\t{token!r}")
PY
```

这会打印 ID 0～6399 的全部 Token。只查看前 100 个时，可以增加范围限制：

```python
for token, token_id in sorted(vocab.items(), key=lambda item: item[1]):
    if token_id >= 100:
        break
    print(f"{token_id:4d}\t{token!r}")
```

需要注意：前 100 个 ID 主要是特殊 Token 和基础字节字符，本来就看不到常见中文词。

## 4. 查看文本如何被切分

下面的命令会同时显示文本、Token ID、词表中的内部 Token 表示和最终解码结果：

```bash
cd /home/linux/note/minimind

.venv/bin/python - <<'PY'
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./model")

for text in ["你好", "世界", "人工智能", "你好，世界！"]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)

    print("原文：", text)
    print("Token IDs：", ids)
    print("内部 Tokens：", [repr(token) for token in tokens])
    print("解码结果：", tokenizer.decode(ids))
    print()
PY
```

实际结果示例：

```text
原文：你好
Token IDs：[1968]
内部 Tokens：["'ä½łå¥½'"]
解码结果：你好
```

`convert_ids_to_tokens()` 用于查看词表里的内部表示；需要还原文本时，应使用 `tokenizer.decode()`。

## 5. 为什么词表里看不到中文

直接检查当前词表，可以得到：

```text
包含中文汉字的词条数量：0
字面量“你”在词表中：False
字面量“你好”在词表中：False
```

这不是词表损坏，也不代表 Tokenizer 不支持中文，而是因为 MiniMind 使用 **ByteLevel BPE**。中文以 UTF-8 字节对应的符号形式保存，而不是直接保存为可读的汉字。

一些实际例子：

| 中文 | Token ID | 词表中的内部形式 | 解码结果 |
|---|---:|---|---|
| 你好 | 1968 | `ä½łå¥½` | 你好 |
| 世界 | 1950 | `ä¸ĸçķĮ` | 世界 |
| 人工智能 | 2225 | `äººå·¥æĻºèĥ½` | 人工智能 |

因此，在 `model/tokenizer.json` 中直接搜索“你好”或“人工智能”，确实可能找不到。

### 5.1 中文的编码过程

```text
中文文本
   ↓ UTF-8 编码
字节序列
   ↓ ByteLevel 字符映射
ä½łå¥½ 之类的中间表示
   ↓ BPE 合并
Token ID
```

### 5.2 中文的解码过程

```text
Token ID
   ↓
BPE Token
   ↓ ByteLevel Decoder
UTF-8 字节序列
   ↓ UTF-8 解码
中文文本
```

`ä½łå¥½` 并不是最终展示给用户的乱码，而是“你好”在 ByteLevel 词表里的内部表示。经过 `tokenizer.decode()` 后会恢复为中文。

## 6. 不在词表中的中文是否也能分词

**可以。** 更准确地说：

> 即使某个汉字或新词没有作为完整 Token 收录进 BPE 词表，也可以使用更小的、已经存在的字节级 Token 组合表示。

这里需要区分两种情况：

1. **完整汉字或词语不在词表中**：可以拆成更小的字节 Token。
2. **最基础的组成 Token 也不在词表中**：才无法正常编码。

ByteLevel BPE 会预先加入完整的 256 个字节基础字符，因此正常的 Unicode 文本都可以先转换成 UTF-8 字节，再进行分词。

当前训练脚本通过下面的配置保证基础字节字符被加入词表，见 `trainer/train_tokenizer.py:67`：

```python
initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
```

当前环境中，`pre_tokenizers.ByteLevel.alphabet()` 的长度为 256。

### 6.1 常见词与生僻字的对比

常见词“你好”已经学会了 BPE 合并，只需要一个 Token：

```text
你好
Token IDs：[1968]
Token 数量：1
解码结果：你好
```

较少见的“龘”会被拆开：

```text
龘
UTF-8 字节：[233, 190, 152]
Token IDs：[2519, 282]
内部 Tokens：'é¾'、'ĺ'
Token 数量：2
解码结果：龘
```

四字节生僻字“𠮷”会被拆成四个基础字节 Token：

```text
𠮷
UTF-8 字节：[240, 160, 174, 183]
Token IDs：[208, 290, 142, 151]
内部 Tokens：'ð'、'ł'、'®'、'·'
Token 数量：4
解码结果：𠮷
```

编码和解码过程可以概括为：

```text
训练时见过的常见文本
→ 合并成较长的 Token，分词效率较高

没见过的新词或生僻字
→ 回退到较短的字节 Token，甚至单个字节
→ 仍然可以编码和解码
```

### 6.2 能分词不等于理解含义

Tokenizer 只负责文本与 Token ID 之间的转换：

- 能编码一个新词，不代表模型已经学会它的含义。
- 生僻字和新词可能占用更多 Token。
- Token 数量增加会占用更多上下文长度，并增加计算量。
- 罕见文本拆分得更碎，通常也会增加模型学习和生成的难度。

因此，遇到新词时并不必须重新训练 Tokenizer；重新训练并加入常见新词，主要价值是提高分词和压缩效率。

## 7. ByteLevel BPE 的核心思想

BPE（Byte Pair Encoding）通过反复合并频繁出现的相邻单位来学习词表。ByteLevel BPE 则先把输入转换为字节表示，再在这个基础上学习和应用合并规则。

可以分成两部分理解：

- **基础字节字符表**：覆盖 0～255 的字节值，保证正常文本有基础表示。
- **BPE 合并规则**：把常见的字节序列合并为更长的 Token，提高压缩效率。

在 `model/tokenizer.json` 中：

- `model.vocab` 保存 Token 与 ID 的映射。
- `model.merges` 保存 BPE 合并规则。
- `added_tokens` 等字段保存特殊或附加 Token 信息。

这种设计不要求把每个汉字、单词或新词都逐个加入词表。

同时，一个汉字不一定等于一个 Token，一个 Token 也不一定等于一个汉字。具体切分结果由训练语料和学到的 BPE 合并规则决定。

## 8. 哪些知名模型采用 ByteLevel BPE

字节级 BPE 是大模型中非常主流的分词路线之一，并不是 MiniMind 特有的做法。

| 模型或模型系列 | 分词方式 | 大致词表规模 |
|---|---|---:|
| GPT-2 | 经典的 Byte-level BPE | 50,257 |
| GPT-3.5 / GPT-4 部分模型 | OpenAI `tiktoken`，常见编码为 `cl100k_base` | 约 10 万 |
| GPT-4o 等较新 OpenAI 模型 | `tiktoken`，常见编码为 `o200k_base` | 约 20 万 |
| Llama 3 系列 | 基于 `tiktoken` 的字节级 BPE | 128K |
| Qwen2 / Qwen2.5 / Qwen3 | Byte-level BPE | 约 15 万 |
| DeepSeek-V2 / DeepSeek-V3 | Byte-level BPE | DeepSeek-V3 约 128K |
| BLOOM | 多语言 Byte-level BPE | 约 25 万 |

具体 Tokenizer 和编码名称会随模型版本变化，使用某个模型时应以该模型发布的配置为准。

参考资料：

- [GPT-2 Tokenizer 实现](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
- [OpenAI tiktoken](https://github.com/openai/tiktoken)

GPT-2 官方实现中的 `bytes_to_unicode()` 很适合配合 MiniMind 学习。它负责建立“字节值 ↔ 可显示 Unicode 字符”的映射，与 MiniMind 词表中出现 `ä½łå¥½` 这类符号的原理相同。

### 8.1 MiniMind 与这些模型的异同

相同的是基本原理：

```text
文本 → UTF-8 字节 → 字节级 BPE 合并 → Token IDs
```

不同的是：

- 词表大小不同：MiniMind 只有 6400，其他模型通常有数万到数十万。
- BPE 训练语料不同。
- 学到的合并规则不同。
- 预分词规则、特殊 Token 和 Token ID 分配不同。

所以，同一句话在不同模型中得到的 Token 数量和 ID 通常不同，**Tokenizer 不能直接互换**。

更大的多语言词表和在大量中文语料上学习的合并规则，可以让常见中文词语使用更少的 Token。MiniMind 的 6400 小词表更节省模型参数，但分词压缩能力相对有限。

## 9. ByteLevel BPE 与 Byte Fallback 的区别

有些模型采用 **SentencePiece + Byte Fallback**，例如原始 LLaMA 和 LLaMA 2。它与 ByteLevel BPE 相似，但不完全相同：

| 方式 | 基本行为 |
|---|---|
| ByteLevel BPE | 通常先把整段文本转换为字节表示，再进行 BPE |
| SentencePiece + Byte Fallback | 平时使用普通 SentencePiece 词条，遇到无法表示的内容时再回退到字节 |

两者都能缓解未知词问题，但不能简单视为同一种 Tokenizer 实现。

## 10. 词表大小与模型参数量的关系

MiniMind 的模型配置默认 `vocab_size=6400`，见 `model/model_minimind.py:18`。

Embedding 定义于 `model/model_minimind.py:206`：

```python
self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
```

因此 Embedding 的参数量约为：

```text
vocab_size × hidden_size
```

默认配置下：

```text
6400 × 768 = 4,915,200
```

即约 4.9M 参数。当前模型还将输入 Embedding 与输出 LM Head 共享权重，见 `model/model_minimind.py:247`。

这意味着：

- 增大词表会增加 Embedding 参数量。
- 缩小词表可以减少参数，但需要重新训练 Tokenizer。
- Tokenizer 词表大小与模型 `vocab_size` 必须匹配。
- 更换不同词表后，通常需要从头训练模型，不能直接复用原来依赖旧 Token ID 的权重。

## 11. 实践时容易出现的误解

1. **“词表里没有中文，所以不支持中文。”**  
   不正确。中文由 UTF-8 字节对应的内部 Token 表示，`decode()` 可以恢复中文。

2. **“一个词不在词表里，就一定会变成未知 Token。”**  
   对 ByteLevel BPE 不正确。完整词条不存在时，可以回退到更短的字节级 Token。

3. **“一个汉字一定对应一个 Token。”**  
   不正确。常见词可能合并为一个 Token，生僻字也可能拆成多个 Token。

4. **“能正确分词，就说明模型理解文本。”**  
   不正确。分词是文本表示过程，语义能力来自模型结构和训练。

5. **“所有 ByteLevel BPE 模型都能共用同一个 Tokenizer。”**  
   不正确。它们的词表、合并规则、预分词规则和 Token ID 通常不同。

## 12. 推荐学习顺序

1. 阅读 `trainer/train_tokenizer.py:45`，了解 BPE、ByteLevel 和基础字符表的初始化。
2. 使用 `AutoTokenizer` 对“你好”“龘”“𠮷”分别执行 `encode()`。
3. 对比 `convert_ids_to_tokens()` 和 `decode()` 的输出。
4. 查看 `model/tokenizer.json` 中的 `model.vocab` 和 `model.merges`。
5. 阅读 `dataset/lm_dataset.py:50`，了解预训练数据如何加入 BOS、EOS、Padding 和标签。
6. 最后阅读 `model/model_minimind.py:206`，理解 Token ID 如何进入 Embedding。

模型网络结构的完整说明见 [MiniMind 模型网络结构学习笔记](model-architecture.md)。
