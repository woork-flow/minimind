# MiniMind 学习词汇表

## 1. 使用说明

本词汇表配合 `learn-doc/learning-roadmap.md` 使用，收录完整学习路线中涉及的主要技术术语和常见代码参数。

- 对英文缩写，给出英文全称和贴合本仓库语境的中文解释。
- 对普通英文术语，给出中文翻译及其在模型训练或推理中的具体含义。
- “英文全称”列中的 `—` 表示该词不是需要展开的缩写。
- MiniMind、OpenAI、PyTorch、Transformers、SGLang 等项目或产品名称通常保留原名，不强行逐字翻译。
- 同一个词在不同领域可能有其他译法，本表优先采用大语言模型和本仓库代码中的含义。

## 2. 模型与训练基础

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| AI | Artificial Intelligence | 人工智能。让计算机完成理解、生成、推理和决策等任务的技术总称。 |
| LM | Language Model | 语言模型。学习文本概率分布，并根据已有 Token 预测后续 Token 的模型。 |
| LLM | Large Language Model | 大语言模型。通常指参数和训练数据规模较大的语言模型；MiniMind 是便于学习其原理的小模型实现。 |
| MiniMind | — | MiniMind 项目名称。本仓库实现的小型语言模型及完整训练流程。 |
| Pretraining / Pretrain | — | 预训练。使用大量文本学习通用语言规律和知识，通常采用下一 Token 预测目标。 |
| Post-training | — | 后训练。在预训练模型之上进行的 SFT、偏好对齐和强化学习等训练。 |
| Fine-Tuning | — | 微调。在已有模型权重上继续训练，使其适应特定任务、数据或行为要求。 |
| Full-Parameter Fine-Tuning | — | 全参数微调。更新模型的全部或几乎全部参数；本仓库的 `full_sft` 属于这一类。 |
| SFT | Supervised Fine-Tuning | 有监督微调。使用人工构造或教师模型生成的“输入—目标回答”样本训练模型。 |
| PEFT | Parameter-Efficient Fine-Tuning | 参数高效微调。只训练少量新增或被选中的参数，LoRA 是其中一种方法。 |
| Dataset | — | 数据集。用于训练、验证或测试的样本集合。 |
| Sample | — | 样本。数据集中的一条文本、一段对话或一个偏好对。 |
| Validation Set | — | 验证集。训练过程中用于选择参数和检查过拟合的数据，不参与参数更新。 |
| Test Set | — | 测试集。最终评估模型表现的数据，应与训练样本分离。 |
| Baseline | — | 基线。后续实验用于对照的原始模型、方法或结果；本路线中将 `full_sft` 作为重要基线。 |
| Ground Truth | — | 标准答案或真实标注。可用于自动检查回答是否正确，不一定等于唯一合理回答。 |
| Inference | — | 推理。使用训练好的模型生成回答，而不是更新模型参数。 |
| Evaluation | — | 评测。通过固定问题、指标或测试集判断模型能力和训练效果。 |
| Win Rate | — | 胜率。在模型对比中，一个模型的回答被评为优于另一个模型的比例。 |

## 3. Tokenizer、模型结构与位置编码

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| Token | — | 词元。Tokenizer 切分文本后得到的基本单位，可以是字、词、子词、字节组合或特殊标记。 |
| Token ID | — | Token 编号。Token 在词表中的整数索引，模型实际接收的是这些编号。 |
| Tokenizer | — | 分词器。负责文本与 Token ID 序列之间的相互转换。 |
| Vocabulary / Vocab | — | 词表。模型和 Tokenizer 可使用的 Token 集合及其编号映射。 |
| BPE | Byte Pair Encoding | 字节对编码。通过反复合并高频相邻单元来构建词表的分词算法。 |
| ByteLevel BPE | — | 字节级 BPE。先把文本转成 UTF-8 字节表示，再执行 BPE，因此能覆盖生僻字和未收录新词。 |
| Unicode | — | 统一码。为全球文字和符号分配统一编码点的字符编码标准。 |
| UTF-8 | Unicode Transformation Format - 8-bit | 8 位 Unicode 转换格式。使用变长字节序列表示 Unicode 字符，是本仓库文本字节化处理的基础。 |
| BOS | Beginning of Sequence | 序列开始标记。表示一段模型输入的开始；本仓库使用 `<|im_start|>`。 |
| EOS | End of Sequence | 序列结束标记。表示一段文本或回答结束；本仓库对话中使用 `<|im_end|>`。 |
| Padding | — | 填充。用 Padding Token 将同一批次中的序列补到相同长度，填充位置通常不参与损失计算。 |
| Special Token | — | 特殊 Token。用于表示序列边界、角色、工具调用或思考标签等控制信息。 |
| Embedding | — | 嵌入。将离散 Token ID 映射为连续向量；也可泛指模型学习到的向量表示。 |
| Decoder-only | — | 仅解码器架构。MiniMind 使用这种因果语言模型结构，每个位置只能关注当前及之前的位置。 |
| Transformer Block | — | Transformer 块。由注意力、前馈网络、归一化和残差连接等组成的重复计算单元。 |
| Attention | — | 注意力机制。根据 Token 之间的相关性分配权重，以利用上下文信息。 |
| Causal Attention | — | 因果注意力。禁止当前位置查看未来 Token，保证自回归生成的因果关系。 |
| Query | — | 查询向量。注意力计算中用于表示当前 Token 要查找什么信息。 |
| Key | — | 键向量。注意力计算中用于和 Query 匹配，决定各位置被关注的程度。 |
| Value | — | 值向量。注意力权重确定后，真正被加权汇总的内容。 |
| GQA | Grouped-Query Attention | 分组查询注意力。多组 Query 头共享一组 Key/Value 头，以减少 KV Cache 和推理开销。 |
| FFN | Feed-Forward Network | 前馈神经网络。Transformer Block 中对每个位置分别进行非线性变换的部分。 |
| MLP | Multi-Layer Perceptron | 多层感知机。由线性变换和非线性激活组成；本仓库 Block 中的前馈部分也可从这一角度理解。 |
| RMSNorm | Root Mean Square Layer Normalization | 均方根层归一化。使用均方根对隐藏状态进行缩放，再乘以可学习参数。 |
| SiLU | Sigmoid Linear Unit | Sigmoid 线性单元。一种平滑非线性激活函数，计算形式为 `x * sigmoid(x)`。 |
| SwiGLU | Swish-Gated Linear Unit | Swish 门控线性单元。使用门控分支控制信息通过的前馈结构；MiniMind 中使用 SiLU/Swish 类激活实现这一结构。 |
| Residual Connection | — | 残差连接。将子层输入直接加到子层输出上，改善深层网络的信息传递和训练稳定性。 |
| Weight Sharing / Weight Tying | — | 权重共享／权重绑定。本仓库默认让输入 Embedding 与输出 LM Head 共享同一组权重。 |
| LM Head | Language Model Head | 语言模型输出头。将隐藏状态映射为词表大小的 logits，用于预测下一个 Token。 |
| Logits | — | 模型原始输出分数。Softmax 之前的词表维度分数，数值本身还不是概率。 |
| Position Embedding | — | 位置编码。向模型提供 Token 顺序和位置信息。 |
| RoPE | Rotary Position Embedding | 旋转位置编码。通过旋转向量表示相对位置，MiniMind 使用这种位置编码。 |
| Context Window | — | 上下文窗口。模型一次能够利用的输入及生成 Token 范围；实际有效长度还受训练长度和资源限制。 |
| Extrapolation | — | 外推。把模型或位置编码应用到超出训练时位置范围的情况。 |
| Interpolation | — | 插值。通过缩放位置或频率，使原位置编码适应新的长度范围。 |
| YaRN | Yet another RoPE extensioN | 一种 RoPE 上下文长度扩展方法。本仓库用其实现位置编码外推，但它不等于自动获得长文本能力。 |
| PPL | Perplexity | 困惑度。衡量语言模型预测文本不确定性的常用指标；通常在相同条件下越低越好。 |

## 4. 训练工程与优化

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| Loss | — | 损失。衡量模型预测与训练目标之间差异的值，训练时通过降低它更新参数。 |
| CE | Cross-Entropy | 交叉熵。语言模型训练中常用的损失，用于衡量目标 Token 的预测质量。 |
| Cross-Entropy Loss | — | 交叉熵损失。本仓库直接接收 logits 和 labels，不需要先手动执行 Softmax。 |
| Backpropagation | — | 反向传播。根据损失计算各可训练参数梯度的过程。 |
| Gradient | — | 梯度。损失相对于参数的变化方向和大小的信息，用于参数更新。 |
| Gradient Accumulation | — | 梯度累积。累计多个小批次的梯度后再更新参数，用于模拟更大的有效批次。 |
| Gradient Clipping | — | 梯度裁剪。限制梯度范数，降低梯度异常导致训练不稳定的风险。 |
| Mixed Precision | — | 混合精度。在计算中使用较低精度浮点数，同时保留必要的高精度状态，以节省显存并提高速度。 |
| Learning Rate | — | 学习率。控制每次参数更新步长的超参数。 |
| Warmup | — | 学习率预热。训练初期逐步增大学习率，避免一开始更新过猛。 |
| Cosine Decay | — | 余弦衰减。按余弦曲线逐步降低学习率的调度方式。 |
| Epoch | — | 训练轮次。完整遍历一遍训练数据集称为一个 Epoch。 |
| Batch | — | 批次。一次前向和反向计算中共同处理的一组样本。 |
| Batch Size | — | 批次大小。每个批次包含的样本数量。 |
| Effective Batch Size | — | 有效批次大小。综合考虑单卡批次、梯度累积和并行卡数后的等效批次大小。 |
| Optimizer | — | 优化器。根据梯度更新模型参数的算法，本仓库训练脚本主要使用 AdamW。 |
| AdamW | Adam with decoupled Weight decay | 带解耦权重衰减的 Adam 优化器。将权重衰减与梯度更新解耦。 |
| Checkpoint | — | 检查点。训练过程中保存的模型及训练状态，可用于评测或恢复训练。 |
| Resume | — | 恢复训练／断点续训。从检查点继续训练，而不是从头开始。 |
| Overfitting | — | 过拟合。模型过度适应训练样本，导致未参与训练的数据上表现变差。 |
| Catastrophic Forgetting | — | 灾难性遗忘。学习新任务或新领域时，模型原有能力明显下降。 |
| Loss Mask | — | 损失掩码。指定哪些 Token 参与损失计算，例如屏蔽 Padding 或用户输入部分。 |
| GPU | Graphics Processing Unit | 图形处理器。本仓库中主要用于并行执行模型训练和推理计算。 |
| CPU | Central Processing Unit | 中央处理器。可执行数据处理和模型计算，但大模型训练通常比 GPU 慢。 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构。NVIDIA 提供的并行计算平台和编程体系，PyTorch 通过它调用 NVIDIA GPU。 |
| GB | Gigabyte | 吉字节，常俗称“GB”。本文中用于描述显存或存储容量。 |

## 5. 推理、部署与工具调用

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| Autoregressive Generation | — | 自回归生成。每生成一个 Token，就把它加入上下文，再继续预测下一个 Token。 |
| Decoding | — | 解码。这里主要指根据模型输出的概率选择 Token，也可指把 Token ID 还原为文本，需结合上下文判断。 |
| Greedy Decoding | — | 贪心解码。每一步都选择当前概率最高的 Token，输出通常更具确定性。 |
| Sampling | — | 采样。按照模型给出的概率分布随机选择下一个 Token。 |
| Temperature | — | 温度。调整采样分布的平滑程度；较低时更集中，较高时更随机。 |
| Top-K | — | Top-K 采样。只在概率最高的 K 个候选 Token 中进行采样。 |
| Top-p | — | Top-p 采样／核采样。只保留累计概率达到阈值 p 的候选 Token 集合。 |
| Nucleus Sampling | — | 核采样。Top-p 采样的另一种名称。 |
| KV Cache | Key-Value Cache | 键值缓存。缓存之前各层的 Key 和 Value，避免每生成一个 Token 都完整重算历史注意力。 |
| Chat Template | — | 对话模板。把 system、user、assistant 等消息转换为模型训练时使用的文本格式。 |
| Streaming | — | 流式输出。模型每生成一部分内容就返回一部分，而不是等整段回答完成后一次返回。 |
| API | Application Programming Interface | 应用程序编程接口。程序之间调用功能的约定；本仓库提供兼容 OpenAI 风格的聊天 API。 |
| HTTP | HyperText Transfer Protocol | 超文本传输协议。客户端与本地模型服务之间传输请求和响应的协议。 |
| Client | — | 客户端。向模型服务发送请求的一端，例如 `scripts/chat_api.py`。 |
| Server | — | 服务端。加载模型、接收请求并返回生成结果的一端。 |
| Tool Calling | — | 工具调用。模型按约定格式给出工具名称和参数，由外部程序真正执行工具。 |
| Function Calling | — | 函数调用。Tool Calling 的一种常见形式，模型选择函数并生成结构化参数。 |
| Tool Response | — | 工具返回结果。外部工具执行后返回给模型的内容。 |
| Agent | — | 智能体。能够根据目标进行模型生成、工具调用和环境交互的系统。 |
| Multi-turn Interaction | — | 多轮交互。用户、模型、工具或环境之间连续进行多轮消息交换。 |
| PyTorch | — | PyTorch 深度学习框架。本仓库使用它定义模型、自动求导、训练和保存权重。 |
| Transformers | — | Hugging Face Transformers 库。提供模型配置、Tokenizer、权重加载和生成等通用接口，这里不是“变形金刚”的意思。 |
| Model Conversion | — | 模型格式转换。在原生 PyTorch 权重和 Transformers 等格式之间转换，便于推理和部署。 |
| Deployment | — | 部署。把训练好的模型接入 API、Web 页面或其他应用，使其可以被持续调用。 |
| RAG | Retrieval-Augmented Generation | 检索增强生成。先检索外部资料，再把结果提供给模型生成回答；它增强的是整个系统，不等于更新模型权重。 |

## 6. LoRA 与偏好对齐

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| LoRA | Low-Rank Adaptation | 低秩适配。在冻结的原权重旁增加低秩矩阵分支，只训练少量新增参数。 |
| Low-Rank Matrix | — | 低秩矩阵。秩小于其行列维度上限的矩阵；LoRA 用两个较小矩阵近似权重增量。 |
| Rank | — | 秩。LoRA 中是低秩分支的中间维度，影响新增参数量和表达能力。 |
| Alpha / LoRA Alpha | — | LoRA 缩放参数。与 Rank 一起决定 LoRA 分支输出的缩放比例。 |
| Scaling | — | 缩放比例。本仓库中为 `lora_alpha / rank`；未显式设置 Alpha 时，默认 Alpha 等于 Rank，因此比例为 1。 |
| Linear Layer | — | 线性层。执行矩阵乘法的网络层；本仓库按层形状选择部分 Linear 层注入 LoRA。 |
| Frozen Parameters | — | 冻结参数。训练时不计算或不更新其参数；LoRA 中通常冻结基础模型主体。 |
| Trainable Parameters | — | 可训练参数。训练过程中会被优化器更新的参数。 |
| LoRA Merging | — | LoRA 合并。把 `BA × scaling` 得到的权重增量加回基础权重，形成可独立使用的完整模型。 |
| Preference Alignment | — | 偏好对齐。让模型输出更符合人类或外部评价标准所偏好的回答。 |
| DPO | Direct Preference Optimization | 直接偏好优化。利用 chosen/rejected 偏好对和参考模型直接优化策略，不需要在线 rollout。 |
| Prompt | — | 提示词／输入提示。提供给模型的问题、指令及其上下文。 |
| Chosen | — | 优选回答。偏好对中更符合目标偏好的回答，通常记作 `y_w`。 |
| Rejected | — | 劣选回答／非偏好回答。偏好对中较不符合目标偏好的回答，通常记作 `y_l`。 |
| Preference Pair | — | 偏好对。同一个 Prompt 下的一条 Chosen 和一条 Rejected 回答。 |
| Policy Model | — | 策略模型。正在被训练、负责生成回答的模型。 |
| Reference Model | — | 参考模型。通常冻结的原始模型，用于限制策略模型偏离原始行为过远。 |
| Beta | — | DPO 或强化学习中的控制系数。DPO 中影响偏好优化强度和隐式参考约束；GRPO 中通常表示 KL 惩罚系数，需结合脚本判断。 |

## 7. 强化学习与 Agentic RL

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习。根据动作产生的奖励更新策略，以提高长期或整体收益。 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习。利用人类偏好或评价信号优化模型。 |
| RLAIF | Reinforcement Learning from AI Feedback | 基于 AI 反馈的强化学习。利用 AI 模型或其他自动反馈信号优化模型；本仓库说明中也广义讨论规则和工具反馈。 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 基于可验证奖励的强化学习。通过标准答案、程序测试或规则等可验证信号计算奖励。 |
| PPO | Proximal Policy Optimization | 近端策略优化。通过限制新旧策略更新幅度等方式提高强化学习训练的稳定性。 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化。对同一 Prompt 生成一组回答，利用组内相对奖励构造优势。 |
| CISPO | Clipped Importance Sampling Policy Optimization | 裁剪重要性采样策略优化。本仓库将其作为 GRPO 流程中的一种损失变体。 |
| Policy | — | 策略。给定上下文时模型生成各 Token 的概率分布，也可代指正在训练的策略模型。 |
| Reward | — | 奖励。评价一次回答或交互好坏的数值信号。 |
| Reward Model | — | 奖励模型。对模型输出进行评分，为强化学习提供奖励信号的模型。 |
| Value Model | — | 价值模型。估计从某个状态继续行动可获得的收益，PPO 中可用于估计优势。 |
| Advantage | — | 优势值。衡量某个动作或回答相对于基准有多好，常用于决定策略更新方向和强度。 |
| Importance Sampling | — | 重要性采样。利用概率比处理行为策略与目标策略分布差异的采样和估计方法。 |
| Probability Ratio | — | 概率比。当前策略与旧策略对同一 Token 或动作赋予概率的比值。 |
| Ratio Clipping | — | 概率比裁剪。限制概率比进入策略目标的范围，避免单次策略更新过大。 |
| KL | Kullback–Leibler Divergence | KL 散度／相对熵。衡量两个概率分布的差异；训练中常用于约束策略不要偏离参考模型太远。 |
| KL Penalty | — | KL 惩罚。把当前策略相对参考策略的 KL 散度加入优化目标，限制策略变化。 |
| Rollout | — | 采样生成／轨迹采集。让当前策略生成回答或与环境交互，并收集训练所需的状态、动作和奖励。 |
| On-Policy | — | 同策略。主要使用当前或近期策略产生的新样本更新该策略。 |
| Off-Policy | — | 异策略。可以使用并非由当前策略即时产生的旧数据或其他来源数据训练。 |
| Reward Hacking | — | 奖励投机／奖励作弊。模型找到提高奖励分数但违背真实任务目标的行为，例如通过格式漏洞骗分。 |
| Agentic RL | Agentic Reinforcement Learning | 智能体强化学习。把模型生成、工具使用、环境反馈和策略优化结合起来的强化学习。 |
| Tool-Use | — | 工具使用。模型在多轮任务中选择并调用外部工具完成任务。 |
| Environment | — | 环境。接收 Agent 动作并返回结果、状态或奖励的外部系统。 |
| Environment Feedback | — | 环境反馈。工具、程序或外部环境对 Agent 行为返回的信息。 |
| Delayed Reward | — | 延迟奖励。不是每次生成立即给出，而是在多轮交互或任务完成后才结算的奖励。 |
| SGLang | — | SGLang 项目名称。本仓库可将其用作高性能生成和 rollout 引擎。 |

## 8. 知识蒸馏、MoE 与长文本

| 缩写或术语 | 英文全称（若为缩写） | 中文翻译与本仓库语境 |
|---|---|---|
| KD | Knowledge Distillation | 知识蒸馏。利用教师模型的输出或概率分布指导学生模型训练。 |
| Knowledge Distillation | — | 知识蒸馏。让学生模型学习教师模型的回答或更细粒度的分布信息。 |
| Teacher Model | — | 教师模型。为学生模型提供训练信号的模型，通常更强或拥有额外能力。 |
| Student Model | — | 学生模型。接受教师信号并被训练的模型，通常更小或更便于部署。 |
| Black-box Distillation | — | 黑盒蒸馏。只使用教师最终输出构造训练数据，本质上是基于教师答案的 SFT。 |
| White-box Distillation | — | 白盒蒸馏。除最终答案外，还利用教师的 Token 概率分布等内部输出信号。 |
| Temperature Scaling | — | 温度缩放。通过温度调整教师和学生概率分布的平滑程度，用于蒸馏中的分布匹配。 |
| T² | Temperature Squared | 温度平方。白盒蒸馏损失中常见的补偿因子，用于平衡温度缩放对梯度的影响。 |
| MoE | Mixture of Experts | 混合专家。每个输入只选择部分专家网络参与计算，以扩大总参数量而控制单次计算量。 |
| Dense Model | — | 稠密模型。每次前向计算通常使用全部模型参数，与按 Token 激活部分专家的 MoE 相对。 |
| Expert | — | 专家网络。MoE 中可被路由选择的一个前馈子网络，不一定是人类意义上的领域专家。 |
| Router | — | 路由器。根据输入为各专家计算选择分数，并决定 Token 被送往哪些专家。 |
| Top-K Routing | — | Top-K 路由。每个 Token 只选择得分最高的 K 个专家参与计算。 |
| Load Balancing | — | 负载均衡。避免大量 Token 集中进入少数专家，使专家使用更加均衡。 |
| Auxiliary Loss | — | 辅助损失。主语言模型损失之外的训练项；MoE 中常用于改善专家负载均衡。 |
| Total Parameters | — | 总参数量。模型包含的全部参数数量。 |
| Activated Parameters | — | 激活参数量。处理一个 Token 时实际参与主要计算的参数数量。 |
| Long Context | — | 长上下文。需要模型同时利用较长输入、历史对话或生成内容的场景。 |

## 9. 常见代码参数与字段

以下不是需要死记的英文单词，而是阅读和修改本仓库代码时经常遇到的名称。

| 代码名称 | 英文含义 | 中文翻译与本仓库语境 |
|---|---|---|
| `input_ids` | Input Token IDs | 输入 Token 编号。形状通常为 `[batch, sequence_length]`。 |
| `labels` | Labels | 训练目标标签。值为 `-100` 的位置不参与本仓库的交叉熵损失。 |
| `attention_mask` | Attention Mask | 注意力掩码。区分有效 Token 与 Padding 等需要屏蔽的位置。 |
| `hidden_size` | Hidden Size | 隐藏层维度。默认模型中为 768。 |
| `num_hidden_layers` | Number of Hidden Layers | Transformer Block 数量。默认模型中为 8。 |
| `max_seq_len` | Maximum Sequence Length | 最大序列长度。训练脚本中主要控制样本截断长度，不等同于位置编码结构上限。 |
| `max_new_tokens` | Maximum New Tokens | 最大新生成 Token 数。只限制本次回答生成，不包含已有输入。 |
| `max_gen_len` | Maximum Generation Length | 最大生成长度。强化学习脚本中限制单次 rollout 的回答长度。 |
| `max_total_len` | Maximum Total Length | 最大总长度。Agent 训练中限制最终上下文总长度。 |
| `batch_size` | Batch Size | 每个批次的样本数。 |
| `epochs` | Epochs | 训练轮数。 |
| `learning_rate` | Learning Rate | 优化器的学习率。 |
| `accumulation_steps` | Gradient Accumulation Steps | 梯度累积步数。累计多少个小批次后执行一次参数更新。 |
| `lora_rank` | LoRA Rank | LoRA 低秩分支的中间维度。 |
| `lora_alpha` | LoRA Alpha | LoRA 缩放参数，与 `lora_rank` 一起决定缩放比例。 |
| `in_features` | Input Features | 线性层的输入特征维度。 |
| `out_features` | Output Features | 线性层的输出特征维度。 |
| `do_sample` | Do Sampling | 是否使用随机采样生成；为假时通常采用确定性的最高概率选择。 |
| `temperature` | Temperature | 采样温度。 |
| `top_p` | Top-p | 核采样的累计概率阈值。 |
| `top_k` | Top-K | 采样时保留的高概率候选 Token 数量。 |
| `use_cache` | Use Cache | 是否使用并返回 KV Cache。 |
| `chosen` | Chosen Response | DPO 样本中的优选回答。 |
| `rejected` | Rejected Response | DPO 样本中的劣选回答。 |
| `num_generations` | Number of Generations | GRPO 等流程中每个 Prompt 生成的候选回答数量。 |
| `reward_model_path` | Reward Model Path | 奖励模型的本地路径或模型路径配置。 |
| `use_moe` | Use Mixture of Experts | 是否使用 MoE 架构，不能用来把已训练 Dense 权重直接变成训练好的 MoE。 |
| `from_weight` | From Weight | 训练或推理从哪一份基础权重开始加载。 |
| `save_weight` | Save Weight | 保存权重时使用的名称前缀，不是单独某个张量的权重值。 |
| `open_thinking` | Open Thinking | 是否开启显式思考输出；具体格式由 Chat Template 和训练数据共同决定。 |

## 10. 容易混淆的术语对照

| 术语组合 | 应如何区分 |
|---|---|
| Pretraining 与 SFT | 预训练主要学习通用文本的下一 Token 预测；SFT 使用对话或指令样本学习期望的回答行为。 |
| SFT 与 DPO | SFT 模仿目标回答；DPO 同时利用优选和劣选回答学习相对偏好。 |
| DPO 与 GRPO | DPO 使用静态偏好对，不在线生成训练候选；GRPO 对当前策略生成的一组回答计算相对奖励并更新策略。 |
| Reward Model 与 Value Model | 奖励模型给回答评分；价值模型估计状态的未来收益，两者职责不同。 |
| Token 与字符 | Token 是 Tokenizer 的切分单位，一个 Token 不一定等于一个汉字、一个单词或一个字符。 |
| Logits 与概率 | Logits 是模型原始分数；经过 Softmax 并满足相应条件后才形成用于采样的概率分布。 |
| `max_seq_len` 与 `max_new_tokens` | 前者通常控制训练样本或 Prompt 长度，后者控制推理时允许新增的回答长度。 |
| 上下文结构上限与有效上下文 | 前者表示代码和位置编码能够容纳的位置范围，后者表示模型经过训练后仍能较可靠利用的范围。 |
| RoPE 外推与长上下文训练 | RoPE 外推只处理位置表示问题；长上下文训练还需要让模型学习如何利用远距离信息。 |
| LoRA 与全参数微调 | LoRA 只训练低秩新增参数；全参数微调更新模型主体参数，二者在成本、表达能力和遗忘风险上不同。 |
| Tool Calling 与工具执行 | 模型只生成工具名称和参数；真正的查询、计算或外部操作由程序执行。 |
| Agent 与普通聊天模型 | 普通聊天模型主要生成下一条回答；Agent 还可以围绕目标进行多轮决策、工具调用和环境交互。 |
| Dense 与 MoE | Dense 通常每次使用全部参数；MoE 每个 Token 只激活部分专家，总参数量不等于激活参数量。 |
| 黑盒蒸馏与白盒蒸馏 | 黑盒主要学习教师最终回答；白盒还学习教师的 Token 概率分布等更细粒度信号。 |
| Loss 下降与能力提升 | Loss 只反映当前训练目标上的拟合程度，必须结合留出集、固定测试和通用能力回归测试判断实际效果。 |
