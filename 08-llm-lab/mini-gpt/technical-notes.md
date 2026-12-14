# 技术笔记：字符级 Mini GPT 从零预训练

## 项目解决什么问题

用一个小型、可读的 Decoder-only Transformer，把“下一个 token 预测”完整跑通。语料只有约 111.5 万字符，模型只有 35 万参数，目标是学习和解释训练流程，不是做通用聊天模型。

## 核心算法

1. 字符级 tokenizer 将 65 种字符编码成 0–64 的整数。
2. token embedding 与 position embedding 相加。
3. 三层 Transformer decoder 使用四头 causal self-attention；下三角 mask 阻止当前位置看见未来字符。
4. 每层再通过 4 倍宽度的 GELU 前馈网络，并使用 residual connection 和 LayerNorm。
5. 线性输出头与 token embedding 权重共享，输出下一个字符的 logits，以 cross-entropy 训练。
6. AdamW 更新参数；梯度范数裁剪为 1.0。

## 代码、输入和输出

- 模型、训练循环、损失评估及生成：`src/train_gpt.py`
- 单独从 checkpoint 补出指标和注意力数据：`src/recover_artifacts.py`
- 训练参数：`configs/training.json`
- 输入：`data/tinyshakespeare.txt`，公开文本语料。
- 主要输出：`results/run-02/model.pt`、`training.csv`、`metrics.json`、`generations.json`、`attention-sample.npy`、`tokenizer.json`。

## 参数作用和选择原因

context length 96 限制每次预测可看的字符窗口；embedding 维度 96、4 个 attention head、3 个 block 形成一个可在 CPU 快速运行的浅层 GPT。batch size 32 降低梯度噪声；学习率 0.0005 与 AdamW 适合小模型快速验证。dropout 0.1 和 weight decay 0.01提供轻量正则。800 步实验约 64 秒，便于复现和查看阶段变化。

## 实验结果意味着什么

训练批次测试损失估计从 4.1914 降至 2.2010 nats/character；验证损失从 4.1955 降至 2.2054。另对末尾连续测试段按完整 96 字符块评估，平均损失为 2.2005 nats/character（3.1747 bits/character）。模型确实学到字符与词形的统计规律，但样本文本仍会出现不连贯语句。数据规模、训练步数和单 seed 都不足以支持更强的泛化结论。

## 如何扩展

- 增加参数量或训练步数，并用多 seed 与固定 test block 比较。
- 换成字节对或 BPE tokenizer，比较字符级与子词级上下文效率。
- 对数据按戏剧/场景划分，减少相邻文本泄漏并控制分布差异。
- 加入学习率 warmup、cosine decay、weight tying ablation 或不同 context 长度实验。
- 记录每层多个 head 的 attention 和 logits，仅在明确标注的提示样本上可视化。

## 面试问答

### 1. 为什么 causal mask 必不可少？

否则位置 t 可读取 t+1 之后的字符，训练时会泄漏答案；推理时又没有这些未来 token，形成训练与推理不一致。

### 2. Attention 的缩放因子为何是 `1/sqrt(d_head)`？

点积的方差随 head 维度增加，缩放可避免 softmax logits 过大后饱和，使梯度更稳定。

### 3. 本项目的 tokenizer 有什么局限？

每个字符都是一个 token，词表很小但序列更长；它适合展示语言模型机制，不适合高效处理自然语言或多语种。

### 4. 为什么保留验证集和测试集？

训练集用于更新权重，验证集用于观察开发过程，测试集留作最终泛化检查，避免用测试结果调参。

### 5. Cross-entropy 如何解释？

它衡量真实下一个字符在预测分布下的负对数概率。值越低表示模型对实际字符分配了越高概率；字符级 bits-per-character 等于 nats 损失除以 `ln(2)`。

### 6. Weight tying 有什么作用？

输入 embedding 与输出分类头共享矩阵，减少参数，并让输入字符表示与输出类别方向共用同一表示空间。

### 7. Dropout 在训练和生成时有什么区别？

训练时随机丢弃激活以正则；评估和生成要调用 `model.eval()` 关闭 dropout，避免输出随层内随机掩码变化。

### 8. 为什么测试集采用连续切分是一个局限？

文本按戏剧顺序排列，末尾 test 可能包含不同角色或文体分布；需要按剧目分层或多段切分来验证稳健性。

### 9. 这个项目能说明“训练了 ChatGPT”吗？

不能。它是 35 万参数、65 字符词表、单语料 800 步的演示型语言模型，没有预训练权重，也没有指令微调、偏好优化或聊天能力评测。
