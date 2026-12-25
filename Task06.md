# Task 6｜前向与生成（Part II 第 3 章）

2026-12-24 · [Zero to SGLang 课程 Part II 第 3 章](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

前两章看了引擎外围：请求怎么流转、模块怎么分工。这一章进入模型内部，讲一个 token 从输入表示到 Forward Pass 产生 logits、再到采样变成下一个 token 的完整链路。对照的源码还是 mini-sglang `9a91cfa`，本地 `.ref/mini-sglang` 已核对过关键位置。

## 概念部分：从文本到下一个 token

### 前向链路全貌

```
原始文本 → tokenizer 切分映射为 token id → embedding 查表 [B,T,d_model]
→ 位置编码 → N 层 Transformer Block → final norm → LM Head → logits
→ softmax + 采样 → 下一个 token → 追加到序列，循环
```

![tokenize 与 embedding](images/tokenize与embedding.png)

**tokenizer 只做映射**：把文字切成 token（BPE/WordPiece/SentencePiece 等切分方法），再映射成整数 ID。它不理解语义、不参与计算。**embedding 是查找表**：形状 `[vocab_size, d_model]`，id=123 就去第 123 行取向量。一句话变成一串 ID，查表后变成 `[B, T, d_model]`，从这一刻起模型内部只处理向量，不再处理文字。

**位置编码**：embedding 查表按 ID 取行，与位置无关——"猫追狗"和"狗追猫"的 token 集合一样但意思完全不同。所以要把"第几个 token"注入向量。现代主流是 RoPE：不额外加向量，在 Attention 里对 Q/K 做旋转，让点积结果携带相对位置信息。

### Attention 与 Block

Attention 是第一个让 token 之间交换信息的站。之前每个 token 的向量互相不知道对方存在。

- **Q/K/V 投影**：同一个输入向量投影到三个空间。Q 是"我在找什么"，K 是"我有什么"，V 是"我实际传递什么"。
- **多头拆分**：切成 H 个头独立算 Attention 再拼回，不同头关注不同模式。
- **Causal mask**：把未来位置的分数设为负无穷，保证第 t 个 token 只能看到 1 到 t，不能偷看后面。这是自回归生成在模型结构上的保证。

一个 Transformer Block 做两件事：

![Transformer Block 结构](images/transformerBlock结构.png)

- **Attention 是跨 token 的**，做信息交换
- **MLP 是单 token 的**，对每个位置独立做非线性变换，让 token 自己消化收集来的信息
- **残差**让梯度直通深层，模型堆很多层不退化；**Pre-Norm** 把 Norm 放子层之前，深层训练更稳定

堆 N 层后，每个 token 的向量经过 N 轮信息交换和变换，变成高度上下文化的表示，最后接 final norm 稳定到统一尺度。

### LM Head：从向量到 logits

final norm 输出 `[B, T, d_model]`，但我们想要的是"下一个 token 是什么"。**LM Head 本质就是一个线性层**，把最后一层隐藏状态映射到整个词表空间，得到每个 token 的**未归一化分数 logits**。

logits 不是概率——没归一化，可以为负，不求和为 1。第 t 个位置的 logits 表示"给定前 t 个 token，下一个 token 是谁"的分数。训练时用所有位置算交叉熵；**推理时只取最后一个位置**。

### 采样：从分数到选择

logits 经 softmax 变成概率分布，再按策略选 token。语言生成是开放、多解、概率性的任务，所以需要采样——相同提示词生成不同结果，就是采样随机性造成的。

| 策略 | 作用 | 说明 |
|---|---|---|
| Greedy | 直接取 argmax | 确定性，适合事实问答，易重复死板 |
| Temperature | 缩放 logits 差异 | T<1 分布更尖锐更确定；T>1 更平坦更随机；T→0 退化为贪心 |
| Top-k | 固定保留前 k 个候选 | 截掉长尾低概率 token，重新归一化再采样 |
| Top-p | 动态保留累计概率到 p 的最小集合 | 候选数量由分布形状决定 |

公式：$p_i = \exp(\text{logit}_i / T) / \sum_j \exp(\text{logit}_j / T)$。Top-k/Top-p 都是在"多样性"和"连贯性"之间做平衡：词表几十万 token，很多低概率 token 数量庞大，直接按完整分布采样偶尔会抽到离谱的词。

### 自回归生成循环

![自回归生成循环](images/自回归生成循环.png)

生成不是一次完成，是循环：预测下一个 token → 追加到序列末尾 → 用更新后的序列继续预测，直到停止。每一步只依赖当前及之前的 token（因果掩码保证）。训练时真实答案已知可并行算所有位置；推理时下一个 token 必须模型自己生成，只能串行。

停止条件：采到 EOS、达到 max_new_tokens、达到最大上下文长度。

### Prefill 与 Decode：同一循环的两个阶段

关键抓一点：**哪些 token 已经知道，哪些必须等模型自己生成**。

- **Prefill**（生成第一个新 token 之前）：输入是完整提示词，所有 token 已知，可整段一次性并行计算，因果掩码下每个位置仍只看到自己和之前。任务三件事：并行处理提示词、建 KV Cache、产出第一个新 token。决定 TTFT。
- **Decode**（之后）：下一个 token 依赖刚生成的 token，无法一次算出所有未来 token，只能串行循环：上一步 token 作输入 → 结合缓存历史算隐藏状态 → LM Head 得 logits → 采样 → 追加。每步只处理一个新 token，计算量小但要重复很多次，且每步读全部权重和缓存历史。决定 TPOT。

Prefill 计算密集（GEMM，瓶颈算力），Decode 显存带宽密集（GEMV，瓶颈数据搬运）——和第 2 章的 Roofline 分析完全对上。代码里也看得到这个结构：第一次前向传完整提示词得到第一个 token 和缓存，之后循环每次只传上一个 token 和缓存。

### 常见概念速查

| 概念 | 含义 |
|---|---|
| Hidden State | 每层输出的向量表示 `[B,T,d_model]`，从静态 token 身份变成上下文化表示 |
| Causal Mask | 未来位置分数设负无穷，自回归的结构保证 |
| LM Head | 最顶部线性层，隐藏状态 → 词表打分 |
| logits | 未归一化原始分数，不是概率 |
| Softmax | logits → 概率分布（非负、和为 1） |
| TTFT | 首 token 延迟，主要受 Prefill 影响 |
| TPOT | 每 token 平均延迟，主要受 Decode 影响 |

### 现代变体（只列名词）

| 模块 | 基础 | 现代变体 |
|---|---|---|
| FFN | 稠密 MLP | MoE（Router 选 top-k 专家） |
| Attention | MHA | MQA / GQA（共享 KV 头，减显存带宽） |
| Norm | LayerNorm | RMSNorm（去均值中心化） |
| Norm 位置 | Post-Norm | Pre-Norm |
| 位置编码 | 正弦/学习绝对 | RoPE |
| Attention 计算 | 标准 | FlashAttention（IO 感知） |

变体不改变前向本质：token → embedding → N 层 Block → LM Head → logits，只是模块用了更现代的实现。

## 代码走读：mini-sglang 的 Qwen3 实现

### 模型整体前向

`Qwen3Model.forward`：查 Embedding 表 → 依次过 Decoder Layer → 归一化：

```python
x = self.embed_tokens.forward(input_ids)
residual = None
for layer in self.layers.op_list:
    x, residual = layer.forward(x, residual)
return self.norm.forward(x, residual)[0]
```

注意布局差异：概念篇的 `[B,T,C]` 是便于解释的规则 batch 布局；mini-sglang 把本轮要算的 token 打包为一维，隐藏状态 `[N,C]`（N 是本轮 token 总数）。两种表示不要混用。

### 一个 Decoder Layer 只有五行

```python
x, residual = self.input_layernorm.forward(x, residual)
x = self.self_attn.forward(x)
x, residual = self.post_attention_layernorm.forward(x, residual)
x = self.mlp.forward(x)
return x, residual
```

源码里没有显式的 `x + attention(x)`——**相加被放进了 RMSNormFused**。首次调用保存原始 x 为 residual 并返回归一化结果；后续调用把当前结果加到 residual 再归一化。展开后数学顺序仍是 `h = x + Attention(RMSNorm(x))`，`out = h + MLP(RMSNorm(h))`，同时传 x 和 residual 是为了融合这些操作。

### QKV、RoPE 与因果 Attention

`RopeAttn.forward`（`models/utils.py`，启用 `has_qk_norm=True`）：

```python
qkv = self.qkv_proj.forward(x)   # 合并三个线性投影
o = self.attn.forward(qkv)
return self.o_proj.forward(o)
```

进入 `AttentionLayer.forward` 后按 Q/K/V 拆开；**Q/K 沿每个头最后一维做 RMSNorm，再按位置应用 RoPE；V 不做 RoPE**。最后交给 Attention 后端，输出投影把所有 Q 头结果映射回 C。

GQA 要求 Hq 能被 Hkv 整除，多个 Q 头共享一组 K/V。教学版展开（非 GPU 后端源码）：

```python
groups = q.shape[1] // k.shape[1]
k = k.repeat_interleave(groups, dim=1)   # 显式复制只为看清矩阵运算
v = v.repeat_interleave(groups, dim=1)
scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
allowed = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()  # 下三角掩码
scores = scores.masked_fill(~allowed, float("-inf"))
attention = scores.float().softmax(dim=-1).to(q.dtype) @ v
```

### 门控 MLP

```python
gate_up = self.gate_up_proj.forward(x)   # 合并投影得 gate 与 up
y = self.act_fn(gate_up)                # silu(gate) * up
return self.down_proj.forward(y)
```

MLP 逐 token 变换特征，token 间信息交换由 Attention 完成。

### 只取最后位置的 logits

`ParallelLMHead.forward`：prefill 时先用 `get_last_indices` 选出**每条请求最后一个位置**的隐藏状态，再做词表投影。供采样用的是每条请求一行的 logits，不是全部 `[B,T,V]` 行。

为什么？输入 `[1,2,3]` 时，位置 2 的 logits 预测"读完 3 后的下一个 token"；前面位置的 logits 对应更早的预测，不能拿来继续当前前缀。这就是引擎比概念示例省掉的全位置计算。

### 生成循环的教学版

单请求、无 KV Cache 的教学简化（连接概念与真实引擎，不是 mini-sglang 的 API）：

```python
@torch.inference_mode()
def generate(forward_all, tokens, max_new_tokens, eos_id=None):
    output = []
    for _ in range(max_new_tokens):
        logits = forward_all(tokens)[0, -1]    # 只取最后位置
        token = int(logits.argmax())
        output.append(token)
        tokens = torch.cat((tokens, tokens.new_tensor([[token]])), dim=1)
        if token == eos_id:
            break
    return output
```

每轮只做"前向 → 选 token → 追加到前缀"。**这个版本会反复计算整个前缀**——正好引出下一章 KV Cache 要消除的重复工作。

真实引擎把循环分散在调度器与引擎中：`Engine.forward_batch` 算 logits 后调 `Sampler.sample`（`engine.py:202`）：全贪心 batch 直接 argmax；其他情况进温度 + Top-k/Top-p 路径。采样只负责选 token，输出长度与 EOS 由调度器处理。

### 用形状与因果性自查

纸上推演 `B=1,T=3,C=32,Hq=4,Hkv=2,D=8,V=64`：

| 位置 | 张量形状 |
|---|---|
| 输入 / Embedding | `[1,3]` / `[1,3,32]` |
| Q / 原始 K、V | `[1,4,3,8]` / `[1,2,3,8]` |
| Attention 分数 | `[1,4,3,3]` |
| 全位置 logits / 下一步分数 | `[1,3,64]` / `[1,64]` |

检查三个关系：修改未来输入不应改变较早位置的输出；每步只追加一个新 token；达到长度上限或 EOS 后停止。`head_dim` 是独立配置，不能一概假设 `C = Hq × D`。

## 这一章的收获

一次前向沿 Embedding → Decoder Layer → LM Head 得到预测分数；生成循环从**最后一个位置**选 token，再更新前缀。mini-sglang 用打包输入、融合残差和最后位置选择组织同一套计算——读源码时要能把数学步骤和张量布局对应起来。

两个留给下一章的钩子：无缓存生成循环**重复计算整个前缀**（KV Cache 消除它）；LM Head 只取最后位置（prefill 省掉的全位置词表投影）。

## 源码验证

课程提到的关键位置都在本地克隆（`9a91cfa`）核对过：`Qwen3DecoderLayer.forward` 五行主体、`RMSNormFused` 融合残差、`ParallelLMHead` 的 `get_last_indices`（`layers/embedding.py:93`）、`engine.py:202` 的 `sampler.sample` 调用、`RopeAttn`/`GatedMLP`（`models/utils.py`）。