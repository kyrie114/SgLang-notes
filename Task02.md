# Task 2｜从 0 开始理解推理（Part I 基础概念）

2026-12-17 · [Zero to SGLang 课程 Part I](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

这一课是纯概念课，覆盖 Part I 的第 1-5 章：LLM 入门、推理入门、GPU 入门、KV Cache、Benchmark。没有代码要求，但我用本地 Qwen3-0.6B 的真实配置做了几个计算来验证理解（见文末实践部分）。

## 这一课到底在讲什么

一句话概括：**LLM 推理是"逐 token 的自回归生成"，prefill 阶段算力密集、decode 阶段带宽密集，KV Cache 是贯穿全程的核心数据结构，而 benchmark 是量化验证一切优化的标尺。**

后面 Part II 要手搓 mini-sglang，每一个优化（KV Cache、Continuous Batching、PagedAttention、RadixAttention）都是在解决这一课提出的某个具体问题。所以这一课是地基。

## 第 1 章 LLM 入门：我抓到的重点

LLM 的本质是"给定前文，预测下一个 token 的概率分布"。所有看似高级的能力（推理、写代码、翻译）都是这个简单任务在大规模下涌现的。

**Transformer 四大组件**，我用自己的话复述一遍：

1. **位置编码**：自注意力本身不知道 token 顺序（"我爱你"和"你爱我"在它看来是一堆词的集合），所以要显式注入位置信息。原始 Transformer 用正余弦公式，好处是无需训练、天然支持相对位置。现代模型多用 RoPE。
2. **多头注意力**：把 d_model 维拆成 h 个头，每个头在低维子空间独立算注意力，再从不同角度捕捉依赖。本质还是加权求和——Q 和 K 算匹配度（注意力分数），再用分数对 V 加权。
3. **层归一化 + 残差连接**：残差让梯度有"直通车"，至少保证输出≈输入不会更差；归一化把相加后的分布拉回稳定范围。两者结合才能训练很深的网络。现代模型用 RMSNorm + Pre-Norm。
4. **前馈网络（FFN）**：先升维（512→2048）再降维，中间过激活函数。激活函数必须非线性，否则多层网络退化成单层线性模型。

**关键基础概念**（后面会反复用到）：
- **Token**：文本被分词器切成的最小单位，模型处理的是 token id。Qwen 系列约 1 个汉字 ≈ 1 个 token 多一点。
- **上下文窗口**：一次能处理的最大 token 数，是模型的"工作记忆"上限。
- **自回归生成**：每次把已生成的内容拼回输入，预测下一个 token，循环直到停止。

## 第 2 章 推理入门：prefill vs decode（本课核心）

这是整门课最重要的一章。我把训练 vs 推理、prefill vs decode 的对比整理成一张表：

| 维度 | 训练 | 推理 |
|------|------|------|
| 目标 | 优化参数 | 用固定参数生成输出 |
| 前文来源 | 标注数据的真实序列 | prompt + 已生成 token |
| 并行性 | 因果掩码下**所有位置并行** | **步间串行、步内并行** |
| 计算 | 前向 2N + 反向 4N = 6N FLOPs/token | 仅前向 2N FLOPs/token |

**为什么推理必须串行**：生成第 i 个 token 需要前 i-1 个 token 作为输入，而第 i-1 个又是模型自己生成的——这是个依赖链，没法跳着算。但每一步**内部**的矩阵运算（QKV 投影、注意力、FFN）是高度并行的。

**一个 token 的生命周期**：请求调度 → **Prefill**（整段 prompt 一次前向，建 KV Cache，出第一个 token）→ **Decode**（逐个生成，每步读 KV Cache + 追加新 KV）→ 输出返回。

**Prefill 和 Decode 的本质差异**（这是 Roofline 分析的源头）：

| | Prefill | Decode |
|---|---------|--------|
| 处理对象 | 整段 prompt（N 个 token 一起） | 每次 1 个新 token |
| 计算形态 | 批量矩阵乘 **GEMM** | 矩阵-向量乘 **GEMV** |
| 算术强度 | 高（随 N 增长） | 极低（趋近 1） |
| 瓶颈 | 算力（compute-bound 倾向） | **显存带宽**（memory-bound） |
| 关键优化 | 批处理、算子融合、Tensor Core | 量化、KV Cache 复用、Continuous Batching |

**Roofline model**——我理解它是一个"判断瓶颈的诊断工具"：
- 横轴是**算术强度 AI**（每搬 1 字节数据做多少次浮点运算），纵轴是实际性能。
- **拐点 = 峰值算力 ÷ 内存带宽**。AI 低于拐点 → memory-bound（计算单元在等数据）；AI 高于拐点 → compute-bound（带宽供得上，算力打满）。
- 课程用 LLaMA-7B + A100 算例：拐点 ≈ 195 FLOP/Byte，prefill（N=100）AI≈100，decode AI≈1。所以 decode 永远在 memory-bound 区。

**实际场景的瓶颈**：
- **Agent 协作**：每次工具调用都要重新 prefill 累积的上下文（重复 prefill + 上下文膨胀），prefill 成本持续上升。
- **多轮对话**：每轮都要处理完整历史，TTFT 随轮次线性增长；长上下文的 KV Cache 占几十 GB，压垮并发。

## 第 3 章 GPU 入门：硬件为什么长这样

这一章解释"为什么推理离不开 GPU"，我从硬件设计哲学角度理解：

- **CPU 优化延迟**（单个任务最快完成）：大量晶体管用于控制逻辑、分支预测、缓存，核心少而强（4-64 个）。
- **GPU 优化吞吐**（所有任务整体最快完成）：大部分晶体管是计算单元（ALU），核心多而简（A100 有 6912 个 FP32 核心），用少量控制逻辑协调海量并行。
- LLM 推理是"大量简单乘加"（矩阵运算），正好是 GPU 擅长的；且 GPU 用 Warp 切换**隐藏访存延迟**，恰好契合 decode 阶段"计算单元等数据"的痛点。

**A100 层级结构**（从大到小）：GPC → TPC → **SM（流式多处理器，执行基本单元）** → CUDA Core / Tensor Core。
- **Tensor Core** 是专为矩阵乘加（MMA）设计的硬件，支持 TF32/FP16/BF16/INT8 等精度，是算力主力。
- **2:4 结构化稀疏**：权重每 4 个连续值强制至少 2 个为 0，硬件跳过零值计算，FP16 算力直接翻倍（312→624 TFLOPS）。

**SIMT 执行模型**：线程以 **Warp（32 线程）** 为调度最小单元，同一条指令广播给 32 个线程各算各的数据。关键陷阱是 **Warp Divergence**——同一 Warp 内如果有线程走了不同分支，两条路径只能串行执行，性能近乎减半。

**内存层次**（越靠近计算单元越快越小）：
| 层级 | 位置 | 容量 | 延迟 |
|------|------|------|------|
| 寄存器 | SM 内，线程私有 | 256KB/SM | ~0 |
| L1/共享内存 | 每 SM | 192KB | ~20-33 周期 |
| L2 | 全 GPU 共享 | 40MB | ~200 周期 |
| 全局内存（HBM） | 片外显存 | 80GB | ~290 周期 |

**内存墙**是核心矛盾：算力增长远快于带宽增长，所以 decode 这种"搬大量权重做少量计算"的任务被带宽卡死。

## 第 4 章 KV Cache：推理的核心数据结构

**为什么需要 KV Cache**：Decode 每生成 1 个 token，都要 attend 全部历史 token 的 K 和 V。如果不缓存，每步都要重新线性投影计算所有历史 token 的 K、V——计算量随长度平方增长。缓存 K、V 后，每步只算新 token 的 Q/K/V，把新 K/V 追加进缓存。

**Q 为什么不缓存**：Q 只用于"当前这一次"注意力计算，下一步的 Q 是新 token 的，历史 Q 永远复用不到。K、V 才会被后续每一步反复读取。

**KV Cache 生命周期**：分配 → Prefill 批量写入 → Decode 反复读取并追加 → 请求结束释放回空闲池（或保留给 Prefix Caching 复用）。

**显存占用公式**（我背下来了，后面算并发容量全靠它）：

```
KV_bytes = 2(K和V) × L(层) × tokens × n_kv(KV头数) × d_h(头维度) × s(字节数) × B(batch)
```

注意是 **n_kv 不是 n_q**——现代模型用 GQA（分组查询注意力），KV 头数比 Q 头数少，直接砍带宽。Qwen3-0.6B 就是 16 个 Q 头但只有 8 个 KV 头。

**为什么 KV Cache 是长上下文瓶颈**：
- 激活值是**临时**的，算完就能复用；KV Cache 必须**跨 Decode step 持久保存**，按层按 token 线性增长。
- 短上下文时权重还是显存大头；长上下文或高并发时 KV Cache 迅速反超权重。

**Naive 管理的问题**（这是 Part II 要解决的）：给每个请求分配连续显存会导致碎片、预留浪费、无法共享相同前缀、不利于 Continuous Batching。所以有了 PagedAttention（分页）和 RadixAttention（前缀树复用）。

## 第 5 章 Benchmark：量化的标尺

**两类 benchmark 别混淆**：
- **模型能力 benchmark**（MMLU/GSM8K/HumanEval）：测"答得好不好"。
- **推理负载 benchmark**（本章重点）：测"跑得快不快、稳不稳"，输出 TTFT/TPOT/吞吐/分位数。

**核心指标**（我按一次请求的时间轴理解）：

| 指标 | 含义 | 对应阶段 |
|------|------|---------|
| **TTFT** | 请求发出到第一个 token | 排队 + Prefill |
| **TPOT** | 除首 token 外平均每个 token 生成时间 | Decode |
| **ITL** | 相邻两 token 间隔（逐次观测，暴露抖动） | Decode |
| **E2E** | 整请求总时长 | 全部 |
| **Throughput** | 单位时间产出（token/s） | 系统 |
| **Goodput** | 满足延迟约束前提下的吞吐 | 系统 |

**关键关系**：E2E = TTFT + TPOT × (输出 token 数 - 1)。所以**长输出场景优化 TPOT 收益大，短输出长输入（文档问答）优化 TTFT**。

**延迟要看分位数不看均值**：P99 代表最慢的 1% 请求，是稳定性要守住的线。均值会被长尾拉高，掩盖真实体验。

**吞吐和延迟此消彼长**：并发越高 batch 越大，吞吐越高但 TTFT 越差。存在一个"吞吐接近上限而 TTFT 尚未失控"的甜区。这也是为什么业界更爱用 Goodput（超限的请求不计入）。

**常见误区**（挑我印象深的）：
- 只看吞吐不看延迟——并发 64 吞吐高但 P99 TTFT 从 300ms 恶化到 3s，实时业务直接挂。
- 未预热就统计——冷启动的 CUDA 初始化开销混进结果。
- 跨模型直接比 token/s——不同 tokenizer 切出的 token 数不同，不可比。

## 实践验证：用本地 Qwen3-0.6B 的真实配置算一遍

光看公式容易忘，我写了个脚本 `code/inference_analysis.py`，用本地 `models/Qwen3-0.6B/config.json` 的真实参数（L=28 层、n_kv=8、d_h=128、bf16）把第 2、4 章的计算跑了一遍。运行：

```bash
.venv/bin/python code/inference_analysis.py
```

**1. KV Cache 显存占用**（验证第 4 章公式）

```text
单请求    100 tokens:    10.94 MB
单请求   1000 tokens:   109.38 MB
单请求   4096 tokens:   448.00 MB
单请求  32768 tokens:  3584.00 MB
8 并发 x 32K tokens:    28.00 GB
32 并发 x 32K tokens:   112.00 GB
decode 每生成 1 token 新增: 0.1094 MB
```

我的解读：单条 32K 上下文就要 3.5 GB，32 并发直接 112 GB——**这还没算模型权重**（0.6B 模型权重才 ~1.2 GB）。这就是为什么长上下文 + 高并发场景 KV Cache 是显存头号杀手，也是 PagedAttention/RadixAttention 要解决的问题。而 decode 每 token 只新增 0.1 MB，单看很小，但架不住累积。

**2. Roofline 拐点**（本机 RTX 5080：峰值 ~170 TFLOPS BF16，带宽 ~960 GB/s）

```text
拐点 = 177.1 FLOP/Byte（AI 低于此值 => memory-bound）

GEMM 算术强度随矩阵规模变化（bf16）:
  M=    1: AI=  1.00 FLOP/B -> memory-bound
  M=   32: AI= 30.12 FLOP/B -> memory-bound
  M=  256: AI=170.67 FLOP/B -> memory-bound
  M= 2048: AI=409.60 FLOP/B -> compute-bound
```

我的解读：M 是参与计算的 token 数。decode 时 M=1（每次只算 1 个新 token），AI 恒等于 1，离拐点 177 差着两个数量级，**铁定 memory-bound**。只有 prefill 把 M 堆到 2048 以上，AI 才越过拐点变成 compute-bound。这完美印证了第 2 章"prefill 吃算力、decode 吃带宽"。

**3. decode 单 token 的账**（memory-bound 的本质）

```text
模型权重读取: ~1.12 GB
理论最短搬运时间(960GB/s): 1.25 ms
对应生成速率上限: 800 token/s（还没算KV cache读取）
=> 计算单元在等数据，瓶颈是带宽，不是算力
```

我的解读：就算 960 GB/s 满速搬，每生成 1 个 token 光搬权重就要 1.25 ms，理论上限 800 token/s。实际 Qwen3-0.6B 在我这卡上跑不到这个数，因为还要读不断增长的 KV Cache、采样、调度开销。这解释了为什么 **decode 提速的核心手段是量化（把权重从 2 字节压到 1 甚至 0.5 字节，搬运量直接减半）和 KV 复用**，而不是堆算力。

## 这一课和后面课程的联系

这一课提出的每个问题，都是 Part II 手搓 mini-sglang 的一个里程碑：

| 这一课的问题 | Part II 对应的实现 |
|-------------|------------------|
| decode 重复计算历史 K/V | 第 4 章 KV Cache 优化 |
| 单请求串行、GPU 空闲 | 第 6 章 Continuous Batching |
| KV Cache 连续分配的碎片/浪费 | 第 7 章 Paged KV Cache |
| 多请求重复 prefill 相同前缀 | 第 8 章 RadixAttention |
| 怎么证明优化有效 | 第 5 章的 benchmark 方法贯穿始终 |

## 自测题答案要点（对照第 2、4、5 章）

1. **训练 vs 推理**：训练并行优化参数（6N FLOPs/token，含反向），推理串行生成（仅前向 2N/token）。推理的"步间串行"源于自回归依赖，"步内并行"源于矩阵运算。二者闭环：训练塑造能力，推理暴露缺陷并指导训练。
2. **Prefill vs Decode**：前者 GEMM、高 AI、compute-bound 倾向；后者 GEMV、AI≈1、memory-bound。优化方向分别是堆并行度 vs 减搬运（量化/KV 复用）。
3. **Roofline**：横轴 AI（FLOP/Byte）、纵轴性能（FLOP/s），拐点=峰值算力/带宽，用来判断任务卡在算力还是带宽。
4. **KV Cache 显存**：`2×L×tokens×n_kv×d_h×s×B`，注意用 n_kv（GQA）不用 n_q。
5. **长输出优化 TPOT、短输出长输入优化 TTFT**：因为 E2E = TTFT + TPOT×(len-1)，长输出时 TPOT 项占大头。