# Task 4｜mini-sglang：推理引擎长什么样

2026-12-21 · [Zero to SGLang 课程 Part II 第 1 章](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

Part I 从模型和硬件角度理解了推理：自回归生成、Prefill/Decode、KV Cache、TTFT/TPOT。但这些都是碎片——一个用户请求进来，谁接收？谁决定这轮处理哪些请求？KV Cache 放哪？生成的 token 怎么变成流式响应？这一章把碎片拼成完整系统：推理引擎的总体架构。

## 从模型调用到推理引擎

先看概念上最简单的自回归生成循环：

```python
input_ids = tokenizer.encode(prompt)
for _ in range(max_new_tokens):
    logits = model(input_ids)
    next_token = sample(logits[:, -1, :]) #采样
    input_ids = append(input_ids, next_token)
output = tokenizer.decode(input_ids)
```

这段代码能生成文本，但离推理引擎差得远。两个问题立刻暴露：

1. **重复计算**：每轮都把完整 `input_ids` 重新送入模型，历史 token 的中间结果被反复算。KV Cache 能复用这些结果，但这段代码没有。
2. **无法服务多用户**：同时来的多个请求怎么排队？哪些请求同一轮一起执行？请求生成了多少 token、到没到停止条件？历史 KV 存哪？请求结束后缓存怎么释放？生成的 token 怎么转回文本返回客户端？

所以推理引擎不是把模型包一层 HTTP 就完事。准确说：**模型负责完成神经网络计算，推理引擎负责组织这些计算。** 它管理请求生命周期、安排计算顺序、保存中间状态，把底层计算包装成稳定服务接口。

### 推理引擎的四项核心职责

| 职责 | 具体内容 | 对应模块 |
|---|---|---|
| 输入输出管理 | 文本↔token IDs 转换，流式返回 | Tokenizer / Detokenizer |
| 请求编排 | 记录每个请求的输入长度、已生成长度、停止条件、缓存状态，完成/取消/出错时清理 | Scheduler 的请求队列 |
| 计算调度 | 决定每轮把哪些请求放进 batch，执行 Prefill 还是 Decode | Scheduler |
| 状态和内存管理 | 保存 Decode 持续产生的 KV Cache，处理分配、复用、释放 | KV Cache 池 |

一句话：推理引擎决定"为谁算、何时算、算哪些 token，以及算完之后如何保存结果"。

## 总体架构：四层逻辑分层

![mini-sglang 总体架构](images/mini_sglang总体架构.png)

逻辑上分四层，按职责组织模块（注意：这是逻辑分层，不与运行时进程一一对应）：

- **接口层**：请求怎样进来、结果怎样出去
- **编排层**：当前有哪些请求、这一轮执行什么
- **执行层**：模型如何完成一次前向和采样
- **状态与内存层**：请求的历史信息和缓存数据放在哪里

教学实现先用少量 Python 模块承载这些职责，方便观察完整数据流。官方实现则拆分到多个 worker 进程，通过进程间消息和分布式通信协作。职责划分相近，运行方式不同。

### 进程视图

![mini-sglang 进程视图](images/mini_sglang进程视图.png)

从"由哪些进程执行"的视角看官方 mini-sglang：

- **API Server**：面向用户的入口
- **Tokenizer Worker / Detokenizer Worker**：文本与 token 之间的转换
- **Scheduler Worker**：管理请求和执行时机
- **Engine**：负责模型、缓存和实际计算

不同职责由独立进程承担并协作。暂时不必记住进程启动方式和通信细节，先理解"谁管什么"。

## 请求如何在架构中流转

请求进入系统后既触发状态变化，也带动数据在模块间传递。区分两条路径：

![mini-sglang 数据流](images/mini_sglang数据流.png)

- **控制路径**：传递请求状态——等待、正在 Prefill、可以 Decode、已结束。主要由 Engine 和 Scheduler 处理。
- **数据路径**：传递模型计算所需数据——`input_ids`、位置、logits、KV Cache。主要经过 Batch、Model Runner 和 Attention 后端。

控制路径决定"这一轮算谁"，数据路径决定"这一轮拿什么数据来算"。区分这两条路径，有助于分别理解调度决策和模型计算。

### 请求状态机

![mini-sglang 状态机](images/mini_sglang状态机.png)

一个请求从进入到结束经历的状态：

| 状态 | 含义 |
|---|---|
| `WAITING` | 已接收，还没进入模型计算 |
| `PREFILL` | 处理输入 prompt，建初始 KV Cache，算出首个输出 token 的 logits |
| `DECODE` | 每轮处理新生成 token，追加 KV Cache |
| `FINISHED` | 遇到结束 token 或达到最大生成长度 |
| `ABORTED` | 被取消、超时或执行出错 |

这是教学抽象，真实系统还可能区分排队、暂停、抢占等更多状态。

### 一个请求的八步经历

假设用户发送 `Prompt: 请解释什么是 KV Cache？ max_new_tokens: 8`：

1. Server 收到文本和生成参数
2. Tokenizer 将文本编码为 `input_ids`
3. 系统创建请求对象，放入等待队列
4. Scheduler 选择该请求，组织 Prefill batch
5. Model Runner 完成前向计算，写入初始 KV Cache
6. Sampler 根据 logits 选择第一个 token
7. 请求转入 Decode，每轮生成一个后续 token
8. 达到长度限制后，Detokenizer 转成文本返回

后续章节会不断回到这个例子：第 3 章实现第 5-7 步的最小版本；第 4 章减少 Decode 重复计算；第 5 章加 HTTP 和流式返回；第 6 章让多请求共享调度循环；第 7、8 章处理缓存空间和前缀复用。

## 源码结构：按问题找模块

官方 mini-sglang 源码在 `python/minisgl/`。目录按职责划分子包：

```
python/minisgl/
├── attention/       # Attention 后端与元数据
├── engine/          # 单个 TP Worker 上的模型、缓存、执行与采样
├── kvcache/         # KV Cache 池、句柄和不同缓存实现
├── layers/          # Transformer 层
├── models/          # 模型结构
├── scheduler/        # 调度器、请求队列和批次管理
├── server/          # API Server、命令行参数与启动逻辑
├── tokenizer/        # Tokenize 与 Detokenize
├── core.py          # 跨模块共享的数据结构
└── __main__.py     # 入口
```

它的作用是建立"遇到一个问题去哪找"的索引：

- 请求和 batch 的状态 → `core.py`
- 调度 → `scheduler/`
- 缓存 → `kvcache/`
- 服务入口 → `server/`
- 模型结构和权重加载 → `models/`
- Attention 实现 → `attention/`
- 底层 CUDA kernel → `kernel/`

这种"按问题找模块"比从目录第一行逐文件读更适合第一次理解推理引擎。

### 四个核心对象

`core.py` 集中定义跨模块共享的数据结构，最重要的是四个：

**`SamplingParams`**：采样配置——温度、`top_k`、`top_p`、是否忽略 EOS、最大生成长度。独立成对象避免把一长串可选参数散落在各接口中。

**`Req`**：单个请求。至少记录：
- 输入 token IDs
- 当前序列长度和最大长度
- 已被缓存的长度
- 请求唯一标识
- 采样参数
- 对应的缓存句柄

注意"当前序列长度"和"已缓存长度"是两个概念：前者是请求已拥有多少 token，后者是其中多少 token 的 K、V 可被当前执行路径复用。官方实现中 `extend_len` 正是二者之差，这个区别在 KV Cache 章节会非常重要。

**`Batch`**：一次模型执行所需的一组请求。保存请求列表，调度阶段准备本轮的 `input_ids`、位置、输出位置和 padding 信息，Attention 后端补充计算元数据。用 `phase` 区分 `prefill` 和 `decode`，因为两阶段输入组织方式和 Attention 访问模式不同。`Batch` 承接 Scheduler 的调度结果，整理成模型可执行的输入。

**`Context`**：一次前向执行共享的运行时依赖——Attention 后端、KV Cache 池。服务于当前执行过程，不属于某一个请求。

四者关系：

```
Context
  ├── KV Cache Pool
  ├── Attention Backend
  └── 当前 Batch
          └── 多个 Req
                  └── SamplingParams + Cache Handle
```

## Part II 的实现路线：问题驱动

完整推理引擎同时涉及模型结构、批处理、异步服务、GPU 内存、缓存策略和多卡通信。一开始全堆一起，代码变长但分不清每种机制解决什么问题。所以采用增量实现：每章先看当前版本的限制，再加一个针对性模块，最后用测试或 benchmark 验证。

| 章节 | 当前限制 | 新增能力 | 验证指标 |
|---|---|---|---|
| 第 2 章 | 了解架构但未深入请求流转 | 跟踪请求完整路径 | 画出请求链路并定位关键文件 |
| 第 3 章 | 不能完成真正的自回归生成 | 前向传播、生成循环、采样 | 输出正确性 |
| 第 4 章 | Decode 重复计算历史 token | KV Cache | 计算量、TPOT |
| 第 5 章 | 只能 Python 函数调用 | HTTP、并发、流式返回 | 端到端延迟 |
| 第 6 章 | 请求逐个或静态批处理 | Continuous Batching、Scheduler | 吞吐、TTFT |
| 第 7 章 | 缓存分配浪费空间并碎片 | Paged KV Cache、内存管理 | 显存利用率、并发数 |
| 第 8 章 | 相同前缀重复计算 | RadixAttention、Prefix Caching | 命中率、TTFT |
| 第 9 章 | 单卡受容量和吞吐限制 | 多进程、Tensor Parallelism | 多卡扩展效果 |
| 第 10 章 | 每个 token 走完整模型 | Speculative Decoding | 接受率、生成速度 |

这些章节不是独立功能，而是由前一个版本暴露的问题逐步推导出来：

```
先读懂请求如何流转
        ↓
先保证生成正确
        ↓
发现历史计算重复 → KV Cache
        ↓
发现程序无法服务用户 → HTTP / Streaming
        ↓
发现多个请求互相等待 → Continuous Batching / Scheduler
        ↓
发现缓存占用和碎片化 → Paged KV Cache
        ↓
发现请求之间存在共享前缀 → Prefix Caching
        ↓
发现单卡容量和算力不足 → Tensor Parallelism
        ↓
发现 Decode 仍然逐 token 受限 → Speculative Decoding
```

后续每章引入新机制时回答四个问题：当前瓶颈是什么？新机制改变了哪部分数据流或控制流？代码需要增加哪些对象和接口？用什么实验指标证明有效？

沿着这条问题链，每次只需理解一个新增机制，观察它如何改变已有系统。最终得到的不只是一个能运行的 mini-sglang，还包括一套分析推理引擎问题的方法。

## 测试题自答

**1. 为什么能运行 `model(input_ids)` 的程序还不能称为完整推理引擎？**

因为它只解决了"怎么生成一个 token"，没解决运行推理服务所需的问题：多请求排队、批次组织、请求状态记录、停止条件判断、KV Cache 存储与释放、token 转文本返回客户端。模型负责计算，引擎负责组织计算。

**2. 推理引擎和模型分别负责哪些工作？**

模型：前向传播（QKV 投影、注意力、FFN）、产出 logits。
推理引擎：① 输入输出管理（Tokenizer/Detokenizer）；② 请求编排（状态记录、生命周期清理）；③ 计算调度（决定每轮算谁、Prefill 还是 Decode）；④ 状态和内存管理（KV Cache 分配复用释放）。

**3. `Req`、`Batch`、`Context` 分别表示什么，什么关系？**

`Req` 是单个请求（输入 token、长度、采样参数、缓存句柄）。`Batch` 是一次模型执行所需的一组请求（承接调度结果，整理成模型可执行输入）。`Context` 是运行时依赖（Attention 后端、KV Cache 池）。关系：Context 持有 KV Cache Pool 和 Attention Backend，当前 Batch 在 Context 里，Batch 包含多个 Req，每个 Req 带 SamplingParams 和 Cache Handle。

**4. 请求经历哪些状态，何时 FINISHED 或 ABORTED？**

`WAITING → PREFILL → DECODE → FINISHED`（或 `ABORTED`）。遇到结束 token 或达到最大生成长度进 FINISHED；被取消、超时或执行出错进 ABORTED。

**5. 为什么区分控制路径和数据路径？**

控制路径传递请求状态（等待/Prefill/Decode/结束），数据路径传递计算数据（input_ids、位置、logits、KV Cache）。控制路径决定"这轮算谁"，数据路径决定"这轮拿什么数据算"。区分后能分别理解调度决策和模型计算，后续分析新机制带来的变化也更方便。

**6. 为什么先单请求生成，再 KV Cache、HTTP、Continuous Batching？**

增量实现由问题驱动：先保证生成正确（第 3 章），才发现重复计算问题（第 4 章 KV Cache），程序能生成后才能服务用户（第 5 章 HTTP），单请求服务后才发现多请求互相等待（第 6 章 Continuous Batching）。调换顺序会看不到"系统为何需要这个机制"，学习和调试都失去问题锚点。

**7. `engine`、`scheduler`、`kvcache`、`server`、`tokenizer` 目录分别承担什么职责？**

`engine`：单个 TP Worker 上的模型、缓存、执行与采样。`scheduler`：调度器、请求队列和批次管理。`kvcache`：KV Cache 池、句柄和不同缓存实现。`server`：API Server、命令行参数与启动逻辑。`tokenizer`：Tokenize 与 Detokenize。