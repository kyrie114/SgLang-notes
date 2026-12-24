# Task 5｜一个请求的旅程：概念 + 代码走读（Part II 第 2 章）

2026-12-24 · [Zero to SGLang 课程 Part II 第 2 章](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

上一章建立了推理引擎的架构地图。这一章沿着一条请求把地图上的模块串起来：概念文档讲链路和进程分工，代码走读打开源码看它经过哪些函数。对照的源码是 mini-sglang 提交 `9a91cfa`（课程参考基线），已克隆到本地 `.ref/mini-sglang` 核对过文中提到的位置。

本章要能回答：请求在哪里排队？在哪里执行计算？结果怎么返回？请求取消后谁负责清理？

## 概念部分：一条请求经过什么

### 五个环节

用户发来"什么是 KV Cache？"，希望边生成边看到回答。请求按五个环节走，最后一个环节由最初接单的 API Server 完成；五个环节不对应五个独立进程。

![请求流转](images/请求流转.png)

**1. 前台接收请求。** API Server 是服务的前台：接收 HTTP 请求，读取用户输入和采样参数，为请求分配内部唯一标识（uid）。后续消息携带这个标识，前台才能把不同请求的生成结果送回各自的连接。把请求交给下一站后，前台继续接收其他用户的请求；等待模型生成期间，它保留当前请求的响应状态。

**2. tokenizer 把文字转成 token。** 模型接收的是 token id，不是字符串。tokenizer 把文本转换成一串整数；多轮对话还要先通过 chat template 把角色和对话内容组织成模型所需的格式。这一站改变的是输入的表示方式：文本变成 token ids，请求标识和采样参数仍随请求向后传递。

**3. scheduler 排班，engine 执行计算。** 新请求进入等待队列后，scheduler 决定下一步执行哪些请求、组成怎样的 batch、显存能否容纳这些请求的 KV Cache。请求开始时模型先处理 prompt，这个阶段叫 **prefill**；随后进入 **decode**，每一步利用已有上下文生成后续 token。本章讨论普通自回归生成，每次推进产生一个新 token，投机解码留到后续章节。

scheduler 决定"算谁"，engine 负责"怎么算"。在 mini-sglang 中两者位于同一个进程，scheduler 直接调用 engine——**模块边界不一定就是进程边界**。

模型前向输出 logits，也就是词表中各候选 token 的分数，还不是概率。采样器根据分数选出下一个 token，新 token 接回请求序列，作为下一步生成的上下文。

**4. detokenizer 把 token 转回文字。** 不能简单地把每个 token 单独解码再拼接：有些 token 只包含一个字符的部分字节，单独解码可能出现替代字符或不完整文本。反分词需要保留每条请求的解码状态，结合已有 token 判断哪些文字已经完整，只把新增的可输出部分交给前台。

**5. 前台流式返回结果。** 严格说这不是性能优化 feature，而是优化 TTFT 和用户体验。开流式返回后，每段增量文字携带 uid 回到 API Server，前台找到对应 HTTP 连接，通过 SSE（Server-Sent Events）分块返回，用户不必等整段回答生成完，感知到的就是模型一个字一个字吐输出。非流式则要等完整 decode 完成才能收到答案。

达到生成长度上限或满足结束条件时请求停止生成，前台完成响应。用户中途断开连接时，引擎也要取消请求并回收资源，避免继续执行已经无人接收的计算。

### 三次表示转换

请求依次经过三次主要表示转换：

1. 输入文本 → token ids（tokenizer）
2. 上下文 → 新 token（engine）
3. token ids → 文本（detokenizer）

uid 贯穿整条链路，让各阶段能够关联同一个请求。

### 采样：两条路径

logits 经过 softmax 才变成总和为 1 的概率。选下一个 token 分两条路：

- **greedy**：直接取分数最高的 token。不需要真算 softmax——温度缩放和 softmax 都不改变分数的大小顺序，直接取最大值就能得到同一个 token。
- **随机采样**：先用温度调整 logits，再 softmax 转成概率，最后按概率抽取。top-k、top-p 是这条路径上的进一步裁剪，本章不展开。

![logits 与采样](images/logits与采样.png)

### 为什么拆成多个进程

一条请求的路径画完了，但真实服务同时处理许多请求：有的刚到达，有的正在分词，有的已开始生成。HTTP 收发主要涉及网络 I/O，分词反分词主要消耗 CPU，模型前向主要使用 GPU。如果串行完成这些工作，一个环节变慢就可能让其他环节一起等待——短板原理。

进程划分要解决的是"不同请求、不同阶段怎样同时往前走"。好处是可以叠加工作规避短板，坏处是通信本身是额外开销。**系统设计永远是 tradeoff 与平衡，不可能有完美的设计。**

**重叠工作。** 请求 A 正在生成回答，请求 B 带着一段很长的 prompt 到达。如果调度循环必须先完成 B 的分词才能为 A 发起下一步计算，A 的输出就出现停顿，GPU 也可能等待 CPU 提交任务。拆开后，tokenizer 处理 B 的输入，scheduler 同时推进 A；只有 B 自己需要等分词完成后才能加入计算。SGLang 的常规单 tokenizer 服务模式就是实例：HTTP Server 与 TokenizerManager 在同一进程，scheduler 和 detokenizer 分别运行在子进程，使输入处理和输出解码与 GPU 调度分开。单进程也能借助线程和异步 I/O 实现并发，多进程便于分开管理这些执行流程，但不会消除单条请求内部的依赖。

**多卡协同。** 模型放不进一张 GPU，或想用多卡分担计算时，需要多个执行单元协同。四卡张量并行为例：每张卡保存部分模型权重，执行相应计算，通过集合通信交换结果，共同完成一次前向。mini-sglang 为每张 GPU 启动一个 scheduler worker，但这四个 worker 服务的是**同一批请求**，必须在调度和通信上保持一致，不能各自独立挑选请求。

**按瓶颈调整组件数量。** 组件拆开后，可以针对真正排队的环节增加资源。长文本请求很多、输入已在 tokenizer 前排队而 GPU 还没有足够就绪请求可算时，只增加 GPU 未必有效——增加 tokenizer worker 才有机会让多个 CPU 进程分担输入处理。但如果瓶颈已经在 GPU，增加 tokenizer 只会让后续队列积压更多请求。**扩容前要先观察时间花在哪一段。**

**通信和排查边界。** 拆分后，任务交接从普通函数调用变成跨进程消息传递。mini-sglang 的控制消息主要通过 ZeroMQ 传输，张量并行中的 GPU 数据交换使用集合通信。沿着 uid 检查各站日志，就能逐步缩小问题范围：出在分词？调度？还是前台？这种边界有利于定位问题，却不提供故障恢复——某进程退出时持有的请求状态可能丢失，其他进程还可能等它的消息，仍需协调退出、清理或重启。后续把 prefill 与 decode 拆到不同机器，还需解决 KV Cache 传输和跨节点调度，不能只靠拆进程完成。

## 代码走读：请求经过哪些函数

建议先启动服务发一条流式请求，再对照源码看：

```bash
python -m minisgl --model "Qwen/Qwen3-0.6B"

# 另开终端
curl http://localhost:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "什么是 KV Cache？"}], "max_tokens": 128, "stream": true}'
```

`ps aux | grep '[m]inisgl'` 能看到进程分工：主进程跑 API Server，`minisgl-TP0-scheduler` 是调度 worker（内部调用 engine），`minisgl-tokenizer-0` 和 `minisgl-detokenizer-0` 分别负责分词和反分词。加 `--num-tokenizer 4` 重启，分词进程会变成 4 个。

分词和反分词共用 `tokenize_worker` 入口代码，具体做哪件事看收到的消息类型。

### 启动：server/launch.py

`launch.py` 解析命令行参数后用 `multiprocessing` 创建子进程，主进程运行 FastAPI。调用 `.start()` 后子进程还不能马上接请求——词表和模型要加载，显存要初始化，主进程会等它们就绪：tokenizer 和 detokenizer 各自报告就绪，多个 scheduler 先同步再由主 rank 报告。

### 前台：server/api_server.py

curl 发出的请求进入 `/v1/chat/completions` 处理函数，分配 uid，把输入和采样参数装进 `TokenizeMsg` 发给 tokenizer：

```python
uid = state.new_user()                     # 发号
await state.send_one(TokenizeMsg(uid=uid, text=prompt, sampling_params=...))
```

流式请求返回 `StreamingResponse`，连接保持打开，后续有文字陆续发给客户端。生成结果由后台一个一直运行的 `listen` 协程收回：它用 uid 找到对应请求，把结果存进 `ack_map`，再 `set()` 唤醒正在等结果的协程。

curl 终端按 Ctrl+C 客户端就断开了。前台检测到断开后发送 `AbortMsg`，tokenizer 转成 `AbortBackendMsg` 交给 scheduler 取消请求、回收资源——否则用户已经不等了，GPU 还在为这条请求生成 token。

### 分词：tokenizer/server.py

tokenizer 收到 `TokenizeMsg` 后把文本转成 token ids，装进 `UserMsg` 发给 scheduler，uid 和采样参数一起传过去。curl 用的是 `messages` 对话格式，所以分词前还要套 chat template。完成后 scheduler 收到的就是 `input_ids`，不需要再处理原始字符串。

### 调度：scheduler/scheduler.py

scheduler 收到 `UserMsg` 不马上调模型：先检查输入长度，超过模型上限的请求无法处理；通过检查的进入等待队列。然后是它的调度循环，每轮四步：收消息 → 组 batch → 交给 GPU 算一步 → 处理结果。

组 batch 是这一章最值得看的地方——不只是从队列里取几个请求，先尝试组 prefill batch 处理等待中的输入，组不出才尝试组 decode batch 让正在生成的请求继续算：

```python
batch = (
    self.prefill_manager.schedule_next_batch(self.prefill_budget)
    or self.decode_manager.schedule_next_batch()
)
```

期间还要检查 KV Cache 放不放得下、有无可复用的前缀、这批 token 数有没有超预算。队列里有请求，不代表这轮一定能安排它计算。

处理结果时，scheduler 把新 token 接到请求序列末尾，检查是否达到 `max_tokens` 或生成 EOS（`ignore_eos` 为真时不因 EOS 停止）。没结束的留待后续循环，结束的释放资源。新 token 连同 uid 和结束状态装进 `DetokenizeMsg` 发给 detokenizer。

### 计算：engine/engine.py

scheduler 组好 batch 后调用 engine 的 `forward_batch`。两者在同一进程，就是一次普通的函数调用，不像 tokenizer 那样跨进程发消息。内部三步：模型前向算出 logits，采样器选出下一个 token，结果从 GPU 拷回 CPU。

采样内部就是概念部分讲的两条路径：greedy 直接 `argmax` 取最高分；随机采样先温度缩放再 softmax，按概率抽取。

再往下读：模型结构在 `models/`，attention 实现在 `attention/`。engine 里还有 CUDA Graph、异步拷贝等优化，本章不展开。

### 反分词：tokenizer/detokenize.py

detokenizer 收到 `DetokenizeMsg` 后把 token 转回文字，装进 `UserReply(uid, incremental_output, finished)` 发给前台。它保留每条请求的解码状态，判断哪些文字已完整，只把新增的可输出部分放行；没拼完的（结尾是替代字符）先扣住，等后续 token 补齐字节再放。

### 终点：回到前台

`UserReply` 回来后，`listen` 根据 uid 存好结果并唤醒等待的协程。协程把新增文字包成 SSE 数据块，通过保持打开的 HTTP 连接发给客户端——这就是终端里回答陆续出现的过程。收到 `finished=True` 后，前台发送 `data: [DONE]` 结束响应。

### 对照真实 SGLang

读完 mini-sglang 再看 SGLang 源码，可以从这些文件入手。拆法不完全一样，但刚才看到的几项工作都能找到对应位置：

| 站点 | mini-sglang | 真实 SGLang（`python/sglang/srt/`） |
|---|---|---|
| 前台 | `server/api_server.py` | `entrypoints/http_server.py` + `managers/tokenizer_manager.py` |
| tokenizer | `tokenizer/server.py` | `managers/tokenizer_manager.py` |
| scheduler | `scheduler/scheduler.py` | `managers/scheduler.py`（`event_loop_normal` / `event_loop_overlap`） |
| engine | `engine/engine.py` | `managers/tp_worker.py` + `model_executor/model_runner.py` |
| detokenizer | `tokenizer/detokenize.py` | `managers/detokenizer_manager.py` |
| 站间通信 | ZMQ | ZMQ |

SGLang 还要处理 LoRA 加载、权重更新、多模态输入，代码会多不少。第一次读时先跟普通文本请求，顺着它的消息类型找到接收和处理位置，暂时跳过其他分支。

## 这一章的收获

回头看 curl 请求的完整链路：API Server 接收输入，tokenizer 把文字转成 token ids，scheduler 从队列里选请求、组 batch，再调用 engine 计算。生成的新 token 经 detokenizer 转回文字，最后由 API Server 通过原来的连接流式返回。

读源码时 uid 是一条很有用的线索：它总是串联始终、跨组件不变。除了正常返回，还要留意请求结束和取消时的清理代码——那部分决定了资源会不会泄漏。下一章进入模型内部，动手写前向和生成循环。