# Task 1｜本地 GPU 部署 SGLang 并跑通第一个请求

2026-12-15 · [Zero to SGLang 课程](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

## 实验环境

- 系统为 Windows + WSL2，显卡为 NVIDIA RTX 5080 16 GB，驱动 610.57.01，支持 CUDA 13.3。
- 驱动 CUDA ≥ 13.0，直接走 CUDA 13 安装路线，不需要 CUDA 12 的 force-reinstall 三件套。
- Python 3.12（项目内 `.venv`），sglang 1.0.0，torch 2.14.1+cu130，openai 2.8.0。
- 模型为 Qwen3-0.6B，权重已提前下载到本地 `models/Qwen3-0.6B`（约 1.5 GB），启动时不需要再走 Hugging Face 下载。

## 我是怎么安装的

在项目目录用 uv 建虚拟环境并安装（CUDA 13 路线只需要两条）：

```bash
uv venv --python 3.12
uv pip install --prerelease=allow --python .venv/bin/python sglang openai
```

验证安装：

```bash
.venv/bin/python -c "import sglang; print(sglang.__version__)"
# 输出 1.0.0 即成功
```

## 启动服务

先装一套和 torch 2.14.1+cu130 匹配的系统 CUDA 13.0 工具链 + ninja（flashinfer JIT 编译需要）：

```bash
sudo apt update
sudo apt install -y ninja-build

wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-13-0
```

然后设置环境变量并启动：

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cd ~/SgLang
source .venv/bin/activate
sglang serve --model-path ./models/Qwen3-0.6B --host 0.0.0.0 --port 30000
```

等日志出现下面这行即启动成功：

```text
The server is fired up and ready to roll!
```

也可以直接跑封装好的脚本：`bash code/start_server.sh`。

## 验证服务

在另一个终端里先检查健康状态，再发第一个对话请求：

```bash
curl -i http://127.0.0.1:30000/health
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"用一句话介绍一下你自己。"}],"max_tokens":512,"chat_template_kwargs":{"enable_thinking":false}}'
```

实际日志摘录：

```text
The server is fired up and ready to roll!
GET /health HTTP/1.1" 200 OK
POST /v1/chat/completions HTTP/1.1" 200 OK
```

模型的第一次回答是「我是AI助手，专注于帮助您解决问题和提供支持。」

![模型回复成功](images/模型回复成功.png)

![模型响应情况](images/模型响应情况.png)

Python 客户端（openai 库，接口与 OpenAI API 兼容）：

```bash
.venv/bin/python code/chat.py "列举 3 个国家和它们的首都。"
```

输出：

```text
以下是3个国家及其首都：

1. **美国** - 都市：华盛顿特区
2. **法国** - 都市：巴黎
3. **俄罗斯** - 都市：莫斯科
```

## 我遇到的问题

1. **第一次对话请求时服务崩溃，`curl` 返回空回复。**
   查 server 日志发现根因：flashinfer 在第一次请求时 JIT 编译内核，nvcc 报 `cuda_toolkit.h:41 error "CUDA compiler and CUDA toolkit headers are incompatible"`，子进程失败触发 SIGQUIT，整个服务被杀。

   ![失败图](images/失败图.png)

   本机 CUDA 13 只装了 runtime，没装完整的开发工具链。解决办法：装一套和 torch 2.14.1+cu130 匹配的系统 CUDA 13.0 工具链 + ninja（见上面"启动服务"一节的安装命令）。

   装完后重启 server，默认 FlashInfer 后端正常启动，不需要加 `--attention-backend triton`。启动时间约 12 秒（JIT 缓存已生成；首次编译时约 46 秒）。`/health` 返回 200 OK，`/v1/chat/completions` 实际推理返回 200 OK。

2. **重启时端口被占用（`address already in use`）。**
   30000 端口上已经有一个别的 `sglang serve` 进程在跑（不是我启动的），不动它，本课改用 `--port 30001`，请求命令里的端口同步修改。服务测试完后已停止，30000 端口现在是空闲的。

## Qwen3 的思考过程

Qwen3 默认会先输出一段 `<think>...</think>` 思考过程，不是 bug。客户端里用 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` 关闭（`code/chat.py` 默认就这么做）；或者启动 server 时加 `--reasoning-parser qwen3`，思考内容会分离到响应的 `reasoning_content` 字段。

## 学到的排查顺序

1. 先看端口有没有进程监听（`ss -tlnp | grep <port>`），再确认日志里有没有 `The server is fired up and ready to roll!`；
2. 健康检查 200 之后还要发一次真实对话——flashinfer 内核是第一次请求才编译的，就绪 ≠ 可用；
3. 服务崩了先翻 server 日志找子进程的真实报错，`curl` 只看到空回复；
4. 端口冲突先查占用进程，确认是不是自己的残留，再决定换端口还是清理。