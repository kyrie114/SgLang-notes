# Zero-to-SGLang 学习笔记

SGLang 学习打卡记录：从零开始部署、推理，最终 build 自己的 mini-sglang 并 serve 大模型。

课程目录参考 [datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)，笔记结构参考 [t1210225435-a11y/Zero-to-SGLang-notes](https://github.com/t1210225435-a11y/Zero-to-SGLang-notes)。

## 学习进度

| 任务 | 笔记 | 实践代码 | 状态 |
| --- | --- | --- | --- |
| Task 1 | [本地 GPU 部署 SGLang 并跑通第一个请求](Task01.md) | [code/chat.py](code/chat.py) | ✅ 已完成 |
| Task 2 | [从 0 开始理解推理（Part I 基础概念）](Task02.md) | [code/inference_analysis.py](code/inference_analysis.py) | ✅ 已完成 |
| Task 3 | [GPU 入门（架构、SIMT、内存层次）](Task03.md) | — | ✅ 已完成 |
| Task 4 | [mini-sglang：推理引擎长什么样（Part II 第 1 章）](Task04.md) | — | ✅ 已完成 |
| Task 5 | [一个请求的旅程：概念 + 代码走读（Part II 第 2 章）](Task05.md) | — | ✅ 已完成 |
| Task 6 | [前向与生成（Part II 第 3 章）](Task06.md) | — | 待审核 |

## 仓库结构

```
.
├── README.md          # 本文件：进度表
├── Task01.md          # 每课一篇打卡笔记
├── Task02.md
├── code/              # 每课的实践代码
│   ├── chat.py            # Python 对话客户端
│   ├── start_server.sh    # 启动 SGLang server 的脚本
│   └── inference_analysis.py # KV Cache / Roofline 性能分析
├── images/            # 笔记截图
├── models/             # 模型权重（git 忽略，不入库）
└── .venv/             # 项目虚拟环境（git 忽略）
```

## 运行对话示例

先启动服务（见 [Task 1 笔记](Task01.md)），等日志出现 `The server is fired up and ready to roll!` 后，在已激活 `.venv` 的终端从仓库根目录执行：

```bash
.venv/bin/python code/chat.py "什么是大模型推理？"
```

若连接被拒绝，先确认 30000 端口上的服务是否仍在运行：`curl http://127.0.0.1:30000/health`。

## 环境速查

- GPU：NVIDIA RTX 5080 16 GB（驱动 CUDA 13.3，走 CUDA 13 安装路线）
- Python 3.12（`.venv`），sglang 1.0.0，torch 2.14.1+cu130
- 模型：Qwen3-0.6B（本地路径 `models/Qwen3-0.6B`，约 1.5 GB）