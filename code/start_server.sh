#!/usr/bin/env bash
# 启动本地 Qwen3-0.6B SGLang 服务（Task 1）
# 用法: bash code/start_server.sh
# 等待日志出现 "The server is fired up and ready to roll!" 即就绪。
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

exec sglang serve --model-path ./models/Qwen3-0.6B --host 0.0.0.0 --port 30000