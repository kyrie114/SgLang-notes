"""Task02 实践验证脚本：用真实模型配置做推理性能分析。

覆盖三个知识点（对应 Part I 第2、4章）：
1. KV Cache 显存占用计算（第4章公式）
2. Roofline model：算术强度 vs 拐点，判断 prefill/decode 瓶颈（第2章）
3. 对照本机 GPU 实际参数，验证 decode 为何是 memory-bound

运行: .venv/bin/python code/inference_analysis.py
"""

# ---------- 模型配置（models/Qwen3-0.6B/config.json 真实值）----------
L = 28          # num_hidden_layers
n_q = 16        # num_attention_heads
n_kv = 8        # num_key_value_heads (GQA)
d_h = 128       # head_dim
d_model = 1024   # hidden_size
dtype_bytes = 2  # bfloat16

print("=" * 60)
print("Qwen3-0.6B 推理性能分析（config 取自本地模型）")
print("=" * 60)

# ---------- 1. KV Cache 显存占用 ----------
# 公式: 2(K和V) * L * tokens * n_kv * d_h * bytes
def kv_bytes(tokens: int, batch: int = 1) -> float:
    return 2 * L * tokens * n_kv * d_h * dtype_bytes * batch

print("\n[1] KV Cache 显存占用（第4章公式）")
for t in (100, 1000, 4096, 32768):
    mb = kv_bytes(t) / 1024**2
    print(f"  单请求 {t:>6} tokens: {mb:8.2f} MB")
for b in (8, 32):
    gb = kv_bytes(32768, b) / 1024**3
    print(f"  {b} 并发 x 32K tokens:  {gb:8.2f} GB")

# 每 token 增量（decode 每生成 1 个 token 新增多少）
per_token = kv_bytes(1) / 1024**2
print(f"  decode 每生成 1 token 新增: {per_token:.4f} MB")

# ---------- 2. Roofline model ----------
# 拐点 = 峰值算力 / 内存带宽。用本机 RTX 5080 的实测/官方参数。
GPU_PEAK_BF16 = 1.7e14   # RTX 5080 BF16 Tensor Core ~170+ TFLOPS（官方约1.7倍于FP32）
GPU_BW = 9.6e11          # RTX 5080 GDDR7 带宽 ~960 GB/s
ridge = GPU_PEAK_BF16 / GPU_BW
print(f"\n[2] Roofline（本机 RTX 5080: 峰值~{GPU_PEAK_BF16/1e12:.0f} TFLOPS, 带宽~{GPU_BW/1e9:.0f} GB/s）")
print(f"  拐点 = {ridge:.1f} FLOP/Byte（AI 低于此值 => memory-bound）")

# GEMM 算术强度: AI = 2MKN / ((MK+KN+MN)*bytes)
def gemm_ai(M, K, N, b=2):
    return 2 * M * K * N / ((M * K + K * N + M * N) * b)

# prefill: 一次处理 N 个 token，QKV投影相当于大 GEMM
# decode: 每 token 只有 1 行 query，GEMV 形态，AI 趋近 1
print("\n  GEMM 算术强度随矩阵规模变化（bf16）:")
for M in (1, 32, 256, 2048):
    ai = gemm_ai(M, d_model, d_model)
    verdict = "memory-bound" if ai < ridge else "compute-bound"
    print(f"    M={M:>5}: AI={ai:7.2f} FLOP/B -> {verdict}")

# ---------- 3. decode 为何 memory-bound ----------
# decode 每 token: 读取全部权重 + 读取 KV cache，但只做 ~2N FLOPs
weight_bytes = 0.6e9 * dtype_bytes  # 0.6B 参数 bf16 权重 ~1.2GB
print(f"\n[3] decode 单 token 的账（memory-bound 的本质）")
print(f"  模型权重读取: ~{weight_bytes/1024**3:.2f} GB")
print(f"  理论最短搬运时间(960GB/s): {weight_bytes/GPU_BW*1000:.2f} ms")
print(f"  对应生成速率上限: {1/(weight_bytes/GPU_BW):.0f} token/s（还没算KV cache读取）")
print(f"  => 计算单元在等数据，瓶颈是带宽，不是算力")

print("\n" + "=" * 60)
print("结论: prefill 靠 batch/长序列把 AI 推过拐点吃算力；")
print("      decode 的 AI 恒低，只能靠量化(减权重)和 KV 复用(减带宽)提速。")
print("=" * 60)