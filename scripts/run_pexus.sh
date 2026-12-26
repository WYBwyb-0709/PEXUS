#!/usr/bin/env bash
# PEXUS / Pexus Socius —— 一键复现：训练逐 token 输出权重字节的 LLM 并严格验收
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS="${PEXUS_STEPS:-3000}"
BATCH="${PEXUS_BATCH:-4}"
LR="${PEXUS_LR:-1e-3}"
GEN="data/pexus/pexus_generator.safetensors"

echo "=== [1/4] 构建 ==="
cargo build --release -p pexus-socius

echo "=== [2/4] 导出 Core 参考权重（N=3105 字节 -> 4140 base64 字符）==="
./target/release/pexus-socius core --out data/pexus/pexus_socius_core.gguf

echo "=== [3/4] 训练生成器 LLM（steps=$STEPS batch=$BATCH lr=$LR）==="
./target/release/pexus-socius train \
  --out "$GEN" --steps "$STEPS" --win 128 --batch "$BATCH" --lr "$LR"

echo "=== [4/4] 纯 LLM 自回归输出 -> 解码 -> SHA256 -> 加载 -> 前向 ==="
./target/release/pexus-socius generate --model "$GEN" --out data/pexus/pexus_llm_output.b64
./target/release/pexus-socius verify \
  --input data/pexus/pexus_llm_output.b64 \
  --out data/pexus/pexus_socius_from_llm.gguf
