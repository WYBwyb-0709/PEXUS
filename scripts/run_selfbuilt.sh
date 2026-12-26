#!/usr/bin/env bash
# ======================================================================
# 自研主线端到端闭环：
#   描述 → 自研 HyperNet 门控 → 融合自研领域专家 GGUF → 直接写出 .gguf
#
# 全程不加载任何官模权重：网络结构、tokenizer、语料、训练、GGUF writer、推理均自研。
# 前置：bash scripts/make_tiny_corpus.py 生成语料，且已训练出自研基座
#       data/tiny/tiny_base_stable.safetensors。
# 用法：bash scripts/run_selfbuilt.sh [专家步数，默认 600]
# ======================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./target/release/llm-weightgen
TINY=data/tiny
STEPS=${1:-600}
DESC=${DESC:-"擅长基于中文提示词，擅长 rust 的模型"}

export PATH="$HOME/.cargo/bin:$PATH"
export SCCACHE_ALLOW_INCREMENTAL=cache

BASE=${BASE:-$TINY/tiny_base_v3.safetensors}
if [ ! -f "$BASE" ]; then
  BASE=$TINY/tiny_base_stable.safetensors
fi
if [ ! -f "$BASE" ]; then
  echo "[selfbuilt] 缺少自研基座 $BASE，请先运行 tiny-train 训练基座" >&2
  exit 1
fi
echo "[selfbuilt] 基座：$BASE"

echo "[selfbuilt] 1/4 从同一基座分化三个自研领域专家（保证权重空间可线性融合）"
for pair in "zh:corpus_pair_zh.tokens" "rust:corpus_pair_rust.tokens" "mix:corpus_pair_mix.tokens"; do
  name=${pair%%:*}
  corpus=${pair##*:}
  cp "$BASE" "$TINY/_exp_${name}.safetensors"
  "$BIN" tiny-train \
    --corpus "$TINY/$corpus" \
    --val-corpus "$TINY/corpus_pair_val.tokens" \
    --steps "$STEPS" --seq 128 --batch 8 --lr 1e-4 \
    --model "$TINY/_exp_${name}.safetensors" \
    -o "$TINY/expert_${name}.gguf"
done

echo "[selfbuilt] 2/4 训练自研描述条件超网络"
"$BIN" hyper-train --out "$TINY/hyper.safetensors" --steps 800

echo "[selfbuilt] 3/4 按描述直接生成 GGUF"
"$BIN" generate --desc "$DESC" \
  --hyper "$TINY/hyper.safetensors" \
  --experts "$TINY/expert_zh.gguf,$TINY/expert_rust.gguf,$TINY/expert_mix.gguf" \
  -o "$TINY/zh_rust_selfbuilt.gguf"

echo "[selfbuilt] 4/4 用自研引擎加载生成的 GGUF 验证解码"
"$BIN" tiny-speak -m "$TINY/zh_rust_selfbuilt.gguf" \
  -p $'用 Rust 实现下面的功能：\n\n计算两个整数的和\n\n' --max-new 48
