#!/usr/bin/env bash
# ======================================================================
# 自研主线端到端闭环 v5（严格留出集 10/107 = 9.35%）：
#   v4 基座 → seq256 masked SFT (v5) → 三领域专家分化 → 超网络门控 → 直接写出 .gguf
#
# 全程不加载任何官模权重：网络结构、tokenizer、语料、训练、GGUF writer、推理均自研。
# 所有专家语料严格排除 data/sft/verified_bridge/val.jsonl（107 题评测集）。
# 用法：bash scripts/run_selfbuilt_v5.sh
# ======================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./target/release/llm-weightgen
TINY=data/tiny
DESC=${DESC:-"擅长基于中文提示词，擅长 rust 的模型"}

export PATH="$HOME/.cargo/bin:$PATH"
export SCCACHE_ALLOW_INCREMENTAL=cache

# 1) 生成严格排除评测集的三领域 masked 语料 + 全量 masked 语料
python3 scripts/make_masked_corpus.py --domain all  --prefix corpus_masked
python3 scripts/make_masked_corpus.py --domain zh   --prefix corpus_m_zh
python3 scripts/make_masked_corpus.py --domain rust --prefix corpus_m_rust

# 2) v4 基座 → seq256 + masked SFT 1000 步 = v5（甜点，再加长会过拟合）
cp "$TINY/tiny_base_v4.safetensors" "$TINY/tiny_base_v5.safetensors"
"$BIN" tiny-train \
  --corpus "$TINY/corpus_masked.tokens" \
  --mask-corpus "$TINY/corpus_masked.mask" \
  --val-corpus "$TINY/corpus_pair_val.tokens" \
  --steps 1000 --seq 256 --batch 4 --lr 1e-4 \
  --model "$TINY/tiny_base_v5.safetensors" \
  -o "$TINY/tiny_base_v5.gguf"

# 3) 从 v5 分化 zh / rust 专家（各 400 步），mix 专家直接用 v5 保住最强基座
for pair in "zh:corpus_m_zh" "rust:corpus_m_rust"; do
  name=${pair%%:*}
  corpus=${pair##*:}
  cp "$TINY/tiny_base_v5.safetensors" "$TINY/_v5_exp_${name}.safetensors"
  "$BIN" tiny-train \
    --corpus "$TINY/$corpus.tokens" \
    --mask-corpus "$TINY/$corpus.mask" \
    --val-corpus "$TINY/corpus_pair_val.tokens" \
    --steps 400 --seq 256 --batch 4 --lr 5e-5 \
    --model "$TINY/_v5_exp_${name}.safetensors" \
    -o "$TINY/expert_${name}.gguf"
done
cp "$TINY/tiny_base_v5.gguf" "$TINY/expert_mix.gguf"

# 4) 描述条件 → 自研超网络门控 → 融合权重直接写出 GGUF
"$BIN" generate --desc "$DESC" \
  --hyper "$TINY/hyper.safetensors" \
  --experts "$TINY/expert_zh.gguf,$TINY/expert_rust.gguf,$TINY/expert_mix.gguf" \
  -o "$TINY/zh_rust_selfbuilt.gguf"

# 5) 自研引擎加载生成的 GGUF 验证解码
"$BIN" tiny-speak -m "$TINY/zh_rust_selfbuilt.gguf" \
  -p $'用 Rust 实现下面的功能：\n\n计算两个整数的和\n\n' --max-new 48
