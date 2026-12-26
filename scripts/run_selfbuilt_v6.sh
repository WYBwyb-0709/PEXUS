#!/usr/bin/env bash
# ======================================================================
# 自研主线端到端闭环 v6（严格留出集 25/107 = 23.36%）：
#   v4 基座
#     ├─ seq256 masked SFT 1000 步 → v5 → 分化 zh / rust 专家
#     └─ seq256 focused SFT 1000 步 → v6（高纯度中文→Rust，作 mix 专家）
#   描述条件 → 自研超网络门控 → 融合权重直接写出 .gguf
#
# 关键修复：TinyConfig::ctx=1024（推理引擎此前按 context_length=256 截断，
# 令 23% 长 prompt 一 token 都生成不出）。
# 全程不加载任何官模权重：网络结构、tokenizer、语料、训练、GGUF writer、推理均自研。
# 所有训练语料严格排除 data/sft/verified_bridge/val.jsonl（107 题评测集）。
# 用法：bash scripts/run_selfbuilt_v6.sh
# ======================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./target/release/llm-weightgen
TINY=data/tiny
DESC=${DESC:-"擅长基于中文提示词，擅长 rust 的模型"}

export PATH="$HOME/.cargo/bin:$PATH"
export SCCACHE_ALLOW_INCREMENTAL=cache

# 1) 生成严格排除评测集的语料
python3 scripts/make_masked_corpus.py --domain all  --prefix corpus_masked
python3 scripts/make_masked_corpus.py --domain zh   --prefix corpus_m_zh
python3 scripts/make_masked_corpus.py --domain rust --prefix corpus_m_rust
python3 scripts/make_focused_corpus.py --prefix corpus_focused

# 2) v4 → v5：seq256 + masked SFT 1000 步（甜点，再加长会过拟合）
cp "$TINY/tiny_base_v4.safetensors" "$TINY/tiny_base_v5.safetensors"
"$BIN" tiny-train \
  --corpus "$TINY/corpus_masked.tokens" \
  --mask-corpus "$TINY/corpus_masked.mask" \
  --val-corpus "$TINY/corpus_pair_val.tokens" \
  --steps 1000 --seq 256 --batch 4 --lr 1e-4 \
  --model "$TINY/tiny_base_v5.safetensors" \
  -o "$TINY/tiny_base_v5.gguf"

# 3) 从 v5 分化 zh / rust 专家（各 400 步）
for pair in "zh:corpus_m_zh" "rust:corpus_m_rust"; do
  name=${pair%%:*}
  corpus=${pair##*:}
  cp "$TINY/tiny_base_v5.safetensors" "$TINY/_v6_exp_${name}.safetensors"
  "$BIN" tiny-train \
    --corpus "$TINY/$corpus.tokens" \
    --mask-corpus "$TINY/$corpus.mask" \
    --val-corpus "$TINY/corpus_pair_val.tokens" \
    --steps 400 --seq 256 --batch 4 --lr 5e-5 \
    --model "$TINY/_v6_exp_${name}.safetensors" \
    -o "$TINY/expert_${name}.gguf"
  rm -f "$TINY/_v6_exp_${name}.safetensors"
done

# 4) v4 → v6：高纯度「中文指令→Rust 代码」seq256 focused 1000 步，作 mix 专家
cp "$TINY/tiny_base_v4.safetensors" "$TINY/tiny_base_v6.safetensors"
"$BIN" tiny-train \
  --corpus "$TINY/corpus_focused.tokens" \
  --mask-corpus "$TINY/corpus_focused.mask" \
  --val-corpus "$TINY/corpus_pair_val.tokens" \
  --steps 1000 --seq 256 --batch 4 --lr 1e-4 \
  --model "$TINY/tiny_base_v6.safetensors" \
  -o "$TINY/tiny_base_v6.gguf"
cp "$TINY/tiny_base_v6.gguf" "$TINY/expert_mix.gguf"

# 5) 描述条件 → 自研超网络门控 → 融合权重直接写出 GGUF
"$BIN" generate --desc "$DESC" \
  --hyper "$TINY/hyper.safetensors" \
  --experts "$TINY/expert_zh.gguf,$TINY/expert_rust.gguf,$TINY/expert_mix.gguf" \
  -o "$TINY/zh_rust_selfbuilt.gguf"

# 6) 严格 107 题留出集评测 + 自研引擎解码验证
python3 scripts/eval_selfbuilt.py --model "$TINY/zh_rust_selfbuilt.gguf" --max-new 128
"$BIN" tiny-speak -m "$TINY/zh_rust_selfbuilt.gguf" \
  -p $'用 Rust 实现下面的功能：\n\n计算两个整数的和\n\n' --max-new 48
