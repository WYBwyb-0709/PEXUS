#!/usr/bin/env bash
# 同口径对比基座 vs SFT 模型：相同评测集、相同生成参数、相同小子集。
# 用途：用真实数据回答"SFT 是否把能力从基线拉起来"。
set -euo pipefail
cd /workspace

CLI=./target/release/llm-weightgen
EVAL="python3 scripts/eval_model.py --workers 2 --limit ${LIMIT:-15} \
  --max-new-rust ${MAXNEW:-128} --max-new-mcq 4"
DATA="data/eval/rust_humaneval.jsonl data/eval/ceval_subset_val.jsonl"

echo "========== 基座 SmolLM2-135M Q8_0 =========="
$EVAL --dataset $DATA --model-arg data/smollm2-135m-q8.gguf \
  --out reports/eval_cmp_base.json

echo "========== SFT codezh-200 =========="
$EVAL --dataset $DATA --model-arg data/sft-codezh-200.gguf \
  --out reports/eval_cmp_sft.json

echo "========== 对比摘要 =========="
python3 - <<'PY'
import json
for tag in ['base', 'sft']:
    p = f'/workspace/reports/eval_cmp_{tag}.json'
    try:
        d = json.load(open(p))
        print(f'--- {tag} ---')
        print(d.get('summary', '')[:800])
    except Exception as e:
        print(tag, '读取失败', e)
PY
