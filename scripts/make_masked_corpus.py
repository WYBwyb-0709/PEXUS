#!/usr/bin/env python3
"""构造 masked SFT 语料：只在「答案段」计算语言建模 loss。

与 make_tiny_corpus.py 的区别：
1. 严格排除 data/sft/verified_bridge/val.jsonl（107 题评测集），保证评测是真正的留出集；
2. 输出与 .tokens 等长的 .mask（u8，1=答案段计 loss，0=提示词段不计 loss），
   让梯度聚焦「中文指令 → Rust 代码」条件映射，而非被提示词与通用语料稀释。
"""
import json
import os
import random
import struct

from tokenizers import Tokenizer

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WORKSPACE, "data", "tiny")
TOK = Tokenizer.from_file(os.path.join(OUT, "tokenizer.json"))
BOS = TOK.token_to_id("<|im_start|>")
EOS = TOK.token_to_id("<|im_end|>")

# 严格排除评测集 val.jsonl
SFT_FILES = [
    "data/sft/bridge/train.jsonl",
    "data/sft/bridge_short/train.jsonl",
    "data/sft/clean_fn_bridge/train.jsonl",
    "data/sft/rust/train.jsonl",
    "data/sft/rust_verified.jsonl",
    "data/sft/verified_bridge/train.jsonl",
    "data/sft/zh/train.jsonl",
]


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def load_pairs(rel):
    p = os.path.join(WORKSPACE, rel)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        ans = o.get("output") or ""
        ins = o.get("instruction") or ""
        inp = o.get("input") or ""
        if not isinstance(ans, str) or len(ans.strip()) <= 12:
            continue
        ins = ins.strip() if isinstance(ins, str) else ""
        inp = inp.strip() if isinstance(inp, str) else ""
        out.append((ins, inp, ans.strip()))
    return out


# 领域专家语料配比（严格排除评测集）
DOMAIN_FILES = {
    "zh": [
        "data/sft/zh/train.jsonl",
        "data/sft/bridge_short/train.jsonl",
        "data/sft/clean_fn_bridge/train.jsonl",
    ],
    "rust": [
        "data/sft/rust/train.jsonl",
        "data/sft/rust_verified.jsonl",
        "data/sft/verified_bridge/train.jsonl",
    ],
    "mix": SFT_FILES,
}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["all", "zh", "rust", "mix"], default="all")
    ap.add_argument("--prefix", default="corpus_masked")
    args = ap.parse_args()
    files = SFT_FILES if args.domain == "all" else DOMAIN_FILES[args.domain]
    recs = []
    seen = set()
    for rel in files:
        for ins, inp, ans in load_pairs(rel):
            key = (ins, inp, ans)
            if key in seen:
                continue
            seen.add(key)
            recs.append((ins, inp, ans))
    rng = random.Random(2026)
    rng.shuffle(recs)

    sep = enc("\n\n")
    samples = []
    for ins, inp, ans in recs:
        head = ins + ("\n" + inp if inp else "")
        head_ids = [BOS] + enc(head) + sep
        ans_ids = enc(ans) + [EOS]
        if not ans_ids:
            continue
        ids = head_ids + ans_ids
        mask = [0] * len(head_ids) + [1] * len(ans_ids)
        samples.append((ids, mask))

    # 混入 12% 纯答案续写段（全 1），维持无条件语言建模与代码通顺度
    plain = [enc(a) + [EOS] for _, _, a in recs]
    for ids in rng.sample(plain, k=max(1, len(plain) // 8)):
        samples.append((ids, [1] * len(ids)))
    rng.shuffle(samples)

    toks, masks = [], []
    for ids, m in samples:
        toks.extend(ids)
        masks.extend(m)

    with open(os.path.join(OUT, args.prefix + ".tokens"), "wb") as f:
        f.write(struct.pack(f"<{len(toks)}I", *toks))
    with open(os.path.join(OUT, args.prefix + ".mask"), "wb") as f:
        f.write(bytes(masks))
    print(
        f"[masked] {args.domain}/{args.prefix} 样本 {len(samples)} 条 | tokens {len(toks):,} | "
        f"答案段占比 {sum(masks) / len(masks):.1%} | 已排除评测集"
    )


if __name__ == "__main__":
    main()
