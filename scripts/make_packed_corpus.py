#!/usr/bin/env python3
"""构造「样本对齐打包」的 masked SFT 语料。

动机：普通连续 token 流按固定窗口切片会随机截断样本，导致
「中文指令 → Rust 答案」的对应关系在窗口边界被割裂。
本脚本把每条完整样本（[BOS] + 指令 + 答案 + [EOS]）贪心装进固定
seq+1 长度的 slot，slot 内多条样本拼接、尾部 <pad> 填充（mask=0），
配合 tiny-train --packed 使每个训练窗口严格落在 slot 边界上。

严格排除 data/sft/verified_bridge/val.jsonl（107 题评测集）。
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
PAD = TOK.token_to_id("<pad>")
SLOT = 257  # seq=256 -> 每个窗口占 seq+1=257 个 token（256 输入 + 1 目标偏移）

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


def main():
    recs, seen = [], set()
    for rel in SFT_FILES:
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
        if len(ids) > SLOT:
            # 超长样本：保留完整指令 + 尽量多答案，截断尾部并补 EOS
            ids = ids[: SLOT - 1] + [EOS]
        mask = [0] * len(head_ids) + [1] * (len(ids) - len(head_ids))
        mask = mask[:SLOT]
        samples.append((ids, mask))

    # 混入 12% 纯答案续写段（全 1），维持无条件语言建模与代码通顺度
    plain = [enc(a) + [EOS] for _, _, a in recs]
    for ids in rng.sample(plain, k=max(1, len(plain) // 8)):
        ids = ids[:SLOT]
        samples.append((ids, [1] * len(ids)))
    rng.shuffle(samples)

    slots = []
    cur_ids, cur_mask = [], []
    for ids, m in samples:
        if len(cur_ids) + len(ids) > SLOT:
            pad = SLOT - len(cur_ids)
            cur_ids += [PAD] * pad
            cur_mask += [0] * pad
            assert len(cur_ids) == SLOT
            slots.append((cur_ids, cur_mask))
            cur_ids, cur_mask = [], []
        cur_ids += ids
        cur_mask += m
    if cur_ids:
        pad = SLOT - len(cur_ids)
        cur_ids += [PAD] * pad
        cur_mask += [0] * pad
        slots.append((cur_ids, cur_mask))

    toks = [t for s, _ in slots for t in s]
    masks = [m for _, s in slots for m in s]
    with open(os.path.join(OUT, "corpus_packed.tokens"), "wb") as f:
        f.write(struct.pack(f"<{len(toks)}I", *toks))
    with open(os.path.join(OUT, "corpus_packed.mask"), "wb") as f:
        f.write(bytes(masks))
    print(
        f"[packed] 样本 {len(samples)} 条 | slot {len(slots)} 个 (slot={SLOT}) | "
        f"tokens {len(toks):,} | 答案段占比 {sum(masks)/len(masks):.1%} | 已排除评测集"
    )


if __name__ == "__main__":
    main()
