#!/usr/bin/env python3
"""构造「中文指令 → Rust 代码」高纯度对齐语料（严格排除评测集）。

动机：旧 masked 语料混入 17805 条通用中文对话（无 Rust 代码），
把真正对口的「中文→Rust」样本稀释到不足 1/3；且与评测集同源同分布的
verified_bridge/train 仅占很小比例。本脚本按任务分布重新配比：
  - 4 份中文 bridge 数据（中文指令 → Rust 代码）为主体；
  - verified_bridge/train（与评测集同源、rustc 验证）过采样；
  - 少量通用中文对话保中文通顺度、少量纯 Rust 答案续写保代码流畅。

输出与 .tokens 等长的 .mask（u8，1=答案段计 loss，0=提示词段不计 loss）。
"""
import hashlib
import json
import os
import random
import struct
import sys

from tokenizers import Tokenizer

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WORKSPACE, "data", "tiny")
TOK = Tokenizer.from_file(os.path.join(OUT, "tokenizer.json"))
BOS = TOK.token_to_id("<|im_start|>")
EOS = TOK.token_to_id("<|im_end|>")

# 严格排除 data/sft/verified_bridge/val.jsonl（107 题评测集）
BRIDGE_FILES = [
    ("data/sft/verified_bridge/train.jsonl", 3),  # 与评测同源同分布，过采样
    ("data/sft/bridge/train.jsonl", 1),
    ("data/sft/bridge_short/train.jsonl", 1),
    ("data/sft/clean_fn_bridge/train.jsonl", 1),
]
ZH_FILES = ["data/sft/zh/train.jsonl"]
RUST_FILES = ["data/sft/rust_verified.jsonl", "data/sft/rust/train.jsonl"]


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def norm(s):
    return " ".join(s.lower().split()).strip()


def h(s):
    return hashlib.md5(norm(s).encode()).hexdigest()


def eval_exclusions():
    """真正读取评测集与独立测试集，构建规范化排除集合。"""
    ex_ins, ex_out, ex_body = set(), set(), set()
    for rel in ["data/sft/verified_bridge/val.jsonl", "data/sft/heldout_open_rust_500.jsonl"]:
        p = os.path.join(WORKSPACE, rel)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            ins = (o.get("instruction") or "").strip()
            out = (o.get("output") or "").strip()
            ex_ins.add(h(ins))
            ex_out.add(h(out))
            body = ins.split("\n\n\n")[-1] if "\n\n\n" in ins else ins
            if len(norm(body)) > 40:
                ex_body.add(norm(body))
    return ex_ins, ex_out, ex_body


EX_INS, EX_OUT, EX_BODY = eval_exclusions()


def is_eval(ins, ans):
    """规范化精确 + 子串近似排除，避免大小写/空白差异导致的评测泄漏。"""
    if h(ins) in EX_INS or h(ans) in EX_OUT:
        return True
    body = norm(ins.split("\n\n\n")[-1] if "\n\n\n" in ins else ins)
    if body in EX_BODY:
        return True
    if len(body) > 40 and any(len(v) > 40 and (body in v or v in body) for v in EX_BODY):
        return True
    return False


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
        ans = (o.get("output") or "").strip()
        ins = (o.get("instruction") or "").strip() if isinstance(o.get("instruction"), str) else ""
        inp = (o.get("input") or "").strip() if isinstance(o.get("input"), str) else ""
        if not isinstance(ans, str) or len(ans) <= 12:
            continue
        if is_eval(ins, ans):
            continue
        out.append((ins, inp, ans))
    return out


def make_sample(ins, inp, ans, rng, mask_prompt=True):
    head = ins + ("\n" + inp if inp else "")
    sep = enc("\n\n")
    head_ids = [BOS] + enc(head) + sep
    ans_ids = enc(ans) + [EOS]
    if not ans_ids:
        return None
    ids = head_ids + ans_ids
    mask = ([0] * len(head_ids) if mask_prompt else [1] * len(head_ids)) + [1] * len(ans_ids)
    return ids, mask


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="corpus_focused")
    ap.add_argument("--zh-ratio", type=float, default=0.05, help="通用中文对话混入比例")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pair_recs = []
    seen = set()
    for rel, weight in BRIDGE_FILES:
        recs = load_pairs(rel)
        for _ in range(weight):
            for ins, inp, ans in recs:
                key = (ins, inp, ans)
                if key in seen and weight > 1:
                    continue
                seen.add(key)
                pair_recs.append((ins, inp, ans))
    # 上面去重后，再对 verified_bridge/train 真正过采样
    verified = load_pairs(BRIDGE_FILES[0][0])
    pair_recs.extend(verified * 2)

    samples = []
    for ins, inp, ans in pair_recs:
        s = make_sample(ins, inp, ans, rng)
        if s:
            samples.append(s)

    # 少量通用中文对话（无 mask，维持中文理解）
    zh_recs = []
    for rel in ZH_FILES:
        zh_recs.extend(load_pairs(rel))
    n_zh = int(len(pair_recs) * args.zh_ratio)
    if n_zh > 0 and zh_recs:
        for ins, inp, ans in rng.sample(zh_recs, k=min(n_zh, len(zh_recs))):
            s = make_sample(ins, inp, ans, rng, mask_prompt=False)
            if s:
                samples.append(s)

    # 5% 纯 Rust 答案续写（全 1，维持代码通顺）
    plain = [enc(a) + [EOS] for _, _, a in pair_recs]
    for ids in rng.sample(plain, k=max(1, len(plain) // 20)):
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
        f"[focused] 样本 {len(samples):,} 条 | tokens {len(toks):,} | "
        f"答案段占比 {sum(masks) / len(masks):.1%} | 已排除评测集"
    )


if __name__ == "__main__":
    main()
