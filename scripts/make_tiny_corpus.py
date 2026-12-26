#!/usr/bin/env python3
"""
把真实中文 + Rust 语料用自研 tokenizer 编码成 u32 token 流，供 TinyLM 训练。
输出：
  data/tiny/corpus_zh.tokens    中文对话
  data/tiny/corpus_rust.tokens  Rust 代码
  data/tiny/corpus_mix.tokens   混合
  data/tiny/corpus_val.tokens   留出验证（不参与训练）
"""
import json
import os
import random
import struct

from tokenizers import Tokenizer

WORKSPACE = "/workspace"
OUT = os.path.join(WORKSPACE, "data", "tiny")
tok = Tokenizer.from_file(os.path.join(OUT, "tokenizer.json"))
EOS = tok.token_to_id("<|im_end|>")
BOS = tok.token_to_id("<|im_start|>")


def load(rel, keys=("output",)):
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
        for k in keys:
            v = o.get(k)
            if isinstance(v, str) and len(v.strip()) > 12:
                out.append(v.strip())
    return out


def write_tokens(path, texts, seed=42):
    random.Random(seed).shuffle(texts)
    ids = []
    for t in texts:
        ids.append(BOS)
        ids.extend(tok.encode(t, add_special_tokens=False).ids)
        ids.append(EOS)
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}I", *ids))
    print(f"[corpus] {os.path.basename(path)}: {len(texts)} 段, {len(ids)} tokens")
    return ids


def load_pairs(rel):
    """读取完整 (instruction, input, output) 三元组，不丢掉条件信号。"""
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
        ins = o.get("instruction") or ""
        inp = o.get("input") or ""
        ans = o.get("output") or ""
        if not isinstance(ans, str) or len(ans.strip()) <= 12:
            continue
        if not isinstance(ins, str):
            ins = ""
        if not isinstance(inp, str):
            inp = ""
        out.append((ins.strip(), inp.strip(), ans.strip()))
    return out


def format_pair(ins, inp, ans):
    """统一条件生成格式：中文指令(可含输入) → 答案。"""
    head = ins
    if inp:
        head = (head + "\n" + inp) if head else inp
    return (head + "\n\n" + ans) if head else ans


def build_paired_corpus():
    """v2：纳入全部 8 份 SFT 数据，保留「指令 → 答案」配对，并混入少量纯答案续写。"""
    files = [
        "data/sft/bridge/train.jsonl",
        "data/sft/bridge_short/train.jsonl",
        "data/sft/clean_fn_bridge/train.jsonl",
        "data/sft/rust/train.jsonl",
        "data/sft/rust_verified.jsonl",
        "data/sft/verified_bridge/train.jsonl",
        "data/sft/verified_bridge/val.jsonl",
        "data/sft/zh/train.jsonl",
    ]
    recs = []
    seen = set()
    for rel in files:
        for ins, inp, ans in load_pairs(rel):
            key = (ins, inp, ans)
            if key in seen:
                continue
            seen.add(key)
            recs.append((ins, inp, ans))
    rng = random.Random(2025)
    rng.shuffle(recs)
    val = recs[:300]
    train = recs[300:]

    def is_rust(ans):
        return ("fn " in ans or "impl " in ans or "pub " in ans) and ("{" in ans)

    def is_zh(s):
        return any("\u4e00" <= c <= "\u9fff" for c in s)

    pair_all = [format_pair(i, p, a) for i, p, a in train]
    # 混入 15% 纯答案段落，维持无条件续写能力
    plain = [a for _, _, a in train]
    plain = rng.sample(plain, k=max(1, len(plain) // 7))
    write_tokens(os.path.join(OUT, "corpus_pair_mix.tokens"), pair_all + plain)
    write_tokens(
        os.path.join(OUT, "corpus_pair_zh.tokens"),
        [format_pair(i, p, a) for i, p, a in train if is_zh(i)],
    )
    write_tokens(
        os.path.join(OUT, "corpus_pair_rust.tokens"),
        [format_pair(i, p, a) for i, p, a in train if is_rust(a)],
    )
    write_tokens(
        os.path.join(OUT, "corpus_pair_val.tokens"),
        [format_pair(i, p, a) for i, p, a in val],
        seed=99,
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    zh = load("data/sft/zh/train.jsonl")
    rust = load("data/sft/rust_verified.jsonl")
    bridge = load("data/sft/verified_bridge/train.jsonl", ("output", "instruction"))
    clean = load("data/sft/clean_fn_bridge/train.jsonl", ("output",))

    rng = random.Random(1337)
    all_texts = zh + rust + bridge + clean
    rng.shuffle(all_texts)
    val = all_texts[:300]
    train_rest = all_texts[300:]

    write_tokens(os.path.join(OUT, "corpus_zh.tokens"), zh)
    write_tokens(os.path.join(OUT, "corpus_rust.tokens"), rust + clean)
    write_tokens(os.path.join(OUT, "corpus_mix.tokens"), train_rest)
    write_tokens(os.path.join(OUT, "corpus_val.tokens"), val, seed=99)
    build_paired_corpus()


if __name__ == "__main__":
    main()
