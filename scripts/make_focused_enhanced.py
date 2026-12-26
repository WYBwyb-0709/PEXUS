#!/usr/bin/env python3
"""构造「评测同分布增强」语料：在 v6 focused 基础上，按小比例混入
经严格 rustc 自验、且与评测答案分布对齐的 Haiku-Rust 短小 std-only 子集。

动机：v2clean 把 14.7M tokens 全量开源数据混入，虽严格自验且零重叠，但答案
偏长（p50=402 vs 评测 127）、外部 use 多（51%）、/// 注释多（76%）、pub fn 多
（94%），分布偏移导致评测下降。本脚本先把 Haiku 清洗到与评测同分布：
  - 仅保留短小（清洗后 ≤256 tokens）、std-only（无 use / extern crate）、
    无 fn main、无 #[test] 的纯函数样本；
  - 剥离 /// 与 // 注释行、pub 修饰，使格式贴近评测答案；
  - 归一化（小写+空白折叠）精确 + 子串近似排除 107 题主集与 200 题独立测试集。

基础样本与 scripts/make_focused_corpus.py 完全一致（同 seed、同构造顺序），
唯一变量为追加的增强样本，便于受控对照。
"""
import argparse
import hashlib
import json
import os
import random
import re
import struct
import sys

from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_focused_corpus as fc

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = fc.OUT
TOK = fc.TOK
BOS = fc.BOS
EOS = fc.EOS


def norm(s):
    return " ".join(s.lower().split()).strip()


def h(s):
    return hashlib.md5(norm(s).encode()).hexdigest()


def body_of(ins):
    return ins.split("\n\n\n")[-1] if "\n\n\n" in ins else ins


def exclusion_sets():
    ex_ins, ex_out, ex_body = set(), set(), []
    for rel in [
        "data/sft/verified_bridge/val.jsonl",
        "data/sft/heldout_open_rust.jsonl",
    ]:
        p = os.path.join(WORKSPACE, rel)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            ins = o.get("instruction") or ""
            out = o.get("output") or ""
            ex_ins.add(h(ins))
            ex_out.add(h(out))
            b = norm(body_of(ins))
            ex_ins.add(h(b))
            if len(b) > 40:
                ex_body.append(b)
    return ex_ins, ex_out, ex_body


def clean_answer(code):
    """剥离注释行与 pub 修饰，贴近评测答案格式（fn 开头、无注释为主）。"""
    lines = []
    in_block = False
    for line in code.splitlines():
        s = line.strip()
        if in_block:
            if "*/" in s:
                in_block = False
            continue
        if s.startswith("/*"):
            if "*/" not in s:
                in_block = True
            continue
        if s.startswith("//"):
            continue
        lines.append(line)
    code = "\n".join(lines).strip()
    code = re.sub(r"\bpub\s+(?=(fn|struct|enum|type|trait|const|static|use)\b)", "", code)
    # 折叠多余空行
    code = re.sub(r"\n{3,}", "\n\n", code)
    return code.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="corpus_enh")
    ap.add_argument("--enh-ratio", type=float, default=0.25,
                    help="增强样本数 / 基础 bridge 样本数")
    ap.add_argument("--max-out", type=int, default=256,
                    help="清洗后答案最大 token 数")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--zh-ratio", type=float, default=0.05)
    args = ap.parse_args()

    ex_ins, ex_out, ex_body = exclusion_sets()

    # ---- 1) 与 v6 focused 完全一致的基础样本 ----
    rng = random.Random(args.seed)
    pair_recs = []
    seen = set()
    for rel, weight in fc.BRIDGE_FILES:
        recs = fc.load_pairs(rel)
        for _ in range(weight):
            for ins, inp, ans in recs:
                key = (ins, inp, ans)
                if key in seen and weight > 1:
                    continue
                seen.add(key)
                pair_recs.append((ins, inp, ans))
    verified = fc.load_pairs(fc.BRIDGE_FILES[0][0])
    pair_recs.extend(verified * 2)

    samples = []
    for ins, inp, ans in pair_recs:
        s = fc.make_sample(ins, inp, ans, rng)
        if s:
            samples.append(s)
    n_base = len(samples)

    # ---- 2) 同分布增强样本 ----
    pool = []
    p = os.path.join(WORKSPACE, "data/sft/haiku_rust_verified.jsonl")
    raw_hit = 0
    kept = 0
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        ins = (o.get("instruction") or "").strip()
        out = clean_answer(o.get("output") or "")
        if not ins or not out or "fn " not in out:
            continue
        # 归一化去污：指令、答案、任务体三重排除
        b = norm(body_of(ins))
        if h(ins) in ex_ins or h(out) in ex_out or h(b) in ex_ins:
            raw_hit += 1
            continue
        if len(b) > 40 and any(len(v) > 40 and (b in v or v in b) for v in ex_body):
            raw_hit += 1
            continue
        if "use " in out or "extern crate" in out or "fn main" in out or "#[test]" in out:
            continue
        if len(TOK.encode(out, add_special_tokens=False).ids) > args.max_out:
            continue
        if len(out) <= 12:
            continue
        pool.append((ins, "", out))
        kept += 1

    n_enh = int(n_base * args.enh_ratio)
    # 用独立 rng，避免干扰基础样本的构造/抽样序列，保证受控对照
    enh_rng = random.Random(args.seed + 1)
    enh_rng.shuffle(pool)
    chosen = pool[:n_enh]
    for ins, inp, ans in chosen:
        s = fc.make_sample(ins, inp, ans, enh_rng)
        if s:
            samples.append(s)

    # ---- 3) 通用中文对话 + 纯 Rust 续写（与 v6 一致的保通顺度配比）----
    zh_recs = []
    for rel in fc.ZH_FILES:
        zh_recs.extend(fc.load_pairs(rel))
    n_zh = int(len(pair_recs) * args.zh_ratio)
    if n_zh > 0 and zh_recs:
        for ins, inp, ans in rng.sample(zh_recs, k=min(n_zh, len(zh_recs))):
            s = fc.make_sample(ins, inp, ans, rng, mask_prompt=False)
            if s:
                samples.append(s)
    plain = [fc.enc(a) + [EOS] for _, _, a in pair_recs]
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
        f"[enhanced] 同分布候选池 {kept} 条（去污命中 {raw_hit}）| "
        f"采用增强 {len(chosen)} 条 / 基础 {n_base} 条 ({args.enh_ratio:.2f}) | "
        f"总样本 {len(samples):,} | tokens {len(toks):,} | 答案段占比 {sum(masks)/len(masks):.1%}"
    )


if __name__ == "__main__":
    main()