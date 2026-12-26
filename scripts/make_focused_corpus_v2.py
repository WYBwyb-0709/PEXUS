#!/usr/bin/env python3
"""构造 v2 高纯度「中文模板 + 英文任务 → Rust 代码」对齐语料。

关键洞察：verified_bridge/val.jsonl 的 107 题全部使用同一模板
  「用 Rust 实现下面的功能：\n\n\n{英文任务}\n只输出 Rust 代码，不要解释或 main 函数。」
因此任何「英文任务 → rustc 验证 Rust 代码」的开源数据，套上该模板即为同源同分布训练数据。

本脚本：
  1. 严格排除 107 题评测集（instruction / output 精确哈希 + 任务体哈希）；
  2. 从新增开源数据中留出独立测试集（默认 200 题）用于交叉验证泛化；
  3. 按可配置权重混合同源 bridge、Magicoder-Rust、Haiku-Rust、通用中文对话、纯 Rust 续写；
  4. 输出与 .tokens 等长的 .mask（1=答案段计 loss，0=提示词不计 loss）。
"""
import argparse
import hashlib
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
TEMPLATE = "用 Rust 实现下面的功能：\n\n\n{task}\n只输出 Rust 代码，不要解释或 main 函数。"

VAL = "data/sft/verified_bridge/val.jsonl"
BRIDGE = [
    ("data/sft/verified_bridge/train.jsonl", 2),
    ("data/sft/bridge/train.jsonl", 1),
    ("data/sft/bridge_short/train.jsonl", 1),
    ("data/sft/clean_fn_bridge/train.jsonl", 1),
]
EXTRA = [
    "data/sft/magicoder_rust_verified.jsonl",
    "data/sft/haiku_rust_verified.jsonl",
]
ZH_FILES = ["data/sft/zh/train.jsonl"]


def norm(s):
    """规范化：小写 + 折叠空白。评测集与开源数据常仅大小写/空白不同，必须归一化后再排除。"""
    return " ".join(s.lower().split()).strip()


def h(s):
    return hashlib.md5(norm(s).encode()).hexdigest()


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def body(ins):
    """抽取模板中间的英文任务体，用于去重与排除。"""
    if ins.startswith("用 Rust 实现下面的功能："):
        return ins.split("\n\n\n", 1)[-1].rsplit("\n只输出 Rust 代码", 1)[0].strip()
    return ins.strip()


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
        out.append((ins, inp, ans))
    return out


def make_sample(ins, inp, ans, mask_prompt=True):
    head = ins + ("\n" + inp if inp else "")
    head_ids = [BOS] + enc(head) + enc("\n\n")
    ans_ids = enc(ans) + [EOS]
    if not ans_ids:
        return None
    ids = head_ids + ans_ids
    mask = ([0] * len(head_ids) if mask_prompt else [1] * len(head_ids)) + [1] * len(ans_ids)
    return ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="corpus_v2")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--extra-weight", type=float, default=1.0, help="新增开源数据重复次数")
    ap.add_argument("--verified-weight", type=int, default=2, help="verified_bridge/train 过采样次数")
    ap.add_argument("--zh-ratio", type=float, default=0.05)
    ap.add_argument("--heldout", type=int, default=200, help="从新增数据中留出的独立测试题数")
    ap.add_argument("--no-extra", action="store_true", help="仅用旧 bridge（对照基线）")
    ap.add_argument("--sources", default=",".join(EXTRA), help="逗号分隔的新增数据源文件")
    ap.add_argument("--heldout-out", default="data/sft/heldout_open_rust.jsonl", help="独立测试集输出路径")
    ap.add_argument("--exclude-heldout", default="", help="额外排除的独立测试集路径")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 排除集合：评测集 instruction/output/任务体（规范化后精确 + 子串近似）
    val_rows = load_pairs(VAL)
    ex_ins = {h(ins) for ins, _, _ in val_rows}
    ex_out = {h(ans) for _, _, ans in val_rows}
    ex_body = {h(body(ins)) for ins, _, _ in val_rows}
    ex_body_norm = [norm(body(ins)) for ins, _, _ in val_rows]
    if args.exclude_heldout and os.path.exists(os.path.join(WORKSPACE, args.exclude_heldout)):
        for ins, _, ans in load_pairs(args.exclude_heldout):
            ex_ins.add(h(ins))
            ex_out.add(h(ans))
            ex_body.add(h(body(ins)))
            ex_body_norm.append(norm(body(ins)))
    print(f"[v2] 排除集：评测 {len(val_rows)} 题 + 独立测试集，任务体 {len(ex_body)} 个（规范化）", flush=True)

    def clean(recs):
        kept = []
        for ins, inp, ans in recs:
            b = norm(body(ins))
            if h(ins) in ex_ins or h(ans) in ex_out or h(b) in ex_body:
                continue
            # 子串近似排除：评测任务体与候选互为子串即剔除
            if len(b) > 40 and any(len(v) > 40 and (b in v or v in b) for v in ex_body_norm):
                continue
            kept.append((ins, inp, ans))
        return kept

    # 新增开源数据：先留出独立测试集，余下进训练
    extra = []
    if not args.no_extra:
        for rel in args.sources.split(","):
            if rel.strip():
                extra.extend(clean(load_pairs(rel.strip())))
        # 按任务体去重
        dedup = {}
        for ins, inp, ans in extra:
            dedup.setdefault(h(body(ins)), (ins, inp, ans))
        extra = list(dedup.values())
        rng.shuffle(extra)
        heldout = extra[: args.heldout]
        held_keys = {h(body(ins)) for ins, _, _ in heldout}
        held_keys |= {h(ans) for _, _, ans in heldout}
        train_extra = [(ins, inp, ans) for ins, inp, ans in extra[args.heldout :]
                       if h(body(ins)) not in held_keys and h(ans) not in held_keys]
        if args.heldout > 0:
            ho_path = os.path.join(WORKSPACE, args.heldout_out)
            with open(ho_path, "w") as f:
                for ins, inp, ans in heldout:
                    f.write(json.dumps({"instruction": ins, "input": inp, "output": ans}, ensure_ascii=False) + "\n")
            print(f"[v2] 独立测试集 {len(heldout)} 题 -> {ho_path}", flush=True)
        print(f"[v2] 新增开源训练数据 {len(train_extra)} 条", flush=True)
    else:
        train_extra = []

    # 旧 bridge 数据（同源同分布）
    pair_recs = []
    seen = set()
    for rel, weight in BRIDGE:
        w = args.verified_weight if rel == BRIDGE[0][0] else weight
        recs = clean(load_pairs(rel))
        for ins, inp, ans in recs:
            key = (ins, inp, ans)
            if key in seen:
                continue
            seen.add(key)
            for _ in range(w):
                pair_recs.append((ins, inp, ans))
    # 新增开源数据按权重加入
    for _ in range(max(1, int(round(args.extra_weight)))):
        pair_recs.extend(train_extra)
    if args.extra_weight > int(args.extra_weight):
        frac = args.extra_weight - int(args.extra_weight)
        pair_recs.extend(rng.sample(train_extra, k=int(len(train_extra) * frac)))

    samples = []
    for ins, inp, ans in pair_recs:
        s = make_sample(ins, inp, ans, mask_prompt=True)
        if s:
            samples.append(s)

    # 少量通用中文对话保中文通顺
    zh_recs = []
    for rel in ZH_FILES:
        zh_recs.extend(clean(load_pairs(rel)))
    n_zh = int(len(pair_recs) * args.zh_ratio)
    if n_zh > 0 and zh_recs:
        for ins, inp, ans in rng.sample(zh_recs, k=min(n_zh, len(zh_recs))):
            s = make_sample(ins, inp, ans, mask_prompt=False)
            if s:
                samples.append(s)

    # 5% 纯 Rust 答案续写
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
        f"[v2] 样本 {len(samples):,} 条 | tokens {len(toks):,} | "
        f"答案段占比 {sum(masks)/len(masks):.1%} | 严格排除评测集"
    )


if __name__ == "__main__":
    main()
