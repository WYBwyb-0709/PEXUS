#!/usr/bin/env python3
"""在 v6 focused 语料基础上，受控混入同分布保编译合成增强数据。

受控设计：基础样本构造、中文对话抽样、纯 Rust 续写抽样的主 rng 序列与
scripts/make_focused_corpus.py 完全一致；增强样本用独立 rng 追加，
故 --aug-ratio 0 时与 corpus_focused.tokens/.mask 字节级一致。
"""
import argparse
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_focused_corpus as fc

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = fc.OUT
EOS = fc.EOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="corpus_focused_aug")
    ap.add_argument("--extra-bridge", default="data/sft/verified_bridge_aug.jsonl")
    ap.add_argument("--aug-ratio", type=float, default=1.0,
                    help="增强样本数 / 基础 bridge 样本数（1.0=全量）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--zh-ratio", type=float, default=0.05)
    args = ap.parse_args()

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

    # 独立 rng 追加同分布增强样本，不干扰主 rng 序列
    aug_recs = fc.load_pairs(args.extra_bridge)
    enh_rng = random.Random(args.seed + 1)
    n_aug = int(n_base * args.aug_ratio)
    enh_rng.shuffle(aug_recs)
    chosen = aug_recs[:n_aug]
    for ins, inp, ans in chosen:
        s = fc.make_sample(ins, inp, ans, enh_rng)
        if s:
            samples.append(s)

    # 与 v6 完全一致的主 rng 后续抽样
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
        f"[focused_aug] 基础 {n_base} 条 + 增强 {len(chosen)} 条 / 候选池 {len(aug_recs)} | "
        f"总样本 {len(samples):,} | tokens {len(toks):,} | 答案段占比 {sum(masks)/len(masks):.1%}"
    )


if __name__ == "__main__":
    main()
