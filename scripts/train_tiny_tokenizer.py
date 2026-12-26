#!/usr/bin/env python3
"""
自研 TinyLM 的 BPE tokenizer 训练 + GGUF 元数据导出。

语料：本机真实中文 + Rust 文本（data/sft/，约 16.7M 字符）。
输出：
  data/tiny/tokenizer.json     训练与自检用
  data/tiny/vocab_meta.json    GGUF tokenizer.ggml.* 元数据（供 Rust GGUF writer 嵌入）
"""
import json
import os
import random

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

WORKSPACE = "/workspace"
OUT_DIR = os.path.join(WORKSPACE, "data", "tiny")
VOCAB_SIZE = 3072
SPECIALS = ["<|im_start|>", "<|im_end|>", "<pad>", "<unk>"]

SOURCES = [
    "data/sft/zh/train.jsonl",
    "data/sft/rust_verified.jsonl",
    "data/sft/verified_bridge/train.jsonl",
    "data/sft/clean_fn_bridge/train.jsonl",
]


def gather_texts(limit_chars=4_000_000):
    texts = []
    for rel in SOURCES:
        p = os.path.join(WORKSPACE, rel)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            for k in ("output", "instruction", "input"):
                v = o.get(k)
                if isinstance(v, str) and len(v) > 8:
                    texts.append(v)
    random.Random(42).shuffle(texts)
    out, total = [], 0
    for t in texts:
        out.append(t)
        total += len(t)
        if total >= limit_chars:
            break
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    texts = gather_texts()
    print(f"[tok] 语料片段 {len(texts)} 条，约 {sum(len(t) for t in texts)} 字符")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    tok_path = os.path.join(OUT_DIR, "tokenizer.json")
    tok.save(tok_path)

    # 从保存的 tokenizer.json 读取 model.vocab / model.merges
    raw = json.load(open(tok_path, encoding="utf-8"))
    vocab = raw["model"]["vocab"]        # token str -> id
    merges = raw["model"]["merges"]      # list[str] 或 list[[a,b]]
    id2tok = [""] * len(vocab)
    for t, i in vocab.items():
        id2tok[i] = t
    if merges and isinstance(merges[0], (list, tuple)):
        merges = [f"{a} {b}" for a, b in merges]
    special_ids = {tok.token_to_id(s) for s in SPECIALS}
    token_type = [2 if i in special_ids else 1 for i in range(len(id2tok))]

    meta = {
        "tokens": id2tok,
        "merges": merges,
        "token_type": token_type,
        "bos_token_id": tok.token_to_id("<|im_start|>"),
        "eos_token_id": tok.token_to_id("<|im_end|>"),
        "unk_token_id": tok.token_to_id("<unk>"),
        "pad_token_id": tok.token_to_id("<pad>"),
        "vocab_size": len(id2tok),
    }
    meta_path = os.path.join(OUT_DIR, "vocab_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    # 自检：中文 / Rust 往返
    for sample in ["中国的首都是北京。", "fn add(a: i32, b: i32) -> i32 { a + b }"]:
        ids = tok.encode(sample, add_special_tokens=False).ids
        back = tok.decode(ids, skip_special_tokens=True)
        assert back == sample, f"往返不一致: {back!r} != {sample!r}"
        print(f"[tok] 往返 OK ({len(ids)} tokens): {sample}")

    print(f"[tok] vocab={meta['vocab_size']} merges={len(meta['merges'])}")
    print(f"[tok] 已保存 {tok_path} 与 {meta_path}")


if __name__ == "__main__":
    main()
