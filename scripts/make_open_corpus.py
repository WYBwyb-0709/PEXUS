#!/usr/bin/env python3
"""
把 build_open_corpus.py 清洗出的开源文本 + 现有 SFT 配对语料，
按比例均衡配比、段落级打乱，编码成自研 TinyLM 的 u32 token 流。

配比围绕「中文提示词 + Rust」目标：
  - 中文 Rust 教程 / 官方中文书（高权重重复，中文讲解 Rust）
  - Rust 官方书 / 示例 / 高 star 真实源码（Rust 语法密度）
  - 中文维基（通用中文通顺度与知识，按上限抽样避免淹没代码）
  - 现有 SFT 配对语料（中文指令 → Rust/中文 对齐格式）
"""
import os
import random
import struct

from tokenizers import Tokenizer

WS = "/workspace"
TINY = os.path.join(WS, "data", "tiny")
OPEN = os.path.join(TINY, "open")
tok = Tokenizer.from_file(os.path.join(TINY, "tokenizer.json"))
BOS = tok.token_to_id("<|im_start|>")
EOS = tok.token_to_id("<|im_end|>")


def read_lines(name):
    p = os.path.join(OPEN, name)
    return [l.rstrip("\n").replace("\\n", "\n") for l in open(p, encoding="utf-8") if l.strip()]


def encode_segments(texts, rng, max_chars=None):
    rng.shuffle(texts)
    ids = []
    for t in texts:
        if max_chars and len(t) > max_chars:
            t = t[:max_chars]
        ids.append(BOS)
        ids.extend(tok.encode(t, add_special_tokens=False).ids)
        ids.append(EOS)
    return ids


def write_tokens(path, ids):
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}I", *ids))
    print(f"[open_corpus] {os.path.basename(path)}: {len(ids)/1e6:.2f}M tokens")


def main():
    rng = random.Random(20251222)
    zh_rust = read_lines("zh_rust_course.txt")
    rust_book = read_lines("rust_book.txt")
    rust_code = read_lines("rust_code.txt")
    zh_wiki = read_lines("zh_wiki.txt")

    # 按段拆分超长教程文件（>6000 字的按段落切开，避免单段主导）
    def split_long(texts, limit=6000):
        out = []
        for t in texts:
            if len(t) <= limit:
                out.append(t)
                continue
            buf = []
            for para in t.split("\n\n"):
                if sum(len(x) for x in buf) + len(para) > limit and buf:
                    out.append("\n\n".join(buf))
                    buf = []
                buf.append(para)
            if buf:
                out.append("\n\n".join(buf))
        return out

    zh_rust = split_long(zh_rust)
    rust_book = split_long(rust_book)
    rust_code = split_long(rust_code)

    # 现有 SFT 配对语料（token 流，整体并入后按窗口打乱）
    sft = list(struct.unpack(
        f"<{os.path.getsize(os.path.join(TINY,'corpus_pair_mix.tokens'))//4}I",
        open(os.path.join(TINY, "corpus_pair_mix.tokens"), "rb").read(),
    ))

    # 中文维基抽样到约 40M tokens
    rng.shuffle(zh_wiki)
    wiki_pick = zh_wiki[:12000]

    parts = {
        "zh_rust": encode_segments(zh_rust * 3, rng),
        "rust_book": encode_segments(rust_book * 2, rng),
        "rust_code": encode_segments(rust_code * 2, rng),
        "zh_wiki": encode_segments(wiki_pick, rng),
        "sft_pairs": sft,
    }
    for name, ids in parts.items():
        print(f"  part {name:12s}: {len(ids)/1e6:.2f}M tokens")

    # 全量混合：按 128-token 窗口打乱，保证训练时各来源均匀
    win = 128
    windows = []
    for ids in parts.values():
        for i in range(0, len(ids) - win, win):
            windows.append(ids[i:i + win])
    rng.shuffle(windows)
    mix = []
    for w in windows:
        mix.extend(w)
    write_tokens(os.path.join(TINY, "corpus_open_mix.tokens"), mix)

    # 分领域子集（供三专家分化）
    rust_focus = parts["zh_rust"] + parts["rust_book"] + parts["rust_code"] + sft
    write_tokens(os.path.join(TINY, "corpus_open_rust.tokens"), rust_focus)
    zh_focus = parts["zh_rust"] + parts["zh_wiki"] + sft
    write_tokens(os.path.join(TINY, "corpus_open_zh.tokens"), zh_focus)


if __name__ == "__main__":
    main()
