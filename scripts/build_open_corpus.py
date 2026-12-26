#!/usr/bin/env python3
"""
把多方查证的高口碑开源语料清洗成自研 TinyLM 训练文本。

来源（均已在 scripts/open_corpus_provenance.md 记录 star/许可/用途）：
  - sunface/rust-course (31.3K★)  中文 Rust 教程 md
  - rust-lang-cn/book-cn (Apache-2.0) 官方 Rust 书中文翻译 md
  - rust-lang/book / rust-by-example  Rust 官方书与示例 md
  - tokio / ripgrep / clap / serde   高 star 真实 Rust 源码 .rs
  - wikimedia/wikipedia 20231101.zh  中文维基百科

输出 data/tiny/open/ 下分源干净文本，供 make_open_corpus.py 编码为 token 流。
"""
import hashlib
import os
import re
import struct
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer

WS = "/workspace"
RAW = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-03829ef1b000/raw_corpus"
OUT = os.path.join(WS, "data", "tiny", "open")
os.makedirs(OUT, exist_ok=True)

MD_LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)")
HTML = re.compile(r"<[^>]+>")
FRONTMATTER = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
WS_LINES = re.compile(r"\n{3,}")


def clean_md(text: str) -> str:
    text = FRONTMATTER.sub("", text)
    text = MD_LINK.sub(lambda m: m.group(1) or "", text)
    text = HTML.sub("", text)
    text = WS_LINES.sub("\n\n", text)
    return text.strip()


def clean_rs(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        if len(ln) > 300:  # 屏蔽生成代码/测试夹具超长行
            continue
        lines.append(ln.rstrip())
    return "\n".join(lines).strip()


def collect_md(repo: str) -> list[str]:
    root = os.path.join(RAW, repo)
    out = []
    for dirpath, _, files in os.walk(root):
        if any(s in dirpath for s in ("/.git", "/target", "node_modules")):
            continue
        for fn in files:
            if not fn.endswith(".md"):
                continue
            p = os.path.join(dirpath, fn)
            try:
                t = clean_md(open(p, encoding="utf-8", errors="ignore").read())
            except Exception:
                continue
            if len(t) >= 80:
                out.append(t)
    return out


def collect_rs(repo: str) -> list[str]:
    root = os.path.join(RAW, repo)
    out = []
    for dirpath, _, files in os.walk(root):
        if any(s in dirpath for s in ("/.git", "/target", "/tests", "/benches")):
            continue
        for fn in files:
            if not fn.endswith(".rs"):
                continue
            p = os.path.join(dirpath, fn)
            try:
                t = clean_rs(open(p, encoding="utf-8", errors="ignore").read())
            except Exception:
                continue
            # 过滤注释占比过高或过短的文件
            if len(t) < 120:
                continue
            code_lines = [l for l in t.splitlines() if l.strip() and not l.strip().startswith("//")]
            if len(code_lines) < 5:
                continue
            out.append(t)
    return out


def collect_wiki(max_rows: int = 120000) -> list[str]:
    t = pq.read_table(os.path.join(RAW, "wiki_zh_0000.parquet"), columns=["title", "text"])
    out = []
    for i in range(min(max_rows, t.num_rows)):
        title = t["title"][i].as_py() or ""
        text = t["text"][i].as_py() or ""
        if len(text) < 200:
            continue
        # 取前 4000 字，避免单条超长主导
        out.append(f"{title}\n\n{text[:4000]}".strip())
    return out


def dedup(texts: list[str]) -> list[str]:
    seen = set()
    out = []
    for t in texts:
        h = hashlib.md5(t[:300].encode("utf-8", errors="ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(t)
    return out


def write_texts(name: str, texts: list[str]):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t.replace("\n", "\\n") + "\n")  # 每条一行，便于按段读取
    print(f"[open] {name}: {len(texts)} 段, {sum(len(t) for t in texts)/1e6:.2f}M 字符")
    return p


def main():
    tok = Tokenizer.from_file(os.path.join(WS, "data", "tiny", "tokenizer.json"))
    groups = {
        "zh_rust_course": dedup(collect_md("rust-course") + collect_md("book-cn")),
        "rust_book": dedup(collect_md("book") + collect_md("rust-by-example")),
        "rust_code": dedup(
            collect_rs("tokio") + collect_rs("ripgrep") + collect_rs("clap") + collect_rs("serde")
        ),
        "zh_wiki": dedup(collect_wiki()),
    }
    total = 0
    for name, texts in groups.items():
        write_texts(name + ".txt", texts)
        # 估算 token 数（抽样 500 段）
        sample = texts[:500]
        if sample:
            avg = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in sample) / len(sample)
            est = int(avg * len(texts))
            total += est
            print(f"       估算 tokens ≈ {est/1e6:.2f}M (avg {avg:.0f}/段)")
    print(f"[open] 合计估算 ≈ {total/1e6:.2f}M tokens")


if __name__ == "__main__":
    main()
