#!/usr/bin/env python3
"""
自研 GGUF 真实评测：中文提示词 → 可编译 Rust 代码。

数据集：data/sft/verified_bridge/val.jsonl（107 条，参考代码经 rustc 验证）。
注意：v1~v4 的配对语料 make_tiny_corpus.py::build_paired_corpus 曾纳入此文件，
故这些版本的 0/107 是在「包含评测题的训练语料」上测得；masked SFT 语料
（scripts/make_masked_corpus.py）已严格排除此文件，用于真正的留出评测。
判定：tiny-speak 生成 → 提取 Rust 代码 → rustc --edition 2021 --crate-type lib --emit=metadata
      编译通过算 pass。严格口径，不编造结果。
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

WORKSPACE = "/workspace"
BIN = os.path.join(WORKSPACE, "target", "release", "llm-weightgen")
FENCE = re.compile(r"```(?:rust|rs)?\s*(.*?)```", re.DOTALL)


def extract_code(raw: str) -> str:
    m = FENCE.search(raw)
    return (m.group(1) if m else raw).strip()


def compile_check(code: str, timeout=15) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty"
    with tempfile.TemporaryDirectory(prefix="sb_") as td:
        src, out = os.path.join(td, "c.rs"), os.path.join(td, "c.rmeta")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            r = subprocess.run(
                ["rustc", "--edition", "2021", "--crate-type", "lib",
                 "--emit=metadata", "-o", out, src],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, "ok"
        err = [l for l in r.stderr.splitlines() if "error" in l.lower()]
        return False, (err[0] if err else "fail")[:100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="data/sft/verified_bridge/val.jsonl")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.dataset, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]
    passed = 0
    samples = []
    for i, r in enumerate(rows):
        prompt = (r.get("instruction") or r.get("zh_prompt") or "").strip() + "\n\n"
        cmd = [BIN, "tiny-speak", "-m", args.model, "-p", prompt,
               "--max-new", str(args.max_new), "--temperature", str(args.temperature),
               "--top-k", str(args.top_k), "--repeat-penalty", str(args.repeat_penalty)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=WORKSPACE, timeout=60)
            raw = p.stdout.strip()
        except subprocess.TimeoutExpired:
            raw = ""
        code = extract_code(raw)
        ok, why = compile_check(code)
        passed += int(ok)
        if i < 3:
            samples.append((i, ok, why, raw[:160]))
    print(f"[eval_selfbuilt] 模型 {args.model}")
    print(f"[eval_selfbuilt] 数据集 {args.dataset}  题数 {len(rows)}")
    print(f"[eval_selfbuilt] 可编译 Rust: {passed}/{len(rows)} = {passed/max(1,len(rows))*100:.2f}%")
    for i, ok, why, raw in samples:
        print(f"  样本 {i}: {'PASS' if ok else 'FAIL('+why+')'} | {raw!r}")


if __name__ == "__main__":
    main()
