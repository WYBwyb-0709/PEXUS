#!/usr/bin/env python3
"""批量评测：一次加载模型生成所有 prompt（极快），复用 eval_model 的判定口径。
生成走 batch_gen example（单个 llm-weightgen 进程），rustc 编译 / MCQ 抽取逻辑
直接 import eval_model，保证与逐条评测同口径、不编造结果。"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_model as E

WORKSPACE = "/workspace"
BATCH_BIN = os.path.join(WORKSPACE, "target", "release", "examples", "batch_gen")


def strip_model_tail(body):
    """诊断用：去掉 instruct 模型在 complete 模式下续写出的多余内容。
    只保留目标函数体——截断到首个 fn main / 块注释 / 新 fn 定义之前。
    这是评测口径的诊断变体，不代表标准 HumanEval 口径。"""
    cuts = [r"\n\s*fn\s+main\b", r"\n\s*/\*", r"\n\s*//\s*Check", r"\n\s*#\[cfg\(test\)\]"]
    end = len(body)
    for pat in cuts:
        m = re.search(pat, body)
        if m:
            end = min(end, m.start())
    return body[:end]


def batch_generate(model, reqs, max_new, seed):
    """reqs: list of {"id","prompt"}; 返回 {id: text}。"""
    p = subprocess.Popen(
        [BATCH_BIN, model],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, cwd=WORKSPACE,
    )
    lines = []
    for r in reqs:
        lines.append(json.dumps({
            "id": r["id"], "prompt": r["prompt"],
            "max_new": max_new, "seed": seed,
        }, ensure_ascii=False))
    payload = "\n".join(lines) + "\n"
    out, err = p.communicate(payload, timeout=3600)
    if p.returncode != 0:
        print("[batch_gen stderr]", err[-2000:], file=sys.stderr)
        raise RuntimeError(f"batch_gen rc={p.returncode}")
    # stderr 里的进度也打印出来便于观察
    for ln in err.splitlines():
        if ln.startswith("[batch]"):
            print(ln, file=sys.stderr)
    result = {}
    for ln in out.splitlines():
        try:
            o = json.loads(ln)
            result[o["id"]] = o["text"]
        except Exception:
            pass
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-rust", type=int, default=128)
    ap.add_argument("--max-new-mcq", type=int, default=8)
    ap.add_argument("--compile-timeout", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse-gen", action="store_true", help="复用已缓存的生成结果")
    ap.add_argument("--strip-tail", action="store_true",
                    help="诊断口径：截断 instruct 模型在 complete 模式续写的 fn main/注释尾巴")
    ap.add_argument("--cache-from", default=None,
                    help="显式指定生成缓存文件（配合 --reuse-gen，便于换判定口径秒级复评）")
    args = ap.parse_args()

    cache = args.out + ".gen.json"
    reuse_cache = args.cache_from if args.cache_from else cache
    t0 = time.time()
    all_text, records = {}, {}
    if args.reuse_gen and os.path.exists(reuse_cache):
        with open(reuse_cache, encoding="utf-8") as f:
            c = json.load(f)
        all_text, records = c["texts"], c["records"]
        print(f"[gen] 复用缓存 {reuse_cache}: {len(all_text)} 条", file=sys.stderr)
    else:
        for ds in args.dataset:
            with open(ds, encoding="utf-8") as f:
                recs = [json.loads(l) for l in f if l.strip()]
            if args.limit:
                recs = recs[:args.limit]
            reqs = [{"id": f"{os.path.basename(ds)}#{i}", "prompt": r["prompt"]}
                    for i, r in enumerate(recs)]
            mx = args.max_new_rust if recs and recs[0].get("type") == "rust" else args.max_new_mcq
            print(f"[gen] {ds}: {len(reqs)} 条, max_new={mx}", file=sys.stderr)
            texts = batch_generate(args.model, reqs, mx, 42)
            for i, r in enumerate(recs):
                rid = f"{os.path.basename(ds)}#{i}"
                all_text[rid] = texts.get(rid, "")
                records[rid] = r
        with open(cache, "w", encoding="utf-8") as f:
            json.dump({"texts": all_text, "records": records}, f, ensure_ascii=False)
        print(f"[gen] 生成结果缓存到 {cache}", file=sys.stderr)
    print(f"[gen] 全部生成完成, 用时 {time.time()-t0:.1f}s", file=sys.stderr)

    # 判定：复用 eval_model 函数，口径一致
    rust_results, mcq_results = [], []
    for rid, rec in records.items():
        raw = all_text[rid]
        if rec.get("type") == "rust":
            body = E.clean_rust_completion(raw)
            if args.strip_tail:
                body = strip_model_tail(body)
            body = E.balance_braces(body)
            heur = E.heuristic_pass(rec, body)
            passed, detail = E.compile_and_run(
                E.build_rust_source(rec, body), args.compile_timeout)
            rust_results.append({"samples": [{
                "compile": passed, "heuristic": heur, "detail": detail,
                "method": "compile" if passed is not None else "heuristic_fallback",
                "output": body[:2000],
            }]})
        else:
            m = E.LETTER_RE.search(raw)
            pred = m.group(1) if m else ""
            mcq_results.append({
                "samples": [{"pred": pred, "correct": pred == rec["expected"],
                             "output": raw[:500]}],
                "subject": rec.get("subject", "unknown"),
                "expected": rec["expected"],
            })

    report = {"model": args.model, "batch": True}
    if rust_results:
        report["rust"] = E.aggregate_rust(rust_results, type("A", (), {
            "k": 1, "compile": True, "seed": 42})())
    if mcq_results:
        report["mcq"] = E.aggregate_mcq(mcq_results)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if "rust" in report:
        r = report["rust"]
        print(f"[结果] Rust HumanEval: pass@1={r['pass@1']} "
              f"heuristic={r['heuristic_diag']} n={r['n']}")
    if "mcq" in report:
        m = report["mcq"]
        print(f"[结果] C-Eval MCQ: accuracy={m['accuracy']} n={m['n']}")
    print(f"[结果] 写入 {args.out}")


if __name__ == "__main__":
    main()
