#!/usr/bin/env python3
"""
可复用评测脚本：对 GGUF LLM 做 Rust 代码生成与中文选择题评测。

调用模型的方式固定为:
  cd /workspace && ./target/release/llm-weightgen complete -m <GGUF> -p <PROMPT> \
      --max-new <N> --seed <S>

数据集为 JSONL，每条记录含 "type" 字段:
  - type="rust":  需要 prompt / declaration / test / canonical_solution / entry_point
  - type="mcq":   需要 prompt / expected (选项字母) / subject (可选)

评测口径:
  - Rust: 若本机有 rustc，则把 "去外部 crate import 的声明 + 生成补全 + test" 写成
          .rs 文件，rustc --test 编译并运行，测试全过算 pass。否则退化为启发式
          (结构/词法覆盖率)。两种口径会分别报告，绝不用启发式冒充编译通过。
  - MCQ:  从生成文本里抽取 A/B/C/D，与 expected 精确匹配算对。

不编造结果：所有数字都来自实际调用模型的输出。
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

WORKSPACE = "/workspace"
DEFAULT_CLI = os.path.join(WORKSPACE, "target", "release", "llm-weightgen")
REPORTS_DIR = os.path.join(WORKSPACE, "reports")
DEFAULT_MODEL = os.path.join(WORKSPACE, "data", "smollm2-135m-q8.gguf")

LETTER_RE = re.compile(r"\b([ABCD])\b")
FENCE_RE = re.compile(r"```(?:rust|rs)?\s*(.*?)```", re.DOTALL)
EXT_CRATE_RE = re.compile(r"^\s*use\s+(?:rand|regex|md5)\b[^\n]*\n?", re.MULTILINE)


# --------------------------------------------------------------------------- #
# 基础设施
# --------------------------------------------------------------------------- #
def ensure_cli(cli_path):
    """二进制不存在则先 cargo build --release -p llm-weightgen。"""
    if os.path.isfile(cli_path) and os.access(cli_path, os.X_OK):
        return
    print(f"[setup] 未找到可执行二进制 {cli_path}，开始 cargo build ...", file=sys.stderr)
    r = subprocess.run(
        ["cargo", "build", "--release", "-p", "llm-weightgen"],
        cwd=WORKSPACE,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0 or not os.path.isfile(cli_path):
        raise RuntimeError(f"cargo build 失败:\n{r.stderr[-2000:]}")
    print("[setup] cargo build 完成。", file=sys.stderr)


def model_name(model_arg):
    if not model_arg:
        return "default"
    base = os.path.basename(model_arg)
    base = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", base) or "model"


def run_completion(cli, model_arg, prompt, max_new, seed, timeout):
    cmd = [cli, "complete", "-p", prompt, "--max-new", str(max_new), "--seed", str(seed)]
    if model_arg:
        cmd += ["-m", model_arg]
    try:
        r = subprocess.run(
            cmd,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if r.returncode != 0:
        return None, f"rc={r.returncode}: {r.stderr[-300:]}"
    return r.stdout, None


# --------------------------------------------------------------------------- #
# Rust 评测
# --------------------------------------------------------------------------- #
def clean_rust_completion(raw):
    """从模型输出里尽力抠出函数体代码块。"""
    m = FENCE_RE.search(raw)
    text = m.group(1) if m else raw
    # 去掉模型可能续写出的测试模块（它是评测器提供的，不能让模型自带）
    text = re.split(r"#\[cfg\(test\)\]|\bmod\s+tests\b", text)[0]
    return text.strip("\n")


def balance_braces(body, extra_opens=1):
    """让补全可编译。declaration 末尾自带一个 `{`，故额外计入 1 个开括号。
    右括号过多时删掉末尾多余的 `}`（模型偶尔会多写一个），不足时补齐。"""
    lines = body.splitlines()
    excess = sum(l.count("}") - l.count("{") for l in lines) - extra_opens
    while excess > 0 and lines and lines[-1].strip() == "}":
        lines.pop()
        excess -= 1
    body = "\n".join(lines)
    need = body.count("{") - body.count("}") + extra_opens
    if need > 0:
        body += "\n" + "}\n" * need
    return body


def build_rust_source(rec, body):
    decl = EXT_CRATE_RE.sub("", rec["declaration"])
    return decl + "\n" + body + "\n" + rec["test"] + "\n"


def heuristic_pass(rec, body):
    """弱启发式：结构 + 词法覆盖率，仅作诊断/无 rustc 时的兜底。"""
    canon = rec.get("canonical_solution", "")
    if body.count("{") < body.count("}"):
        return False
    if len(body.strip()) < 8:
        return False
    tok = lambda s: set(re.findall(r"[A-Za-z_]\w*|\d+|[<>!=]=?|[+\-*/]", s))
    ct = tok(canon)
    gt = tok(body)
    if not ct:
        return False
    coverage = len(ct & gt) / len(ct)
    return coverage >= 0.5


def compile_and_run(source, timeout):
    """返回 (passed: bool, detail: str)。"""
    if shutil.which("rustc") is None:
        return None, "no_rustc"
    with tempfile.TemporaryDirectory(prefix="evalrust_") as td:
        src = os.path.join(td, "solution.rs")
        exe = os.path.join(td, "solution_bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(source)
        try:
            c = subprocess.run(
                ["rustc", "--edition", "2021", "--test", src, "-o", exe],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if c.returncode != 0:
            return False, "compile_error"
        try:
            rr = subprocess.run([exe], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "run_timeout"
        if rr.returncode != 0:
            return False, "test_fail"
        return True, "compile_pass"


def eval_one_rust(rec, args):
    samples = []
    times = args.k if not args.validate_references else 1
    for j in range(times):
        seed = args.seed + j
        if args.validate_references:
            raw, err = rec.get("canonical_solution", ""), None
        else:
            raw, err = run_completion(args.cli, args.model_arg, rec["prompt"], args.max_new_rust, seed, args.timeout)
        if err:
            samples.append({"seed": seed, "error": err, "compile": False, "heuristic": False, "method": "error", "output": ""})
            continue
        body = balance_braces(clean_rust_completion(raw))
        heur = heuristic_pass(rec, body)
        if args.compile:
            passed, detail = compile_and_run(build_rust_source(rec, body), args.compile_timeout)
            if passed is None:  # 无 rustc -> 退化启发式
                method, final, detail = "heuristic_fallback", heur, "no_rustc"
            else:
                method, final = "compile", passed
        else:
            method, final, detail = "heuristic", heur, "compile_disabled"
        samples.append({
            "seed": seed,
            "compile": passed if args.compile and detail != "no_rustc" else None,
            "heuristic": heur,
            "method": method,
            "detail": detail,
            "output": body[:2000],
        })
    return samples


def aggregate_rust(results, args):
    n = len(results)
    def pass_at(samples, key):
        ok = False
        for s in samples:
            if s.get("error"):
                continue
            v = s.get(key)
            if v is True:
                ok = True
                break
        return ok

    primary_key = "compile" if args.compile and shutil.which("rustc") else "heuristic"
    passed_n = sum(1 for r in results if pass_at(r["samples"], primary_key))
    heuristic_n = sum(1 for r in results if pass_at(r["samples"], "heuristic"))
    # pass@1: 第一个样本通过的比例；pass@k: k 个样本中任一通过的比例
    pass1_n = sum(1 for r in results if r["samples"] and r["samples"][0].get(primary_key) is True)
    compile_n = sum(1 for r in results if pass_at(r["samples"], "compile"))
    return {
        "n": n,
        "k": args.k,
        "metric": "pass@1" if args.k == 1 else f"pass@{args.k}(any-of-k)",
        "primary_metric": primary_key,
        "pass@1": round(pass1_n / n, 4) if n else 0.0,
        "pass@k": round(passed_n / n, 4) if n else 0.0,
        "heuristic_diag": round(heuristic_n / n, 4) if n else 0.0,
        "compile_pass_tasks": compile_n,
        "tasks": results,
    }


# --------------------------------------------------------------------------- #
# MCQ 评测
# --------------------------------------------------------------------------- #
def eval_one_mcq(rec, args):
    samples = []
    for j in range(args.k):
        seed = args.seed + j
        raw, err = run_completion(args.cli, args.model_arg, rec["prompt"], args.max_new_mcq, seed, args.timeout)
        if err:
            samples.append({"seed": seed, "error": err, "pred": "", "correct": False})
            continue
        m = LETTER_RE.search(raw)
        pred = m.group(1) if m else ""
        samples.append({"seed": seed, "pred": pred, "correct": pred == rec["expected"], "output": raw[:500]})
    return samples


def aggregate_mcq(results):
    n = len(results)
    def first_correct(r):
        return bool(r["samples"] and r["samples"][0].get("correct"))
    corr = sum(1 for r in results if first_correct(r))
    by_subject = defaultdict(lambda: [0, 0])
    for r in results:
        s = r.get("subject", "unknown")
        by_subject[s][1] += 1
        if first_correct(r):
            by_subject[s][0] += 1
    majority = 0
    for r in results:
        votes = Counter(s.get("pred") for s in r["samples"] if s.get("pred"))
        if votes and votes.most_common(1)[0][0] == r["expected"]:
            majority += 1
    return {
        "n": n,
        "accuracy": round(corr / n, 4) if n else 0.0,
        "majority_vote_accuracy": round(majority / n, 4) if n else 0.0,
        "by_subject": {s: {"n": v[1], "correct": v[0], "accuracy": round(v[0] / v[1], 4)} for s, v in sorted(by_subject.items())},
        "tasks": results,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def load_dataset(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]
    return rows


def main():
    ap = argparse.ArgumentParser(description="Rust/中文 LLM 评测脚本（真实调用模型，不编造结果）")
    ap.add_argument("--dataset", nargs="+", required=True, help="一个或多个 JSONL 评测集路径")
    ap.add_argument("--model-arg", default=None,
                    help="传给推理 CLI -m 的 GGUF 路径；省略则用 CLI 默认模型")
    ap.add_argument("--cli", default=DEFAULT_CLI, help="llm-weightgen 可执行文件路径")
    ap.add_argument("--max-new", type=int, default=None,
                    help="同时覆盖两类生成 token 数（优先于下面的分项参数）")
    ap.add_argument("--max-new-rust", type=int, default=128, help="Rust 生成 token 数（默认 128）")
    ap.add_argument("--max-new-mcq", type=int, default=4, help="MCQ 生成 token 数（默认 4）")
    ap.add_argument("--limit", type=int, default=None, help="每个评测集只评估前 N 条（用于快速验证）")
    ap.add_argument("-k", type=int, default=1, help="每个 prompt 采样次数，用于 pass@k")
    ap.add_argument("--seed", type=int, default=42, help="基础随机种子，第 j 次采样用 seed+j")
    ap.add_argument("--no-compile", action="store_true", help="禁用 rustc 编译，改用启发式")
    ap.add_argument("--validate-references", action="store_true",
                    help="用 canonical_solution 代替模型生成，验证评测管线本身可用（不评模型）")
    ap.add_argument("--workers", type=int, default=2, help="并发调用模型的进程数（CPU 有限，建议 2）")
    ap.add_argument("--timeout", type=int, default=400, help="单次生成超时（秒）")
    ap.add_argument("--compile-timeout", type=int, default=60, help="rustc 编译/运行超时（秒）")
    ap.add_argument("--out", default=None, help="结果 JSON 路径；默认 /workspace/reports/eval_<模型名>.json")
    args = ap.parse_args()

    args.cli = os.path.abspath(args.cli)
    ensure_cli(args.cli)
    if args.max_new is not None:
        args.max_new_rust = args.max_new_mcq = args.max_new
    args.compile = not args.no_compile and shutil.which("rustc") is not None

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = args.out or os.path.join(REPORTS_DIR, f"eval_{model_name(args.model_arg)}.json")

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cli": args.cli,
            "model": args.model_arg or "CLI default (smollm2-135m-q8.gguf)",
            "model_name": model_name(args.model_arg),
            "k": args.k,
            "seed": args.seed,
            "decoding_note": ("llm-weightgen complete 固定 temperature=0（贪心），"
                              "--seed 对输出无影响；因此 k>1 的多次采样输出相同，"
                              "pass@k 会退化为 pass@1，不能视为真实多次采样估计。"),
            "max_new_rust": args.max_new_rust,
            "max_new_mcq": args.max_new_mcq,
            "rustc_available": shutil.which("rustc") is not None,
            "compile_enabled": args.compile,
            "workers": args.workers,
            "datasets": [os.path.abspath(p) for p in args.dataset],
            "limit": args.limit,
        },
        "results": {},
    }

    for ds in args.dataset:
        rows = load_dataset(ds, args.limit)
        name = os.path.splitext(os.path.basename(ds))[0]
        print(f"[eval] 数据集 {name}: {len(rows)} 条", file=sys.stderr)
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            if any(r.get("type") == "rust" for r in rows):
                rust_rows = [r for r in rows if r.get("type") == "rust"]
                futs = {ex.submit(eval_one_rust, r, args): r for r in rust_rows}
                res = []
                for fut in concurrent.futures.as_completed(futs):
                    r = futs[fut]
                    res.append({"task_id": r.get("task_id"), "subject": r.get("subject"), "samples": fut.result()})
                res.sort(key=lambda x: str(x["task_id"]))
                report["results"][name] = aggregate_rust(res, args)
            else:
                futs = {ex.submit(eval_one_mcq, r, args): r for r in rows}
                res = []
                for fut in concurrent.futures.as_completed(futs):
                    r = futs[fut]
                    res.append({"id": r.get("id"), "subject": r.get("subject"), "samples": fut.result()})
                res.sort(key=lambda x: str(x["id"]))
                report["results"][name] = aggregate_mcq(res)
        report["results"][name]["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"[eval] {name} 完成，用时 {report['results'][name]['elapsed_sec']}s", file=sys.stderr)

    # 可读 summary
    lines = ["=" * 64, "评测结果摘要（全部来自真实模型推理）", "=" * 64]
    lines.append(f"模型: {report['meta']['model']}")
    lines.append(f"编译评测: {'开启 (rustc)' if args.compile else '关闭（启发式）'}")
    if args.k > 1:
        lines.append("注意: 贪心解码下 seed 不影响输出，pass@k 不可当作真实多次采样估计。")
    for name, r in report["results"].items():
        lines.append(f"\n[{name}] n={r['n']}  用时={r.get('elapsed_sec')}s")
        if "pass@1" in r:
            lines.append(f"  pass@1 = {r['pass@1']:.4f}   {r['metric']} = {r['pass@k']:.4f}")
            lines.append(f"  编译通过任务数 = {r['compile_pass_tasks']}  启发式诊断 = {r['heuristic_diag']:.4f}")
        else:
            lines.append(f"  accuracy = {r['accuracy']:.4f}  多数投票 accuracy = {r['majority_vote_accuracy']:.4f}")
            for s, v in r["by_subject"].items():
                lines.append(f"    {s}: {v['correct']}/{v['n']} = {v['accuracy']:.4f}")
    summary = "\n".join(lines)
    report["summary"] = summary
    print(summary)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[done] 结构化结果已写入: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
