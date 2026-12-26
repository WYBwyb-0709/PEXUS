#!/usr/bin/env python3
"""同分布保编译合成增强：把与评测集同源的 verified_bridge/train（967 条）
扩充为数千条同分布样本，缓解「同源干净数据太少 → 1000 步后过拟合」的核心瓶颈。

变换只在同一分布内进行，且同时修改 instruction 与 answer 以保持语义一致：
  1) 句式改写：把任务描述引导句换成评测集同分布的其他引导句（答案不变）；
  2) 标识符重命名：对答案中自定义函数名做一致重命名，instruction 若提及同步替换；
  3) 全部变体用与评测同款 rustc 严格验证可编译；
  4) 归一化（小写+空白折叠）精确 + 子串近似排除 107 题主集与 500 题独立测试集。

不做语义新增或外部数据混入，因此不会引入分布偏移。
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 评测集与同源数据里真实出现的引导句（同分布）
OPENERS = [
    "Write a Rust program that",
    "Write a Rust function that",
    "Can you provide a Rust program that",
    "Can you write a Rust routine to",
    "Create a Rust library that",
    "Create a Rust program that",
    "Develop a Rust library which",
    "Implement a Rust function that",
    "I need to create a Rust program that",
    "You are tasked with implementing a",
    "Could you write a Rust solution to",
    "Generate a Rust program that",
]

# 常见标准库/关键字函数名，不重命名
KEEP_FN = {
    "main", "new", "default", "from", "into", "clone", "len", "is_empty",
    "push", "pop", "get", "insert", "remove", "iter", "next", "collect",
    "unwrap", "expect", "map", "filter", "fold", "sum", "to_string",
    "as_str", "parse", "format", "println", "print", "vec", "sort",
    "sort_by", "contains", "starts_with", "ends_with", "split", "trim",
}

SUFFIXES = ["_impl", "_version", "_fn", "_helper", "_v2", "_solve", "_calc"]


def norm(s):
    return " ".join(s.lower().split()).strip()


def h(s):
    return hashlib.md5(norm(s).encode()).hexdigest()


def body_of(ins):
    return ins.split("\n\n\n")[-1] if "\n\n\n" in ins else ins


def compile_ok(code):
    if not code or len(code.strip()) < 12:
        return False
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "lib.rs")
        out = os.path.join(d, "lib.rmeta")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            r = subprocess.run(
                ["rustc", "--edition", "2021", "--crate-type", "lib",
                 "--emit=metadata", "-o", out, src],
                capture_output=True, timeout=15,
            )
            return r.returncode == 0
        except Exception:
            return False


def _verify(code):
    return compile_ok(code)


def rename_func(code, ins, old, new, rng):
    """一致重命名自定义函数名（词边界），同步改 instruction。"""
    pat = re.compile(r"\b" + re.escape(old) + r"\b")
    new_code = pat.sub(new, code)
    new_ins = pat.sub(new, ins)
    return new_code, new_ins


def para_phrase(task, rng):
    """替换任务描述引导句为同分布其他引导句。"""
    # 尝试匹配常见开头
    m = re.match(
        r"^\s*(Write a Rust (?:program|function|routine|library|solution|application)?"
        r"|Can you (?:provide|write|create) a Rust (?:program|function|routine|solution|library)?"
        r"|Create a Rust (?:program|library|application|function)?"
        r"|Develop a Rust (?:library|program|application|function)?"
        r"|Implement a Rust (?:function|program|library)?"
        r"|Generate a Rust (?:program|function|library)?"
        r"|I need to (?:create|write) a Rust (?:program|function|library)?"
        r"|Could you (?:write|provide) a Rust (?:solution|program|function)?"
        r"|You are tasked with (?:implementing|creating|writing) a)\b\s*",
        task, flags=re.IGNORECASE,
    )
    if not m:
        # 无标准引导句：在句首加一个同分布引导句，或原样保留
        if rng.random() < 0.5:
            return rng.choice(OPENERS) + " to " + task[0].lower() + task[1:]
        return task
    opener = rng.choice(OPENERS)
    # 处理 "You are tasked with implementing a" 这类自带冠词的引导句
    rest = task[m.end():].lstrip()
    if opener.endswith(" a"):
        if rest.startswith("a ") or rest.startswith("an "):
            rest = rest[2:]
    return opener + " " + rest


def build_variant(ins, out, rng):
    """生成一个同分布变体，返回 (new_ins, new_out) 或 None。"""
    prefix = ins.split("\n\n\n")[0] if "\n\n\n" in ins else ""
    suffix = "\n只输出 Rust 代码，不要解释或 main 函数。" if "只输出 Rust 代码" in ins else ""
    task = body_of(ins)
    if "只输出 Rust 代码" in task:
        task = task.replace("\n只输出 Rust 代码，不要解释或 main 函数。", "").strip()

    new_task = para_phrase(task, rng)
    new_out = out
    new_ins = prefix + "\n\n\n" + new_task + suffix

    # 自定义函数名重命名（约 70% 概率）
    fns = [m.group(1) for m in re.finditer(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)", out)]
    cands = [f for f in dict.fromkeys(fns) if f not in KEEP_FN and len(f) > 3]
    if cands and rng.random() < 0.7:
        old = rng.choice(cands)
        new = old + rng.choice(SUFFIXES)
        new_out, new_ins = rename_func(new_out, new_ins, old, new, rng)
    # 局部变量重命名（约 30% 概率，仅答案内）
    if rng.random() < 0.3:
        vars_ = [m.group(1) for m in re.finditer(r"\blet\s+mut\s+([a-z][a-z0-9_]{2,})", new_out)]
        vars_ = [v for v in dict.fromkeys(vars_) if v not in {"result", "count", "input", "output"}]
        if vars_:
            old = rng.choice(vars_)
            new = old + "_x"
            new_out = re.sub(r"\b" + re.escape(old) + r"\b", new, new_out)
    return new_ins, new_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-variants", type=int, default=3)
    ap.add_argument("--out", default="data/sft/verified_bridge_aug.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 排除集合：107 主集 + 500 独立集
    ex_ins, ex_out, ex_body = set(), set(), []
    for rel in [
        "data/sft/verified_bridge/val.jsonl",
        "data/sft/heldout_open_rust_500.jsonl",
    ]:
        p = os.path.join(WORKSPACE, rel)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            o = json.loads(line)
            ins = o.get("instruction") or ""
            out = o.get("output") or ""
            ex_ins.add(h(ins)); ex_out.add(h(out))
            b = norm(body_of(ins))
            ex_ins.add(h(b))
            if len(b) > 40:
                ex_body.append(b)

    src = os.path.join(WORKSPACE, "data/sft/verified_bridge/train.jsonl")
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    cands = []
    seen = set()
    for o in rows:
        ins = (o.get("instruction") or "").strip()
        out = (o.get("output") or "").strip()
        if h(ins) in seen:
            continue
        seen.add(h(ins))
        for k in range(args.n_variants):
            v = build_variant(ins, out, rng)
            if not v:
                continue
            ni, no = v
            b = norm(body_of(ni))
            if h(ni) in ex_ins or h(no) in ex_out or h(b) in ex_ins:
                continue
            if len(b) > 40 and any(len(x) > 40 and (b in x or x in b) for x in ex_body):
                continue
            if h(ni) in seen:
                continue
            seen.add(h(ni))
            cands.append({"instruction": ni, "input": o.get("input", ""), "output": no})

    print(f"[augment] 生成候选 {len(cands)} 条，开始 rustc 严格自验…")
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_verify, [c["output"] for c in cands]))
    verified = [c for c, ok in zip(cands, results) if ok]

    outp = os.path.join(WORKSPACE, args.out)
    with open(outp, "w", encoding="utf-8") as f:
        for c in verified:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(
        f"[augment] 源 {len(rows)} 条 → 候选 {len(cands)} 条 → "
        f"rustc 通过 {len(verified)} 条 ({len(verified)/max(1,len(cands)):.1%}) → {args.out}"
    )


if __name__ == "__main__":
    main()