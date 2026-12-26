#!/usr/bin/env python3
"""
Held-out 窄域评测：中文提示词 → 可编译 Rust 代码。

数据集：data/sft/verified_bridge/val.jsonl（107 条，未参与训练，且参考代码已经 rustc 编译验证）。
判定：模型 chat 生成 → 提取 Rust 代码 → `rustc --edition 2021 --crate-type lib --emit=metadata`
      编译通过算 pass。严格口径，不编造结果。

这个评测直接对应训练目标「中文引导 → 输出可编译 Rust 代码」，比 HumanEval 算法题
更能区分 0.5B 模型在窄域上的 SFT 收益。
"""
import argparse, json, os, re, subprocess, sys, tempfile, time

WORKSPACE = '/workspace'
BATCH_BIN = os.path.join(WORKSPACE, 'target', 'release', 'examples', 'batch_gen')
FENCE = re.compile(r'```(?:rust|rs)?\s*(.*?)```', re.DOTALL)


def extract_code(raw: str) -> str:
    m = FENCE.search(raw)
    return (m.group(1) if m else raw).strip()


def compile_check(code: str, timeout=15) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix='zrc_') as td:
        src, out = os.path.join(td, 'c.rs'), os.path.join(td, 'c.rmeta')
        with open(src, 'w') as f:
            f.write(code)
        try:
            r = subprocess.run(
                ['rustc', '--edition', '2021', '--crate-type', 'lib',
                 '--emit=metadata', '-o', out, src],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, 'timeout'
        if r.returncode == 0:
            return True, 'ok'
        err = [l for l in r.stderr.splitlines() if 'error' in l.lower()]
        return False, (err[0] if err else 'fail')[:120]


def batch_chat(model, reqs, max_new, seed):
    payload = ''.join(
        json.dumps({'id': r['id'], 'prompt': r['prompt'], 'max_new': max_new,
                    'seed': seed, 'mode': 'chat', 'temperature': 0.0},
                   ensure_ascii=False) + '\n'
        for r in reqs
    )
    proc = subprocess.run([BATCH_BIN, model], input=payload, capture_output=True,
                          text=True, cwd=WORKSPACE, timeout=3600)
    if proc.returncode != 0:
        raise RuntimeError(f'batch_gen 失败: {proc.stderr[-1000:]}')
    return {o['id']: o['text'] for l in proc.stdout.splitlines() if l.strip()
            for o in [json.loads(l)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='data/sft/verified_bridge/val.jsonl')
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-new', type=int, default=256)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reuse-gen', action='store_true')
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.dataset, encoding='utf-8') if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    reqs = [{'id': f'val#{i}', 'prompt': r['instruction']} for i, r in enumerate(rows)]
    cache = args.out + '.gen.json'
    t0 = time.time()
    if args.reuse_gen and os.path.exists(cache):
        texts = json.load(open(cache, encoding='utf-8'))['texts']
    else:
        texts = batch_chat(args.model, reqs, args.max_new, 42)
        with open(cache, 'w', encoding='utf-8') as f:
            json.dump({'texts': texts, 'model': args.model}, f, ensure_ascii=False)

    passed, reasons = 0, {}
    for i, r in enumerate(rows):
        code = extract_code(texts.get(f'val#{i}', ''))
        ok, reason = compile_check(code)
        if ok:
            passed += 1
        reasons[reason if not ok else 'ok'] = reasons.get(reason if not ok else 'ok', 0) + 1
    res = {
        'model': args.model, 'dataset': args.dataset, 'n': len(rows),
        'passed': passed, 'compile_pass_rate': round(passed / len(rows), 4) if rows else 0,
        'reasons': dict(sorted(reasons.items(), key=lambda x: -x[1])[:10]),
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f'[eval] {args.model}: compile pass = {passed}/{len(rows)} '
          f'({res["compile_pass_rate"]:.1%})', file=sys.stderr)
    print('[eval] reasons:', res['reasons'], file=sys.stderr)


if __name__ == '__main__':
    main()
