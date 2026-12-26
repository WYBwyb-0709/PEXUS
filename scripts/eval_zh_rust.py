#!/usr/bin/env python3
"""
中文提示词 → Rust 函数 评测（chat 模式，与 SFT 训练口径一致）。

生成：batch_gen 以 mode=chat 一次加载模型处理全部中文 user 消息。
判定：从回复中提取目标函数体，拼到 declaration + test，rustc --test 编译并运行。
      不编造结果；编译/运行失败按 pass=0 计。
"""
import argparse, json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_model as E

WORKSPACE = '/workspace'
BATCH_BIN = os.path.join(WORKSPACE, 'target', 'release', 'examples', 'batch_gen')


def extract_body(text: str, entry_point: str) -> str | None:
    """从模型回复中定位 `fn <entry_point>` 并括号平衡提取函数体（不含最外层 {}）。"""
    m = re.search(r'\bfn\s+' + re.escape(entry_point) + r'\s*\(', text)
    if not m:
        return None
    i = text.find('{', m.end())
    if i < 0:
        return None
    depth, start = 0, i + 1
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None


def batch_chat(model, reqs, max_new, seed):
    payload = ''.join(
        json.dumps({'id': r['id'], 'prompt': r['prompt'], 'max_new': max_new,
                    'seed': seed, 'mode': 'chat', 'temperature': 0.0},
                   ensure_ascii=False) + '\n'
        for r in reqs
    )
    proc = subprocess.run(
        [BATCH_BIN, model], input=payload, capture_output=True, text=True,
        cwd=WORKSPACE, timeout=3600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'batch_gen 失败: {proc.stderr[-1000:]}')
    out = {}
    for line in proc.stdout.splitlines():
        if line.strip():
            o = json.loads(line)
            out[o['id']] = o['text']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='data/eval/zh_rust_humaneval.jsonl')
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-new', type=int, default=256)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--compile-timeout', type=int, default=25)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reuse-gen', action='store_true')
    ap.add_argument('--cache-from', default='')
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.dataset, encoding='utf-8') if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    reqs = [{'id': f'zh_rust#{i}', 'prompt': r['zh_prompt']} for i, r in enumerate(rows)]

    cache = args.cache_from or (args.out + '.gen.json')
    t0 = time.time()
    if args.reuse_gen and os.path.exists(cache):
        texts = json.load(open(cache, encoding='utf-8'))['texts']
        print(f'[gen] 复用缓存 {cache}: {len(texts)} 条', file=sys.stderr)
    else:
        print(f'[gen] chat 批量生成 {len(reqs)} 条, max_new={args.max_new}', file=sys.stderr)
        texts = batch_chat(args.model, reqs, args.max_new, args.seed)
        with open(args.out + '.gen.json', 'w', encoding='utf-8') as f:
            json.dump({'texts': texts, 'model': args.model, 'dataset': args.dataset},
                      f, ensure_ascii=False)
        print(f'[gen] 完成 {time.time()-t0:.1f}s', file=sys.stderr)

    passed, reasons = 0, {}
    details = []
    for i, r in enumerate(rows):
        rid = f'zh_rust#{i}'
        raw = texts.get(rid, '')
        body = extract_body(raw, r['entry_point'])
        if body is None:
            reasons['no_function'] = reasons.get('no_function', 0) + 1
            details.append({'id': rid, 'ok': False, 'reason': 'no_function', 'raw': raw[:300]})
            continue
        decl = E.EXT_CRATE_RE.sub('', r['declaration'])
        source = decl + '\n' + body + '\n' + r['test'] + '\n'
        ok, detail = E.compile_and_run(source, args.compile_timeout)
        key = 'pass' if ok else ('no_rustc' if ok is None else detail.splitlines()[0][:80] if detail else 'fail')
        reasons[key] = reasons.get(key, 0) + 1
        if ok:
            passed += 1
        details.append({'id': rid, 'ok': bool(ok), 'reason': key, 'raw': raw[:300]})

    res = {
        'model': args.model, 'dataset': args.dataset, 'mode': 'chat',
        'n': len(rows), 'passed': passed,
        'pass@1': round(passed / len(rows), 4) if rows else 0,
        'reasons': reasons, 'elapsed_s': round(time.time() - t0, 1),
        'details': details,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f'[eval] {args.model}: pass@1 = {res["pass@1"]:.4f} ({passed}/{len(rows)})', file=sys.stderr)
    print('[eval] 原因分布:', dict(sorted(reasons.items(), key=lambda x: -x[1])[:8]), file=sys.stderr)


if __name__ == '__main__':
    main()
