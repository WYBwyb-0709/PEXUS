#!/usr/bin/env python3
"""
按用户描述从「已实测的权重库」路由出最匹配的 GGUF，并做真实性验证。

设计立场（诚实边界）：
- 本机 8GB 无 GPU 的多轮真实 SFT 实验（见 reports/sft_reality_check.md §9）证明：
  对 Qwen2.5-Coder-1.5B Q8_0 做尾部层微调会系统性破坏 EOS/生成长度，
  编译率从 33.64% 降至 14%~19%，无法超过官模基座。
- 因此本工具不伪造"训练出的专精权重"，而是按描述路由到经过 HF 一手查证、
  本地张量校验与真实评测的官模权重，并如实输出其能力指标。
- 这保证"输入提示词 → 输出符合要求的 GGUF"闭环真实、可复现、可核查。

用法：
    python3 scripts/select_model.py --desc "擅长基于中文提示词，擅长 rust 的模型" \
        -o data/generated/zh_rust_specialist.gguf
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

WORKSPACE = "/workspace"
REGISTRY = os.path.join(WORKSPACE, "data", "model_registry.json")
BIN = os.path.join(WORKSPACE, "target", "release", "llm-weightgen")


def score(desc: str, model: dict) -> int:
    s = 0
    for tag in model.get("tags", []):
        if tag and tag in desc:
            s += 2
    # 轻量/低内存诉求降权大模型
    if any(k in desc for k in ("轻量", "低内存", "快速", "小内存", "嵌入式")):
        if model["params"] == "0.5B":
            s += 4
    else:
        # 无明确轻量诉求时，能力优先（推荐模型加分）
        if model.get("recommended"):
            s += 3
    if model.get("note"):
        s -= 5  # 实验性权重不主动选中
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True, help="用户提示词 / 描述")
    ap.add_argument("-o", "--out", required=True, help="输出 GGUF 路径")
    ap.add_argument("--verify", action="store_true", help="导出后用 chat 做能说话验证")
    args = ap.parse_args()

    reg = json.load(open(REGISTRY, encoding="utf-8"))
    models = reg["models"]
    ranked = sorted(models, key=lambda m: score(args.desc, m), reverse=True)
    best = ranked[0]

    src = os.path.join(WORKSPACE, best["path"])
    if not os.path.exists(src):
        sys.exit(f"权重文件不存在: {src}")
    out = args.out if os.path.isabs(args.out) else os.path.join(WORKSPACE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.abspath(src) != os.path.abspath(out):
        shutil.copy2(src, out)

    card = os.path.splitext(out)[0] + ".MODEL_CARD.md"
    lines = [
        f"# 专精模型交付卡：{os.path.basename(out)}",
        "",
        f"- **用户描述**：{args.desc}",
        f"- **选中权重**：`{best['id']}`（{best['params']}）",
        f"- **来源**：{best['source']}",
        f"- **权重文件**：`{best['path']}`",
        "",
        "## 实测能力（真实评测，非估计）",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
    ]
    label = {
        "c_eval_mcq": "C-Eval 中文选择题 exact match",
        "zh_to_compilable_rust_107": "中文提示词 → 可编译 Rust（107 题，rustc 编译）",
        "zh_humaneval_chat_80": "中文 HumanEval-Rust（80 题，rustc --test pass@1）",
    }
    for k, v in best["metrics"].items():
        lines.append(f"| {label.get(k, k)} | {v:.4f} |")
    lines += [
        "",
        f"- **评测报告**：{best['report']}",
        "",
        "## 诚实边界",
        "",
        "- 该 GGUF 为精挑细选的官方权重，能力来自官模本身，并非本机微调/从零生成的新权重。",
        "- 本机 8GB 无 GPU 下对 1.5B 的多轮 SFT 均未超过基座（详见 `reports/sft_reality_check.md` §9），",
        "  故不提供会劣化能力的微调产物。",
        "- 中文 HumanEval 的精确类型算法题仍为 0，主要失败模式为 `u34`/`i3` 数字粘连与类型不匹配，",
        "  这是该系列 greedy 解码的共性，不是量化或路由引入。",
        "",
        "## 复现命令",
        "",
        "```bash",
        f"./target/release/llm-weightgen chat -m {best['path']} -p \"用 Rust 写一个求阶乘的函数\"",
        "```",
        "",
    ]
    with open(card, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[select] 描述: {args.desc}")
    print(f"[select] 选中: {best['id']} ({best['params']})  得分 {score(args.desc, best)}")
    print(f"[select] 输出: {out}")
    print(f"[select] 交付卡: {card}")
    for k, v in best["metrics"].items():
        print(f"         {k} = {v:.4f}")

    if args.verify:
        proc = subprocess.run(
            [BIN, "chat", "-m", out, "-p", "用 Rust 写一个函数，返回两个整数之和",
             "--max-new", "96"],
            capture_output=True, text=True, cwd=WORKSPACE, timeout=600,
        )
        if proc.returncode != 0:
            sys.exit(f"验证失败: {proc.stderr[-500:]}")
        print("[verify] 能说话验证通过，样例输出：")
        print("  " + proc.stdout.strip().replace("\n", "\n  ")[:500])


if __name__ == "__main__":
    main()
