# PEXUS SFT 语料零重叠与可复现性核查

## 评测集结构
`verified_bridge/val.jsonl` 107 条、`heldout_open_rust_500.jsonl` 500 条，字段均为 `instruction/input/output`（各 100% 齐备）。规范化=小写+空白折叠，MD5 哈希。

## 语料来源与去污核查表

| 脚本 | 来源/许可 | 排除逻辑 | 实测命中（规范化） |
|---|---|---|---|
| `make_focused_corpus.py` | bridge4、zh/train、rust_verified、rust/train；社区教程/官方书 MIT、Apache-2.0、Unlicense、CC BY-SA 等 | **无**，仅注释声明排除、不读 val | val 答案 106/107、任务体 106/107；h500 答案 19/500 |
| `make_focused_corpus_v2.py` | 上列 bridge4 + Magicoder(MIT，自验 1453/3909=37.2%) + Haiku(CC-BY-4.0，15302/15355=99.7%) | **有**：instruction/output/任务体精确+子串，`--exclude-heldout` | 记载 `corpus_v2clean` 复验 0/107 |
| `make_focused_enhanced.py` | fc.BRIDGE_FILES + Haiku 清洗短子集 | **仅增强池有**：val107+heldout200 三重排除；基础样本沿用 fc | 基础 bridge4 答案命中 106/107 |
| `make_focused_corpus_aug.py` | fc.BRIDGE_FILES + `verified_bridge_aug.jsonl`(2227) | **无**；增强源由 `augment_bridge.py` 排除 val107+h500500 并 rustc 自验（实测 0 命中） | 拼接后无二次校验 |

## 数据来源与自验
一手查证并自验两份公开 Rust 指令集：Magicoder-OSS-Instruct-Rust-cleaned-3.9K（上游 MIT，卡片称 3909 条全通过，本沙箱严格自验仅 1453 条通过、2455 编译失败、1 条过短，故只留 1453 条）；claude-haiku-5.5-Rust-Distill（CC-BY-4.0，25726 条，筛选后 15355 条候选，自验 15302 条通过即 99.7%）。基础开源语料含 `sunface/rust-course`、`rust-lang-cn/book-cn`、`rust-lang/book`、rust-by-example、tokio、ripgrep、clap、serde 及维基中文分片，许可以 MIT/Apache-2.0/Unlicense/CC BY-SA 为主。原始 16755 条新增数据中曾有 30/107 任务体、29/107 答案精确命中评测集，v2 据此加了归一化排除。

## 可复现性
各脚本 `seed=2026`、Python `random` 固定，enhanced/aug 用独立 rng 保证受控对照；`eval_selfbuilt.py` 严格口径 `rustc --edition 2021 --crate-type lib --emit=metadata -o c.rmeta c.rs`（15s 超时），生成 `temperature=0.0/top-k=0/repeat-penalty=1.0/max-new=128`，与 provenance 自验口径一致。

## 隐患
1. `make_focused_corpus.py`、`make_focused_corpus_aug.py` **缺少排除逻辑**；前者 `RUST_FILES` 含 107/107 val 任务体与答案，而 `run_selfbuilt_v7.sh:35` 仍调用它，27.10% 成绩可能虚高。
2. 三个脚本均未按 `heldout_open_rust_500.jsonl` 去污（enhanced 仅排除 200 题版）；Haiku 源对其命中 481/500。
3. 「零重叠」仅对 `corpus_v2clean` 有据，其余语料仅 instruction 哈希命中 0，答案/任务体非零。
