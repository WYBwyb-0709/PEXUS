# 新增 SFT 数据来源与一手核验记录（v7）

按用户「权重/语料要精挑细选，联网搜索不得相信一面之词，需多方查证，必要时自己测试」的要求，
本轮对两份公开 Rust 指令数据集做了**一手下载 + 评测同款 `rustc` 全量自验**，不采信数据集 card 的通过率声明。

## 自验口径（与评测完全一致）

```
rustc --edition 2021 --crate-type lib --emit=metadata -o c.rmeta c.rs
```

## 1. WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K

- 来源：https://huggingface.co/datasets/WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K
- 上游：`ise-uiuc/Magicoder-OSS-Instruct-75K`（论文 arXiv:2312.02120，MIT）
- 卡片声明：3,909 条 Rust 指令，经 `rustc --crate-type=lib` 语法校验「全部通过」
- **本沙箱自验结果**：`ok 1453 / compile_err 2455 / short 1` = **37.2%**
- 差异原因：卡片校验口径宽松（未强制 edition 2021 / 允许外部 crate / 仅语法级），
  与评测严格口径不一致。**只保留自验通过的 1,453 条**，落盘 `data/sft/magicoder_rust_verified.jsonl`。

## 2. Neppkun/claude-haiku-5.5-Rust-Distill

- 来源：https://huggingface.co/datasets/Neppkun/claude-haiku-5.5-Rust-Distill
- 许可：CC-BY-4.0；语言 en；25,726 条单轮 Rust 指令/回复
- 卡片声明：主代码块经 `clippy-driver --edition 2021 --crate-type lib -D warnings` 与
  `rustc --edition 2021 --test` 编译并运行自测通过，std-only；25,788 候选中 62 条失败被剔除
- 筛选：去除调试/审查/重构类提问（含 why won't / fix / review / explain 等），
  去除带代码片段的修改类提问，剥离 `#[cfg(test)]` / `#[test]` 测试块，
  保留 40–2400 字符、含 `fn` 定义、无 `fn main` 的函数生成样本：15,355 条候选
- **本沙箱自验结果**：`15,302 / 15,355 = 99.7%` 通过，与卡片一致，印证其质量扎实。
  落盘 `data/sft/haiku_rust_verified.jsonl`。

## 评测集零重叠核查（关键）

- 107 题评测集 `data/sft/verified_bridge/val.jsonl` 与上述公开数据同源，
  原始 16,755 条新增数据中有 **30/107 任务体精确命中、29/107 答案精确命中**（仅大小写/空白不同）。
- 修复 `scripts/make_focused_corpus_v2.py`：对 instruction / output / 模板任务体做
  **小写 + 空白折叠归一化**后精确与子串双重排除。
- 最终训练语料 `corpus_v2clean.tokens` 解码复验：**评测任务体命中 0/107、答案命中 0/107**。
- 另从新增数据留出 200 题 `data/sft/heldout_open_rust.jsonl` 作为独立测试集（不进训练），
  用于交叉验证泛化，避免只针对 107 题调参。

## 模板对齐

107/107 题评测 prompt 均为同一模板：

```
用 Rust 实现下面的功能：

{task}
只输出 Rust 代码，不要解释或 main 函数。
```

因此将两份英文任务 → Rust 代码数据统一套用该模板，使训练与评测分布一致。
