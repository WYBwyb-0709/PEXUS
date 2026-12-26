# PEXUS 历史主线：TinyLM 与更大模型对比（诚实汇总）

> **2026-12-26 语料审计风险提示**：`scripts/corpus_audit.md` 核查发现，`make_focused_corpus.py`
> 曾仅以注释声称排除评测集而未实际过滤，其 `RUST_FILES` 含 107 题评测集 106/107 的任务体与答案，
> 故上表自研 v7 的 29/107（及 v6 25/107）**存在评测集泄漏风险、可能虚高，不应作为严格留出成绩引用**；
> 500 题独立集 59/500 未参与该脚本训练，相对更可信。现已补上真正排除逻辑。
> 唯一有据的严格零重叠训练语料是 `corpus_v2clean`。下表数字为历史记录原样引用，并附此风险标注。

## 对比表

| 模型 | 参数量 | 中文→可编译 Rust（107 题，严格 rustc） | 独立测试集（500 题） | C-Eval MCQ | 中文 HumanEval（chat, 80） | 数字来源 |
|---|---|---|---|---|---|---|
| 自研 TinyLM v7 端到端 `zh_rust_selfbuilt.gguf` | 4,196,608（4.2M，weight tying 后） | **29/107 = 27.10%** | **59/500 = 11.80%**（原 200 题 20/200、新增 300 题 39/300） | 报告未记录 | 报告未记录 | `README_LEGACY.md`；`reports/selfbuilt_report.md` §7.4、§8.3、§8.4 |
| Qwen2.5-Coder-1.5B-Instruct 官模基座 | 1.5B（BF16 1.54B） | **36/107 = 33.64%** | 报告未记录 | 0.47 | 0.000（0/80） | `README_LEGACY.md`；`reports/sft_reality_check.md` §8.6、§9.4；`reports/selfbuilt_report.md` §8.4；`reports/base_and_training_report.md` §1.1 |
| Qwen2.5-Coder-0.5B 基座 | 494M（0.5B） | 22/107 = 20.6% | 报告未记录 | 0.31 | 0.000（0/80） | `README_LEGACY.md`；`reports/sft_reality_check.md` §8.3、§8.6；`reports/base_and_training_report.md` §1.1 |
| 0.5B + SFT（编译验证数据，200 步） | 494M | 22/107 = 20.6%（反量化 F32：20/107 = 18.7%） | 报告未记录 | 报告未记录 | 0.000（0/80） | `reports/sft_reality_check.md` §8.3、§8.6 |
| SmolLM2-135M-Instruct（早期基座） | 134.5M（135M） | 报告未记录 | 报告未记录 | 0.00 | 报告未记录 | `README_LEGACY.md`；`reports/sft_reality_check.md` §3；`reports/base_and_training_report.md` §1.1 |

注：`reports/eval_setup_report.md` §5 另记有 SmolLM2-135M Q8_0 在 HumanEval-Rust 前 10 题 `pass@1 = 0.0000`、C-Eval 子集前 10 题 `accuracy = 0.0000`（`--limit 10` 冒烟，非上表 107 题口径）。`reports/rust_data_report.md` 记录的是 Rust SFT 语料构成（5,056 条），不含模型评测分数。

## 诚实结论

自研 4.2M 端到端模型由 v4 基座 1/107 经 v5 13/107、v6 单基座 17/107、v6 端到端 25/107 提升至 v7 的 29/107（27.10%），高于 0.5B 官模 22/107，但**仍落后 1.5B 官模 36/107（33.64%）7 题，尚未打败更大模型**（`README_LEGACY.md`；`selfbuilt_report.md` §8.4）。根本制约有三：容量仅 4.2M，按 Chinchilla 规模律需约 84M tokens 才能充分训练；训练窗口仅 256（推理已放宽到 ctx=1024）；8GB 无 GPU 纯 CPU 环境，4.2M 约 1500 tok/s、扩到 10M 反降至约 600 tok/s，只能把预算用于扩大 token 曝光而非扩参数（`selfbuilt_report.md` §5、§6）。

**口径必须分清**：29/107 与 59/500 只表示输出通过 `rustc` 严格编译，不等于逻辑正确或能正常讲话。报告明确记载其输出以结构化 Rust 函数骨架为主、多数样本逻辑不正确，尚未达到「能正常讲话／按中文指令稳定写出逻辑正确代码」；500 题独立集 11.80% 比主集 27.10% 更接近真实泛化水平，不把结构片段包装成已达成（`selfbuilt_report.md` §7.5、§8.3、§8.4；`README_LEGACY.md`）。
