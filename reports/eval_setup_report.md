# 评测集与评测脚本搭建说明

> 目标：为「小模型在领域内打败更大模型」提供**可信、可复现**的评测基线。
> 全部数字均来自真实调用 `llm-weightgen` 的输出，无编造。
> 搭建日期：2026-12-21。所有下载均经 `hf-mirror.com` 镜像加速。

---

## 1. 下载了哪些评测集

### 1.1 Rust 代码能力

| 项目 | 内容 |
|---|---|
| 数据集 | **HumanEval-Rust**（`diversoailab/humaneval-rust`） |
| 来源 | `https://hf-mirror.com/datasets/diversoailab/humaneval-rust`（commit `886206a`） |
| 许可证 | **MIT** |
| 规模 | **164 道**函数级代码生成题，每题含 docstring、函数签名、参考解、单元测试 |
| 原始文件 | `data/eval/humaneval_rust_raw.jsonl`（HF 原样，265 KB） |
| 评测用文件 | `data/eval/rust_humaneval.jsonl`（重排字段：`prompt` / `declaration` / `test` / `canonical_solution` / `entry_point`） |

说明：未采用 `evalplus/humaneval-rust`（HF 上该路径 404）。MultiPL-E 与 MBPP 已通过 HF API 检索确认存在（`nuprl/MultiPL-E`、`google-research-datasets/mbpp` 等），但本次先以 HumanEval-Rust 单集建立可信管线；如需扩充，脚本可直接吃同格式 JSONL。

### 1.2 中文能力

| 项目 | 内容 |
|---|---|
| 数据集 | **C-Eval** 验证集（`ceval/ceval-exam`） |
| 来源 | `https://hf-mirror.com/datasets/ceval/ceval-exam` |
| 许可证 | **CC BY-NC-SA 4.0**（**仅限非商业用途**，微调模型若用于商业需换许可数据集，如 CMMLU/SuperCLUE） |
| 规模 | 取 **8 个学科 / 176 题**：`college_programming`、`computer_architecture`、`computer_network`、`operating_system`、`discrete_mathematics`、`chinese_language_and_literature`、`high_school_chinese`、`logic` |
| 原始文件 | `data/eval/ceval_<subject>_val.parquet` × 8（HF 现以 parquet 分发） |
| 评测用文件 | `data/eval/ceval_subset_val.jsonl`（字段：`prompt` / `expected` / `subject` / `choices`） |

每题被改写为「只回答 A/B/C/D」的单选题 prompt，便于精确匹配。

---

## 2. 评测脚本用法

脚本：`/workspace/scripts/eval_model.py`（已 `chmod +x`）。它固定用如下命令调用模型：

```bash
cd /workspace && ./target/release/llm-weightgen complete \
    -m <GGUF> -p "<PROMPT>" --max-new <N> --seed <S>
```

二进制缺失时会自动执行 `cargo build --release -p llm-weightgen`。

### 常用命令

```bash
# 全量评测（默认模型 data/smollm2-135m-q8.gguf）
cd /workspace
python3 scripts/eval_model.py \
  --dataset data/eval/rust_humaneval.jsonl data/eval/ceval_subset_val.jsonl \
  --model-arg data/smollm2-135m-q8.gguf \
  --out reports/eval_smollm2-135m-q8.json

# 对比另一个 GGUF（例如微调产物）
python3 scripts/eval_model.py \
  --dataset data/eval/rust_humaneval.jsonl data/eval/ceval_subset_val.jsonl \
  --model-arg data/exported-model.gguf \
  --out reports/eval_exported-model.json

# 快速冒烟（各取前 10 条）
python3 scripts/eval_model.py \
  --dataset data/eval/rust_humaneval.jsonl data/eval/ceval_subset_val.jsonl \
  --limit 10 --workers 2 --out reports/eval_smoke.json

# 不调用模型，验证评测管线本身（用参考解）
python3 scripts/eval_model.py \
  --dataset data/eval/rust_humaneval.jsonl --validate-references \
  --out reports/eval_reference_validation.json
```

### 关键参数

| 参数 | 含义 |
|---|---|
| `--dataset` | 一个或多个 JSONL 评测集 |
| `--model-arg` | 传给 `-m` 的 GGUF 路径；省略则用 CLI 默认模型 |
| `--max-new-rust` / `--max-new-mcq` | 分类型生成长度（默认 128 / 4）；`--max-new` 可同时覆盖 |
| `--limit N` | 每集只评前 N 条 |
| `-k` | 每 prompt 采样次数（**注意见 §4 的贪心解码限制**） |
| `--workers` | 并发 CLI 进程数；本机仅 5 核，建议 2 |
| `--no-compile` | 禁用 rustc，改用启发式 |
| `--validate-references` | 用参考解代替模型输出，验证管线 |
| `--out` | 输出 JSON（默认 `reports/eval_<模型名>.json`） |

输出 JSON 同时包含结构化逐题明细、`summary` 可读摘要，并在终端打印摘要。

---

## 3. 评测口径

### 3.1 Rust（权威口径：真实编译 + 运行）

1. 模型看到 `docstring + fn 签名`，生成函数体。
2. 去掉生成文本中的 Markdown 代码围栏和模型自带的 `#[cfg(test)]`（测试由评测器提供）。
3. 用 `rustc --edition 2021 --test` 编译「声明 + 生成补全 + 官方 test」，运行测试二进制；**全部测试通过才算 pass**。
4. 编译前会剔除 `use rand/regex/md5` 三行（HF 翻译版把这几行无差别塞进每题声明，本机无这些 crate）。

**管线自检**：用参考解跑同一套编译流程，**155/164（94.5%）可真实编译并通过测试**；另 9 题（`Rust/11,32,38,50,53,91,118,119,162`）因参考解自身在 Rust 1.99 下类型不匹配（`E0308`）而失败。这 9 题属于数据集翻译质量问题，报告时会显式标注，不把它们算作模型失败。

### 3.2 Rust（兜底口径：启发式）

仅在无 `rustc` 或显式 `--no-compile` 时使用：要求补全非空、大括号不过量闭合、且与参考解的词法 token 覆盖率 ≥ 0.5。这是**弱启发式，绝不是编译通过的替代**，报告中作为 `heuristic_diag` 单独列出。

### 3.3 中文选择题

从生成文本里正则抽取 `A/B/C/D`，与 `expected` 精确匹配算对；另报多数投票准确率。

---

## 4. 口径局限（诚实说明）

1. **贪心解码使 pass@k 失真**：`llm-weightgen complete` 固定 `temperature=0`，`--seed` 对输出无影响，因此 `-k>1` 的多次采样产生完全相同的文本，`pass@k` 会退化为 `pass@1`，**不能当作真实 pass@k 估计**。要真正做 pass@k，需要推理 CLI 支持温度采样后再重跑（当前脚本已在输出 `meta.decoding_note` 中标注）。
2. **启发式 ≠ 真编译**：只有在 `rustc` 可用且走编译路径时，`pass@1` 才是「编译并跑通官方测试」的硬指标；启发式列只作诊断。
3. **基准覆盖有限**：HumanEval-Rust 只测函数级算法题，不等于真实工程能力；C-Eval 子集只有 176 题，抽样误差较大。
4. **9 道参考解无法编译**：数据集翻译缺陷（类型不匹配），已识别，影响 Rust 有效样本上限为 155。
5. **CPU 推理性能瓶颈**：该 CLI 的 KV cache 用 `Tensor::cat` 增量拼接，中文经 byte-level BPE 后 prompt 很长（约 600–900 token），单条解码可达数十秒；本机仅 5 核，并发还会争用。因此本次实跑采用**小子集 + 短生成长度**以在合理时间内验证管线，**全量评测预计需数小时**，建议在更强 CPU 上离线跑全量。
6. **基线模型能力弱**：SmolLM2-135M 仅 1.35 亿参数，代码与中文能力有限，低分是预期结果；本评测的价值在于给出可比较的、非编造的基线，而非绝对高分。
7. **许可证约束**：C-Eval 为 CC BY-NC-SA 4.0（非商业）；商业用途请改换 CMMLU / SuperCLUE 等许可更宽松的数据集。

---

## 5. 本次实跑结果

**命令**（真实执行，非模拟）：

```bash
cd /workspace
python3 scripts/eval_model.py \
  --dataset data/eval/rust_humaneval.jsonl data/eval/ceval_subset_val.jsonl \
  --model-arg data/smollm2-135m-q8.gguf \
  --limit 10 --max-new-rust 128 --max-new-mcq 4 --workers 2 --timeout 400 \
  --out reports/eval_smollm2-135m-q8.json
```

**摘要**（基线模型 SmolLM2-135M-Instruct Q8_0，贪心解码，k=1）：

| 评测集 | 样本数 | 指标 | 结果 | 耗时 |
|---|---|---|---|---|
| HumanEval-Rust | 10（全量共 164） | `pass@1`（rustc 编译并跑通官方测试） | **0.0000** | 984.4 s |
| C-Eval 子集 | 10（子集共 176） | `accuracy`（A/B/C/D 精确匹配） | **0.0000** | 782.1 s |

- Rust 10 条全部 `compile_error`；启发式诊断同为 0.0000。
- 中文 10 条模型输出为换行/感叹号等乱码，未抽出任何 A/B/C/D，故 0 分。
- 管线自检（`eval_reference_validation.json`）：参考解 **155/164 = 0.9451** 编译并通过测试，证明评测管线可用、0 分来自模型本身而非脚本故障。

**这是一个真实但很弱的基线**：135M 模型在代码生成与中文选择题上均得 0 分，符合其规模预期。它给出的是可复现、可比较的下界——后续微调模型只要在同一命令下超过 0，即为可验证的提升。

产物：
- 结构化逐题结果：`reports/eval_smollm2-135m-q8.json`
- 运行日志：`reports/eval_run.log`
- 管线自检：`reports/eval_reference_validation.json`
- 冒烟测试（早期超时版本，仅供排查）：`reports/eval_smoketest.json`
