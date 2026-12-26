# Rust 领域 SFT 数据查证与处理报告

- 调研/执行时间：2026-12-21
- 负责范围：仅 Rust 代码指令数据（中文对话、评测集由其他成员负责）
- 最终产物：`/workspace/data/sft/rust/train.jsonl`
- 最终规模：**5056 条**，**9,796,024 字节（约 9.3 MiB）**

---

## 1. 调研方法与一手数据

### 1.1 方法

1. 通过 HuggingFace **官方 API** `https://huggingface.co/api/datasets/{id}` 拉取每个候选的 `downloads`、`likes`、`cardData.license`、`gated`、`lastModified`（一手数据，非博客转述）。原始快照保存在 `data/sft/rust/_raw/hf_api_snapshot.json`。
2. 用 `https://datasets-server.huggingface.co/statistics` 查询 `lang` 列取值分布，确认真实含 Rust 的数量（一手数据）。
3. 用 GitHub API 查关联仓库 star 数做第三方交叉验证（ICML'24 / 开源社区口碑）。
4. 只下载通过查证、许可证宽松、且确实含 Rust 的数据集；全程未依赖单一博客推荐。

> 说明：候选 `HuggingFaceH4/CodeAlpaca` 的 HF API 返回 **HTTP 401**（非公开/需授权），无法作为来源。

### 1.2 HF API 一手数据（截至 2026-12-21）

| 数据集 | downloads | likes | 许可证 | gated | 是否选用 |
|---|---:|---:|---|---|---|
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | 54,650 | 180 | MIT | 否 | **选用（主源）** |
| `m-a-p/CodeFeedback-Filtered-Instruction` | 33,193 | 217 | Apache-2.0 | 否 | **选用** |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | 24,787 | 194 | Apache-2.0 | 否 | **选用** |
| `TokenBender/code_instructions_122k_alpaca_style` | 3,533 | 81 | Apache-2.0 | 否 | **选用** |
| `glaiveai/glaive-code-assistant` | 790 | 108 | Apache-2.0 | 否 | **选用** |
| `theblackcat102/evol-codealpaca-v1` | 7,354 | 187 | Apache-2.0 | 否 | 已下载，0 条新增（与 Magicoder-Evol 完全重复） |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | 46,812 | 110 | ODC-BY | 否 | 已下载，0 条 Rust（全为 Python 解答） |
| `sahil2801/CodeAlpaca-20k` | 18,227 | 242 | CC-BY-4.0 | 否 | 未选（以 Python 为主，Rust 极少） |
| `codeparrot/apps` | 42,257 | 213 | MIT | 否 | 未选（Script API 不可用，竞赛题格式） |
| `deepmind/code_contests` | 110,574 | 241 | CC-BY-4.0 | 否 | 未选（>1GB parquet，读取超限） |
| `google-research-datasets/mbpp` | 502,186 | 255 | CC-BY-4.0 | 否 | 未选（Python-only，无 Rust） |
| `bigcode/the-stack` | 10,587 | 1,111 | Other | auto | 未选（Raw code 非指令格式，且需授权） |
| `HuggingFaceH4/CodeAlpaca` | API 401 | — | — | — | 无法访问 |

### 1.3 一手语言分布（datasets-server `/statistics`）

- `Magicoder-OSS-Instruct-75K` 共 75,197 行，`lang` 分布中 **rust = 4,695**（python 38,284 / cpp 4,699 / rust 4,695 / typescript 4,700 等）。
- `CodeFeedback-Filtered-Instruction` 共 156,526 行，`lang` 分布中 **rust = 2,226**、rs = 1。

### 1.4 第三方口碑交叉验证

- `ise-uiuc/Magicoder` GitHub **2,095 stars**，论文 **ICML 2024**（"Magicoder: Empowering Code Generation with OSS-Instruct"）。
- `OpenCodeInterpreter/OpenCodeInterpreter`（CodeFeedback 来源）GitHub **1,787 stars**，论文 arXiv:2402.14658。
- 排除"高 downloads 但无指令格式"的原始代码库（the-stack）和"Python-only"的 MBPP/HumanEval 类数据集。

---

## 2. 选择理由

1. **Magicoder-OSS-Instruct-75K**：下载量最高的代码指令集（54,650），MIT 许可；字段含显式 `lang` 标签，`problem`/`solution` 天然对应 instruction/output；数据从真实 GitHub 种子片段经 GPT-3.5 生成并做了 decontamination，质量与多样性好。
2. **CodeFeedback-Filtered-Instruction**：33,193 下载、217 likes、Apache-2.0；由 Qwen-72B 按复杂度 4–5 筛过的 156k 高质量单轮代码指令，`lang` 含 rust。与 Magicoder 有约 87% 的 Rust 指令重叠，但保留了部分不同/更优解答，去重后贡献 236 条。
3. **Magicoder-Evol-Instruct-110K**：同一团队的 Evol 版本，24,787 下载、Apache-2.0；无语言标签，按内容特征筛出 408 条 Rust 指令。
4. **TokenBender/code_instructions_122k**：alpaca 原生格式，带独立 `input` 字段，贡献 374 条 Rust。
5. **glaiveai/glaive-code-assistant**：虽下载量较低（790），但 108 likes、Apache-2.0，作为多样性补充贡献 306 条 Rust。

---

## 3. 数据处理流程

1. **下载**：使用 `hf-mirror.com` 镜像 + HF parquet 转换分支（`refs/convert/parquet`），自建 16 连接并行 range 下载器（`_raw/parallel_download.py`），共下载约 800MB parquet（Magicoder 88MB、CodeFeedback 166MB、Evol 130MB、self-oss 90MB、evol-alpaca 129MB、TokenBender 69MB、glaive 99MB）。
2. **过滤**：
   - 有 `lang` 标签的数据集按 `lang ∈ {rust, rs}` 过滤。
   - 无标签的数据集按内容特征过滤：必须出现真实 Rust 语法签名（`fn name(`、`impl`、`struct Name {`、`enum`、`trait`、`macro_rules!` 等），且 Rust token 命中 ≥ 2、代码行密度达标，并要求指令中明确出现 "rust"，避免自然语言中的 "let"/"use" 造成误判。
   - 关键发现：Magicoder 的 `lang` 是**种子片段语言**，并非解答语言——大量 `lang=rust` 行的 solution 实为 Python/JS。因此对所有样本都额外做了 Rust 语法校验，剔除了 614 条非 Rust 解答。
3. **清洗**：
   - 从 markdown 中抽取 ` ```rust ` 代码块（优先最长者），output 只保留**纯 Rust 代码**，去掉解释性文字。
   - 剔除空壳/占位实现（`unimplemented!()`、`todo!()`、`// Implementation here` 等）与非 Rust 语言代码。
   - 长度约束：instruction ≥ 15 字符，40 ≤ output ≤ 30,000 字符。
   - 按「指令 + input + 代码」归一化哈希去重；同一指令最多保留 3 个不同解答。
4. **统一格式**：`{"instruction": "...", "input": "...", "output": "..."}`，output 为 Rust 代码，逐行写入 JSONL。
5. **清理**：原始 parquet 已删除，`data/sft/rust/` 目录最终仅 **9.4 MiB**，远低于 200MB 要求。

处理脚本：`/workspace/data/sft/rust/convert.py`；统计：`_raw/convert_stats.json`。

---

## 4. 最终统计

| 来源 | Rust 样本数 |
|---|---:|
| Magicoder-OSS-Instruct-75K (lang=rust) | 3,732 |
| CodeFeedback-Filtered-Instruction (lang=rust/rs) | 236 |
| Magicoder-Evol-Instruct-110K (内容过滤) | 408 |
| TokenBender/code_instructions_122k (内容过滤) | 374 |
| glaiveai/glaive-code-assistant (内容过滤) | 306 |
| **合计** | **5,056** |

- 输出字节数：**9,796,024**
- 唯一输出：4,958 / 5,056；唯一指令：5,048 / 5,056（重复为同一题的不同解答，上限 3）
- output 长度：min 41 / median 690 / max 5,493 字符
- 占位符输出：0 条；格式错误：0 条；字段集合全部严格为 `{instruction, input, output}`

---

## 5. 真实样本示例（均来自最终 train.jsonl）

**示例 1（Magicoder-OSS，idx 0）**

- instruction: *You are tasked with implementing a function to determine whether a given unsigned 16-bit number represents a negative number or not...*
- output:
```rust
pub const fn is_negative(x: u16, bit_count: u16) -> bool {
    // Calculate the mask for the sign bit based on the bit count
    let sign_bit_mask = 1 << (bit_count - 1);

    // Perform a bitwise AND operation to check the sign bit
    x & sign_bit_mask != 0
}
```

**示例 2（Magicoder-OSS，idx 8）**

- instruction: *You are tasked with implementing a custom debug formatter for a transaction type in a blockchain application...*
- output:
```rust
use std::fmt;

impl fmt::Debug for TxManual {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entry(&"type", &"manual")
            .entry(&"hash", &hex::encode(&self.body.hash()))
            .entry(&"body", &self.body)
            .entry(&"sign", &self.signature)
            .finish()
    }
}
```

**示例 3（Magicoder-OSS，idx 9）**

- instruction: *You are tasked with implementing a custom error handling mechanism in a Rust program...*
- output:
```rust
struct Error {
    msg: &str,
}

fn create_error(error_msg: &str) -> Error {
    Error { msg: error_msg }
}

fn main() {
    let custom_error = create_error("File not found");
    println!("Custom Error: Error {{msg: \"{}\"}}", custom_error.msg);
}
```

---

## 6. 质量评估

**优点**
- 全部样本来自真实公开数据集，无编造；来源、许可证、下载量均已一手查证。
- 显式语言标签 + 内容语法双重校验，杜绝了把 Python/JS 当 Rust 的脏数据。
- output 为纯 Rust 代码（已剥离解释文本），适合直接做 SFT 的 `response` 目标。
- 任务类型覆盖：函数实现、trait/impl、错误处理、泛型、宏、外部 crate 使用、文件/网络/并发等，领域面较广。

**局限 / 注意事项**
- Magicoder / CodeFeedback / Evol 系列的 README 均声明部分数据由 OpenAI 模型生成，商用时需注意 OpenAI 使用政策；许可证方面 Magicoder 为 MIT、其余为 Apache-2.0。
- 约 4%（216 条）样本的代码中含 `// ... here` 类描述性注释，个别为半骨架实现；已过滤明显的 `unimplemented!/todo!` 空壳，但无法完全消除。
- 样本以英文指令为主，与"中文对话"任务无关（按分工不涉及）。
- competitive-programming 类数据集（apps、code_contests）因 API 不可用/体量过大未纳入。

---

## 7. 遇到的问题与处理

1. `HuggingFaceH4/CodeAlpaca` API 返回 401 → 排除。
2. HF 单连接 mirror 下载仅 ~360 KB/s → 自写 16 连接并行 range 下载器，提升到 ~1–3 MB/s，全部数据约 5 分钟下完。
3. datasets-server `/filter` 接口的 `where` 参数持续报 "invalid symbols" → 改为直接下载 parquet 本地过滤。
4. `Magicoder` 的 `lang` 是种子语言而非解答语言 → 增加 Rust 语法签名正则复核，剔除 614 条非 Rust 解答。
5. 初版宽松检测把一段 Asymptote 数学题散文误判为 Rust（命中 "let"/"use"）→ 改为强制 Rust 语法签名 + 代码行密度。
6. CodeFeedback 与 Magicoder 的 Rust 指令 87% 重叠、evol-alpaca 与 Magicoder-Evol 100% 重叠 → 严格去重，避免重复训练。
7. 单纯 Magicoder + CodeFeedback 仅 3,968 条（低于 5,000 目标）→ 追加 Evol、TokenBender、glaive 三个来源，最终 5,056 条达标。

---

## 8. 复现

```bash
# 1) 下载（脚本内含 URL 与并行分块逻辑）
python3 /workspace/data/sft/rust/_raw/parallel_download.py
# 2) 转换 + 过滤 + 去重
python3 /workspace/data/sft/rust/convert.py
# 产物
/workspace/data/sft/rust/train.jsonl
```
