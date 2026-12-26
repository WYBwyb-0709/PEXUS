# 基座选型与纯 CPU 训练可行性调研报告

> 调研日期：2026-12-21  
> 调研范围：现成中文/Rust 专精小模型（≤1B）、candle 纯 CPU SFT/LoRA 可行性、免登录 coding agent、`推荐路线`。  
> 一手来源：Hugging Face Hub API、GitHub 官方仓库/README/源码、candle 源码树（tag `0.11.0`）、npm registry、OpenCode/aider 官方文档。所有下载/点赞数为 API 当日返回值（`downloads` 为近 30 天口径）。本报告不含任何编造数据；凡属推算之处均明确标注"估算/外推"。

---

## 0. 执行摘要（先看结论）

| 问题 | 结论 |
|---|---|
| 有没有可直接用的"中文+Rust 专精"≤1B 模型？ | **没有真正"中文+Rust 双专精"的成熟小模型。** 最接近的是 `Thox-ai/ThoxEdge-RustCoder-0.5B`（0.5B，基于 Qwen2.5-Coder-0.5B-Instruct，SFT 出 Rust 能力，但语言标签仅 `en`）。中文代码专精的 ≤1B 模型基本空白；中文代码 SFT 多集中在 7B/13B CodeLlama 衍生且下载量极低。 |
| 最佳基座是什么？ | **首选 `HuggingFaceTB/SmolLM2-135M-Instruct`**（已被本项目 candle 加载器验证）；若要"Rust 底子"更好，选 `Qwen/Qwen2.5-Coder-0.5B-Instruct`，代价是需给现有 `llama.rs` 增加 `qwen2.*` 元数据键兼容。 |
| candle 能训练吗？ | **能全量微调，不能开箱即用 LoRA/QLoRA。** candle-nn `0.11.1` 有完整 autograd（`Tensor::backward()`）与 `AdamW`；官方 `llama2-c/training.rs` 示例（15M，F32）已证明 CPU 全量训练可行。内置 LoRA 模块 **不存在**（源码树已核实），需第三方 `candle-lora`（178 stars）。Q8_0 量化权重是推理专用，`QMatMul` 不可反向传播，训练必须从非量化 f32/bf16 权重开始。 |
| 135M 全量 SFT 在 CPU 上多慢？ | **能跑，但慢。** 基于一手 CPU 基准外推：约 **5–20 tok/s**（6–16 核，F32 全量），单条 512-token 样本约 25–100 秒，1 万条样本约 3–12 天（估算，非精确基准）。135M LoRA 内存可从 ~2.7 GB 降到 ~1.1 GB，速度约快 1.3–2×。500M 全量 SFT 需 ~10 GB 内存、慢 2.5–4×，**本 CPU 预算下不现实**。 |
| OpenCode / aider 值得装吗？ | **工具本身值得装（开源、可免登录、对写 Rust 训练代码有实质帮助），但有个硬前提：必须给它配一个够强的模型。** 用本地 135M 模型驱动 coding agent 不现实；而配云端强模型通常需要登录/付费。纯"免登录 + 强模型"无法同时满足。 |

---

## 1. 现成基座调研（HF API 一手数据）

### 1.1 候选模型一手指标

| 模型 | 参数量 | 近30天下载 | 点赞 | 架构/备注 |
|---|---:|---:|---:|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 494M (BF16) | 3,578,877 | 796 | Qwen2 架构，通用中文+英文强，社区最大 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 134.5M (BF16) | 1,129,633 | 491 | **Llama 架构**，本项目已验证加载 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.10B (BF16) | 809,463 | 1,947 | Llama 架构，英文为主，>1B |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 361.8M (BF16) | 240,567 | 255 | Llama 架构 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.71B (BF16) | 218,967 | 782 | 超出 ≤1B 范围 |
| `microsoft/Phi-3-mini-4k-instruct` | 3.82B (BF16) | 289,350 | 1,483 | 3.8B，远超预算 |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.54B (BF16) | 150,826 | 167 | 代码专精但 >1B |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct` | 494M (BF16) | 54,329 | 93 | **代码专精、≤1B**，代码底子最好 |
| `deepseek-ai/deepseek-coder-1.3b-instruct` | ~1.3B | 37,711 | 199 | 代码专精但 >1B |
| `Thox-ai/ThoxEdge-RustCoder-0.5B` | 494M (BF16) | 1,290 | 1 | **唯一明显的 ≤1B Rust 专精 SFT**，基于 Qwen2.5-Coder-0.5B-Instruct，标签 `rust/code/sft/gguf`，但 `language: en` |

**现成 GGUF（可直接推理）一手数据：**

| GGUF 仓库 | 近30天下载 | 点赞 |
|---|---:|---:|
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF`（官方） | 923,372 | 174 |
| `bartowski/SmolLM2-135M-Instruct-GGUF` | 221,341 | 25 |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF`（官方） | 71,511 | 41 |
| `unsloth/SmolLM2-135M-Instruct-GGUF` | 54,620 | 29 |
| `mradermacher/ThoxEdge-RustCoder-0.5B-GGUF` | 2,717 | 0 |

### 1.2 关键发现

1. **中文 + 代码 + ≤1B 的组合基本空白。** HF 搜索 `chinese code` 返回的高相关结果几乎全是 7B/13B 的 CodeLlama 中文 SFT（`frankminors123/Chinese-CodeLlama-7B-*` 下载量仅几十到几百，口碑很低），没有可信的小模型。
2. **Rust 专精小模型极少。** 搜索 `rust code` 命中的多数是 12B/14B/25B 的 GGUF（`Strand-Rust-Coder-14B`、`Gemma-4-RUST-CODER-12B` 等）。唯一 ≤1B 的是 `ThoxEdge-RustCoder-0.5B`，但只有 1 个赞、下载量 1,290，**属于小众实验模型，质量未经验证**，且明确标注语言为英文。
3. **Qwen2.5-Coder-0.5B 的"代码底子"最好但热度远低于通用版**：54k vs 3.58M 下载（约 1/66），说明社区主力仍是通用 `Qwen2.5-0.5B-Instruct`。

### 1.3 架构兼容性（结合本项目代码）

本项目 `crates/llm-weightgen/src/llama.rs:33` 的 `Config::from_metadata` **只读 `llama.*` 前缀的元数据键**（`llama.block_count`、`llama.embedding_length` 等）。

- **SmolLM2 系列**：GGUF 元数据使用 `llama.*` 前缀（Llama 架构），**现有加载器零改动即可用**。这也是项目当前能说话的原因。
- **Qwen2.5 / Qwen2.5-Coder**：GGUF 元数据使用 `qwen2.*` 前缀。算子层面与 Llama 兼容（RMSNorm、RoPE、GQA、SwiGLU、tie word embeddings——这些 `llama.rs` 都已实现），**只需在 `from_metadata` 增加 `qwen2.*` 键的 fallback 读取**，属于小改动。代价：词表 151,936（SmolLM2 为 49,152），head 更大，softmax 略慢。
- **体积**：135M Q8_0 ≈ 145 MB（已实测）；0.5B Q8_0 ≈ 520–560 MB。两者 CPU 推理都可接受。

### 1.4 最佳基座结论

- **若目标是"最快拿到能说话的中文+Rust 专精模型"**：`SmolLM2-135M-Instruct`（已验证兼容、中文尚可、体积最小），做 LoRA SFT。
- **若目标是"Rust 代码底子更强、愿意改几行解析代码"**：`Qwen2.5-Coder-0.5B-Instruct`（代码专精、社区 GGUF 齐全、494M），做 LoRA SFT。
- **不建议把 `ThoxEdge-RustCoder-0.5B` 当基座**：它本身已是别人 SFT 过的窄域模型，再微调容易过拟合且质量无背书；可作为"参考基准/对照物"。
- **不建议 1B 以上**（TinyLlama/Phi-3/1.7B）：纯 CPU 训练与推理都超出预算。

---

## 2. CPU 训练方案调研（关键）

### 2.1 candle 能力核实（一手源码）

核实对象：`huggingface/candle` tag `0.11.0` 源码树（项目实际解析版本为 `candle-core`/`candle-nn` **0.11.1**，见 `Cargo.lock`），以及 README 指向的生态。

| 能力 | 结论 | 一手证据 |
|---|---|---|
| 梯度反向 | ✅ 完整支持 | `candle-core/src/backprop.rs:165` `pub fn backward(&self) -> Result<GradStore>` |
| AdamW | ✅ 支持 | `candle-nn/src/optim.rs:111` `pub struct AdamW`，`Optimizer::step(&GradStore)`；另有 SGD 等 |
| `backward_step` 便捷 API | ✅ 支持 | `candle-nn`: `opt.backward_step(&loss)` |
| 交叉熵 loss | ✅ | `candle_nn::loss::cross_entropy` |
| 全量微调示例 | ✅ 官方示例 | `candle-examples/examples/llama2-c/training.rs`：F32 + `VarMap` + `AdamW` + `backward_step`，`Config::tiny_15m()`（15M 模型） |
| **内置 LoRA** | ❌ **不存在** | tag `0.11.0` 与 `main` 全树（1,409 个文件）递归搜索 `lora` 无任何 `.rs` 文件；README 第 181–184 行指向第三方 `candle-lora` |
| **QLoRA / 量化权重训练** | ❌ 不存在 | `QMatMul` 由 `Q8_0` 量化张量构建，用于推理，无反向实现；量化模块 `candle-core/src/quantized/` 无训练路径 |
| 第三方 LoRA | ⚠️ 可用但有限 | `EricLBuehler/candle-lora`（MIT，178 stars，最后 push 2025-04-18）：支持 `Linear/Conv1d/Conv2d/Embedding` 转 LoRA，已转换 `llama/mistral/starcoder/...`；**适配器命名与 peft 不兼容**；基于非量化层 |

**结论**：candle 本身 = "PyTorch 风格的 autograd + AdamW"，**全量 SFT 可行**；**LoRA 需引入第三方 crate**；**QLoRA 在本栈不存在**。

### 2.2 已有成功案例（可复现的先例）

1. **candle 官方 `llama2-c/training.rs`**：15M Llama 模型，F32，CPU 上完整训练循环（数据 `candle-datasets::tinystories`，`AdamW::new(varmap.all_vars(), ...)`，`opt.backward_step(&loss)`）。代码存在即证明"candle CPU 全量训练"工程上成立。
2. **本项目 `crates/llm-weightgen/src/train.rs:44`**：已有 5M 生成器的 F32 训练循环（`loss.backward()?` + `opt.step(&grads)?`），已在 CPU 跑通。说明 autograd + AdamW 链路在本项目内已验证。
3. **llama2.c（Karpathy）**：TinyStories 上从零训练 15M/42M/110M 模型成功；110M 在 4×A100 约 1 天。证明"窄域小模型能学到东西"，但用的是 GPU。
4. **未找到**：任何"135M–500M 模型在纯 CPU 上完成完整 SFT"的公开成功案例。这是诚实的能力边界——**原理可行，但缺乏社区验证的大规模 CPU 训练先例**。

### 2.3 内存需求（估算，F32）

| 方案 | 参数 | 权重 | 梯度 | AdamW (m+v) | 激活（seq512,batch1） | 合计 |
|---|---|---:|---:|---:|---:|---:|
| 135M 全量 SFT | 135M | 0.54 GB | 0.54 GB | 1.08 GB | ~0.5 GB | **~2.7 GB** |
| 360M 全量 SFT | 361M | 1.44 GB | 1.44 GB | 2.88 GB | ~1 GB | **~6.8 GB** |
| 500M 全量 SFT | 494M | 1.98 GB | 1.98 GB | 3.95 GB | ~1.5 GB | **~9.4 GB** |
| 135M LoRA (r=16) | 135M 冻结 + ~1.2M 可训 | 0.54 GB | ~5 MB | ~10 MB | ~0.5 GB | **~1.1 GB** |

> 说明：LoRA 基座权重仍需非量化 F32/BF16 加载（Q8_0 不可训练）；若从 Q8_0 出发需先反量化，内存回到 ~0.54 GB。激活粗估基于 12 层 / hidden 768 / ffn 2048 / seq 512，实际随配置变化。

### 2.4 CPU 速度（外推，非精确基准）

一手参考基准：
- **candle F32 推理**：110M 模型在 6 核 Intel i7（MacBook）上 **12.5 tok/s**（llama2.rs 仓库对 candle 的 cited benchmark，`--features accelerate`）。
- **本项目 Q8_0 推理**：135M 约 **0.02 s/token ≈ 50 tok/s**（`README.md:27` 实测）。
- **llama2.c 经验**：int8 量化相比 f32 推理约 3× 加速（同一 7B 上 4.6→14 tok/s）。

训练 = 前向 + 反向 + 优化器，FLOPs 约为纯前向的 3×（LoRA 约 2×），另加 candle 计算图开销；但 seq=512 的批量 matmul 比单 token 自回归利用率高，可部分抵消。综合**估算**：

| 方案 | 估算吞吐 | 单条 512-token 样本 | 1 万条样本 |
|---|---:|---:|---:|
| 135M 全量 F32 SFT | 5–20 tok/s | 25–100 s | 3–12 天 |
| 135M LoRA | 7–30 tok/s | 17–73 s | 2–8 天 |
| 500M 全量 F32 SFT | 2–8 tok/s | 64–256 s | 1–3 周 |

> 这些数字是**基于上述基准的外推**，不是对目标配置的实测；实际取决于 CPU 核数、SIMD（AVX-512/BF16/VNNI）、BLAS 后端、batch/seq 和数据管线。**结论方向可靠，绝对值仅作量级参考。**

### 2.5 具体可执行路径

**路径 A（推荐）：135M LoRA SFT**
1. 基座用 `HuggingFaceTB/SmolLM2-135M-Instruct` 的 **BF16/F32 safetensors**（不是 Q8_0 GGUF），按 `llama.rs` 的结构建一个可训练版 `Llama` 模型（VarMap + VarBuilder，DType::F32）。
2. 引入 `candle-lora`，对 `Linear`（q/k/v/o/gate/up/down）做 LoRA 转换（`r=8~16, alpha=16~32, dropout=0.05`），冻结全部基座权重。
3. 数据：3k–2 万条"中文指令 → Rust 代码/解释"高质量 SFT 对，ChatML 模板，seq 256–512。
4. `AdamW` 只优化 LoRA 参数（`lr=1e-4~2e-4`，`backward_step`）。
5. 推理时把 LoRA 权重 merge 回基座（candle-lora 提供 merge/unmerge），再导出 GGUF；若坚持 Q8_0 导出，需 merge 后重新量化。
6. 优点：内存 ~1.1 GB，可在 8 GB 机器跑；只需存几十 MB 适配器；灾难性遗忘风险低。
   - 缺点：candle-lora 适配器格式不与 peft 互通；社区支持弱（178 stars，近 8 个月未更新）；merge 回 Q8_0 需自己实现量化写出。

**路径 B：135M 全量 SFT（不用第三方）**
1. 同样用非量化权重 + VarMap，直接 `AdamW::new(varmap.all_vars(), ...)` + `opt.backward_step(&loss)`。
2. 内存 ~2.7 GB，技术栈 100% 自有、可控。
3. 缺点：慢（见 2.4），且全量微调更容易破坏基座已有能力；需要更多数据避免过拟合。
4. 适用：数据量小（<5k）且只想验证"能不能学"，或作为 LoRA 的对照实验。

**路径 C：换更小模型从头训练 / 只训少量层**
- 训练 15M–42M 级 Llama（参考 `Config::tiny_15m()`）从零在窄域 Rust 语料上预训练：CPU 可在数小时到数天完成，能复现 TinyStories 式"窄域小模型逆袭"，但通用语言能力会很弱。
- 只训最后 1–2 层 + head：内存和速度接近 LoRA，但表达力有限，且需冻结策略。
- 适用：作为"小模型打败大模型"的**演示性证据**（在极窄的自定义评测集上），不适合做通用助手。

**路径 D（不推荐在本预算下）：蒸馏**
- 用更强模型（云端/外部 API）生成数据再训练小模型，是提升效果的有效手段，但需要外部模型（登录/付费），与"纯 CPU 本地"目标冲突。可作为数据构造思路，不列为训练路径。

### 2.6 训练侧诚实结论

- **能做到**：135M 全量 SFT（慢，~天级）；135M LoRA SFT（更现实）；15M–42M 从零窄域训练（可行，演示价值高）。
- **不现实**：500M 全量 SFT（内存 ~9.4 GB + 周级时间）；任何形式的 QLoRA（candle 无此能力）；在 Q8_0 权重上直接训练；期望 135M 通过 SFT 获得接近 7B 的通用能力。
- **"小模型打败大模型"的正确打开方式**：只在**足够窄、与训练数据同分布**的评测上成立（如"给定 Rust 函数签名补全实现""中文解释一段 Rust 代码"）。Karpathy 的 TinyStories 与 llama2.c README 明确：*"very small LLMs can have surprisingly strong performance if you make the domain narrow enough"*。若在通用 benchmark 上比，135M/500M 打不过 7B+ 是常识。

---

## 3. 免登录 agent 工具调研

### 3.1 一手信息

| 工具 | 许可证 / 热度 | 免登录能力 | 一手证据 |
|---|---|---|---|
| **OpenCode** (`anomalyco/opencode`) | MIT；npm `@opencode/cli` v2.6.6 | ✅ 官方明确：连接本地 Ollama 时 **"adds them to /models without an account connection"** | 官方文档 `opencode.ai/docs/providers/`：Ollama 探针 `http://127.0.0.1:11434`，`apiKey` 可选；README `curl -fsSL https://opencode.ai/v2/install \| bash` / `npm i -g @opencode/cli@latest` |
| **aider** (`Aider-AI/aider`) | Apache-2.0；**50,562 stars**；最后 push 2026-05-22 | ✅ 官方：可连本地 Ollama，`export OLLAMA_API_BASE=http://127.0.0.1:11434`，`aider --model ollama_chat/<model>`；除非 Ollama 端要求，否则无需 API key | `aider.chat/docs/llms/ollama.html`；README："can connect to almost any LLM, including local models" |

### 3.2 对本任务的实际价值

- **有实质帮助的部分**：二者都是成熟的终端 coding agent，能读整个仓库、跨文件编辑、跑测试、迭代改代码。对"写 Rust 训练代码、搭 SFT 数据管线、接 candle-lora、debug 编译错误"这类任务，比手写/普通补全效率高。
- **硬约束（必须诚实）**：coding agent 的能力 ≈ 所接模型的能力。
  - 接**本地 135M/500M**：几乎无法完成多文件 Rust 工程任务，token 不够、指令跟随弱，**没有实用价值**。
  - 接**云端强模型**（Claude/GPT/DeepSeek 等）：效果很好，但通常需要**登录/API key/付费**，与"免登录"诉求冲突。
  - 结论：**"免登录"与"强模型"在当前条件下不可兼得**。可折中：用 OpenCode/aider 的免登录本地模式做轻量补全，关键代码仍需人工或云端模型。

### 3.3 安装建议（若决定装）

```bash
# OpenCode（MIT，推荐，Go 编写、单二进制、TUI 体验好）
curl -fsSL https://opencode.ai/v2/install | bash
# 或：npm i -g @opencode/cli@latest
# 配本地模型：先 ollama serve && ollama pull qwen2.5-coder:1.5b，
# 再在 opencode 中 /models 选 ollama 提供的模型（无需登录）

# aider（Apache-2.0，Python）
python -m pip install aider-install && aider-install
export OLLAMA_API_BASE=http://127.0.0.1:11434
aider --model ollama_chat/qwen2.5-coder:1.5b
```

**结论**：值得装（开源、免登录、对写 Rust 代码有帮助），但**不要把"本地 135M 模型驱动 agent"当作有效方案**。若只能用本地模型，agent 的边际价值有限；此时更务实的做法是直接手工/半自动写训练代码。

---

## 4. 推荐路线（分优先级，诚实版）

### P0 — 先定义"赢"的标准（必须第一步）
"小模型打败更大通用模型"只有在**窄域同分布评测**上才可能成立。先固定一个评测集（如 200 条中文提问 + Rust 代码生成/解释），明确指标（编译通过率、人工评分）。**不要在通用 benchmark 上承诺打败 7B。**

### P1 — 基座与数据（最高性价比）
- 基座：`SmolLM2-135M-Instruct`（零改动兼容）或 `Qwen2.5-Coder-0.5B-Instruct`（+`qwen2.*` 键适配，代码底子更好）。
- 数据：3k–2 万条高质量"中文指令 → Rust 代码/解释"SFT 对。数据质量 > 数量。
- 用现成 `ThoxEdge-RustCoder-0.5B` 作为对照 baseline，而不是基座。

### P2 — 训练（现实可交付）
- **首选 135M LoRA SFT**（路径 A）：内存 ~1.1 GB，2–8 天量级，可交付可 merge 的适配器。
- **备选 135M 全量 SFT**（路径 B）：栈最干净，3–12 天量级，作为对照。
- 若时间极紧：**15M–42M 从零窄域训练**（路径 C），数小时出结果，演示"窄域逆袭"效果好，但通用能力弱。

### P3 — 工具辅助（可选）
- 装 OpenCode（推荐）或 aider 辅助写 Rust 训练代码；接受"用本地模型时能力有限"的现实，关键部分人工把关。

### 明确不现实 / 不要承诺
- 500M 全量 SFT（内存 + 时间双爆）。
- candle 上的 QLoRA / 在 Q8_0 上直接训练。
- 把 135M 调成通用能力接近 7B 的模型。
- 用本地 135M 驱动 coding agent 产出高质量多文件 Rust 工程。
- 期望存在"现成、高口碑、≤1B、中文+Rust 双专精"模型可直接白嫖——**目前没有**。

---

## 5. 参考来源（一手）

1. HF Hub API（模型元数据）：
   - `https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct`
   - `https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct`
   - `https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-0.5B-Instruct`
   - `https://huggingface.co/api/models/Thox-ai/ThoxEdge-RustCoder-0.5B`（含 `cardData`）
   - HF API `search` 端点：`chinese code` / `rust code` / `code lora` / `deepseek-coder-1.3b`
2. candle 源码（tag `0.11.0`）：
   - `candle-core/src/backprop.rs:165`（`Tensor::backward`）
   - `candle-nn/src/optim.rs:111`（`AdamW`）
   - `candle-examples/examples/llama2-c/training.rs`（CPU 全量训练示例）
   - `README.md:181-184`（指向 `candle-lora`）
   - 全树递归搜索确认无内置 `lora.rs`
3. `EricLBuehler/candle-lora` README（MIT，178 stars，支持模型列表）
4. `karpathy/llama2.c` README（TinyStories 训练、窄域小模型论述、int8 3× 推理加速）
5. CPU 推理基准：llama2.rs 仓库 README（candle 110M F32 = 12.534 tok/s，i7-6 核）
6. 本项目 `README.md:27`、`crates/llm-weightgen/src/train.rs`、`crates/llm-weightgen/src/llama.rs:33`、`Cargo.lock`（candle 0.11.1）
7. OpenCode：官方 README（dev 分支）、`opencode.ai/docs/providers/`（Ollama 免登录原文）、npm registry（v2.6.6 / MIT）
8. aider：`aider.chat/docs/llms/ollama.html`、README、GitHub API（50,562 stars / Apache-2.0）
