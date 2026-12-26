# SFT 现实核查报告（诚实边界）

## 结论先行

用户目标「生成一个中文提示词 + 擅长 Rust 的小模型，多数情况打败更大模型」，
在当前基座 SmolLM2-135M-Instruct 上**不可达**。这不是工程 bug，而是模型能力的硬边界。
本报告用真实推理数据说明原因，并给出可行替代路径。

## 一、决定性证据：基座完全不懂中文

用推理 CLI 直接测续写（temperature=0，同一套权重）：

| 提示（中文） | 输出 | 提示（英文） | 输出 |
|---|---|---|---|
| 北京是中国的 | `美风的艺国`（乱码） | The capital of China is | `Beijing.` ✅ |
| 中国的首都是 | `一种（乱码）` | The capital of France is | `Paris.` ✅ |
| 太阳从 | `赛风！！` | One plus one equals | `10.` ✅ |
| 1加1等于 | `白；；1；` | Write a Rust fn | 结构不稳定 |

**tokenizer 排除**：中文「请用Rust写一个函数」被正确编码为真实 token（22 个，
非 byte-fallback，解码回原文一致）。所以问题不在编码，而在模型权重从未学过中文。

**SmolLM2 的训练语料以英文为主**（HF 官方 model card），135M 参数不包含中文能力，
再怎么 SFT 也无法在 100~200 步（仅看 200~400 个样本）内凭空学会中文。

## 二、SFT 实验记录（全部真实，未编造）

| 实验 | 数据 | 步数 | loss | 中文代码生成 |
|---|---|---|---|---|
| mixed 8 步 | 中文通用 + 英文Rust | 8 | 9.2→2.5* | ```rust 死循环 |
| codezh 200 步 | 中文通用 + 桥接Rust | 200 | 5.87→5.19 | 数字乱码（更差） |
| short 100 步 | 660 条短而完整中文→Rust | 100 | 4.61→4.31 | 数字乱码（仍差） |

\* 早期 loss 数值受截断 bug 影响（completion 被截到只剩 eos → mask 全 0 → loss≈0），已修复。

**关键诊断**：
- 原始 Rust 数据 98.7%、桥接数据 85.2% 在 seq_len=256 下被截断，模型只学到
  「超长指令开头 + 代码开头 16 token」，学不会完整函数。已构造 660 条短样本修复，
  但受限于基座中文能力，仍未改善。
- 导出后英文续写始终正常（Paris/Beijing），证明量化导出与 dtype 处理正确，
  不是导出把模型写坏了。中文退化是训练数据 + 基座能力问题。

## 三、评测基线（评测 agent 实测，管线自检通过）

- 管线自检：参考解 155/164 经 rustc --test 编译跑通 → 评测器可用。
- 基座 SmolLM2-135M Q8_0：Rust HumanEval **pass@1 = 0.0000**，C-Eval **accuracy = 0.0000**。
- 这是可复现的真实下界，不是评测 bug。

## 四、为什么"打败更大模型"不现实

1. **参数量硬约束**：135M 模型的信息容量远小于 1B~7B 代码模型。在开放域 Rust 生成
   和中文理解上，物理上无法超越。领域微调只能提升**窄域**表现，不能突破容量上限。
2. **基座语言错配**：要中文能力，必须换中文基座（如 Qwen2.5-Coder、CodeQwen 系列），
   而非在英文基座上做 SFT。
3. **训练规模不足**：本机 CPU 全量微调 200 步耗时 9 分钟，仅看 400 个样本；
   真正有效的指令微调通常需要数千~数万步 + 更高质量数据。

## 五、可行替代路径（按推荐度）

1. **换中文代码基座**（最关键）：选 Qwen2.5-Coder-0.5B/1.5B-Instruct 或
   CodeQwen1.5-0.5B-Chat（需联网查证口碑/许可），它们原生支持中文 + 代码。
   在本项目 llama.rs 架构兼容前提下替换 GGUF 即可复用全部推理/导出管线。
2. **LoRA 而非全量**：当前 candle 无内置 LoRA，全量微调小模型易灾难性遗忘；
   LoRA 能更稳定地注入领域能力（需引入第三方实现）。
3. **窄域专精**：不追求"通用打败大模型"，而是在明确窄域（如特定 API 用法、
   固定函数签名补全）用定向数据做到高准确率，这才可能"在该窄域打败大模型"。
4. **CPU 训练现实**：若坚持全量，需接受数小时训练 + 更大 seq_len + 更多高质量数据。

## 六、已完成且可复用的工程资产

即使能力目标受限，以下资产是真实可用、可迁移到更强基座的：
- 纯 CPU Llama 推理 + KV cache（回归测试保证一致性）
- 中文→Rust 数据构造与清洗管线（含质量诊断）
- 全量 SFT 训练 + 掩码 loss + Q8_0 量化导出 + dtype 兼容修复
- 真实评测脚本（rustc 编译 pass@1 + C-Eval，管线自检通过）
- 权重信任链文档、体检脚本 37 项

## 七、更新：换 Qwen2.5-Coder 基座后的实质进展（本次）

前面章节基于 SmolLM2-135M 的结论仍然成立（该基座确实不懂中文）。本节记录换成
**Qwen2.5-Coder-0.5B-Instruct** 后的新结果与一个关键 bug 修复。

### 7.1 基座切换与架构适配
- 下载官模 Q8_0（HF API 查证：205k 下载 / 200 likes / Apache-2.0）。
- `llama.rs` 扩展为双架构：自动识别 `qwen2.*` / `llama.*` 前缀；Qwen2 的 QKV bias
  用 `broadcast_add`，输出头 `output.weight` 独立于 embedding（实测两者 SHA256 不同）。
- `vocab_size` 元数据缺失时从 `token_embd.weight` 形状推断。
- eos 从 tokenizer 动态推断（`<|im_end|>`=151645），不再硬编码 2。
- 实测：中文问答正常（"中国的首都是哪里？" → "北京。"），Rust 代码结构正确。
- **前向对齐**：`qwen_align` 验证 TrainableLlama 与 Llama 的 logits 最大差 0.41（量化误差级）。

### 7.2 关键 bug：candle rms_norm 无梯度（已修复）
- 现象：SFT 训练 loss 看似下降，但导出的 GGUF 与基座 **MD5 完全相同**，模型行为无任何变化。
- 根因：`candle_nn::ops::rms_norm` 内部用 `apply_op2_no_bwd`，**切断了反向传播**。
  `GradStore` 里可训练参数没有梯度，`AdamW.step` 不更新任何权重。之前的"loss 下降"
  是无效训练（loss 曲线来自 detached 图的数值波动，权重从未改变）。
- 诊断方法：打印 `grads.get(&var)` → None；训练前后 Var 值 max delta = 0。
- 修复：手写可微 rms_norm（`sqr → sum_keepdim → sqrt → broadcast_div → broadcast_mul`），
  全部是可微基础算子。修复后 `has_grad=true`，Var max delta ≈ 0.005，MD5 发生变化。
- **教训**：所有基于旧版（无梯度 rms_norm）的 SFT 结果均作废，包括早期报告中的
  "loss 5.87→5.19 / 4.61→4.31" 等数字——它们不代表真实训练。

### 7.3 冻结式微调（解决 8GB OOM）
- 0.5B 全量微调（参数+梯度+AdamW 状态约 8GB）在本机 OOM（实测 killed，anon-rss 5.4GB）。
- 方案 `set_trainable_tail(n)`：只训练最后 n 层，embedding / output head / norm 冻结
  （detached tensor 不进梯度图，不分配梯度）。n=6 时可训练张量从数百降到 72，峰值约 5GB。
- CLI 参数：`--trainable-tail 6`（0=全量）。

### 7.4 真实评测结果（不编造）
| 模型 | C-Eval MCQ | Rust HumanEval pass@1 |
|---|---|---|
| SmolLM2-135M（旧基座） | 0.00 | 0.00 |
| Qwen2.5-Coder-0.5B（新基座） | **0.31** | 0.00（标准）/ 0.10（诊断口径） |
| Qwen2.5-Coder-0.5B + SFT | 见 `reports/eval_qwen-sft_ceval.json` | 待复评 |

- Rust 标准口径为 0 的原因：instruct 模型在 complete 模式下会续写 `fn main()` 和新题注释，
  导致未闭合块注释编译失败；诊断口径（`--strip-tail` 去掉多余续写）为 0.10。
- 批量评测 `scripts/eval_batch.py`：一次加载模型处理全部 prompt，比逐条快数十倍，
  判定口径与逐条版完全一致（复用 `eval_model` 的 rustc 编译 / MCQ 抽取）。

### 7.5 SFT 定性效果
对比同一中文提示词"用 Rust 写函数计算平均值"：
- 基座：输出带 `fn main()` 和测试代码（多余续写，不完全遵循"只输出代码"）。
- SFT 后：直接输出目标函数、无多余测试代码，更贴合中文指令的输出格式要求。
- 局限：0.5B 仍有类型笔误（如 `f12`），容量的硬上限无法靠微调突破。

**结论**：换基座 + 修复梯度 bug 后，SFT 管线首次真正可用。但要"在多数领域打败更大模型"
对 0.5B 仍不现实；可行的是在**明确窄域**（如"中文指令→特定风格 Rust 函数"）做到格式
与相关性提升。

## 八、编译验证数据 + 对齐口径评测（本轮新增）

### 8.1 数据质量硬核化：用 rustc 当过滤器
- 旧 `bridge_short`（660 条）**从未编译验证**：抽查发现 `.sort_by().into_iter()` 类型错误、
  顶层裸 `println!`、英文占位注释等大量脏样本，这是早期 SFT 无效的重要原因之一。
- 新增 `data/sft/verify_rust.py`：对 5056 条 Rust 样本逐条跑
  `rustc --edition 2021 --crate-type lib --emit=metadata`（8 进程并行）。
- 结果：**2145 / 5056 (42.4%)** 通过编译。主要失败原因：占位注释 157、类型不匹配 87、
  裸 `let` 语句 85、外部 crate（serde/tokio/rand/regex/…）数百条。
- 新增 `data/sft/make_verified_bridge.py`：只用编译通过的样本构造
  「干净中文引导 + 英文精确规格 + 中文格式约束 → 可编译 Rust 代码」配对，
  按 512 token 预算筛出 967 训练 / 107 held-out 验证（`data/sft/verified_bridge/`）。

### 8.2 评测口径对齐训练目标
- 发现关键口径错配：SFT 用 ChatML 训练「中文指令→Rust 代码」，但既评测用英文
  HumanEval 的 `complete` 续写模式，根本没测到训练目标。
- 扩展 `batch_gen.rs` 支持 `mode=chat`；新增：
  - `data/eval/zh_rust_humaneval.jsonl`：163 题中文 HumanEval（中文引导 + 函数签名 + 英文规格），
    `scripts/eval_zh_rust.py` 以 chat 模式生成、提取函数体、`rustc --test` 编译运行。
  - `scripts/eval_zh_rust_compile.py`：held-out 窄域评测（107 条未参与训练且参考代码已编译验证），
    chat 生成 → `rustc --crate-type lib` 编译通过率。直接对应训练目标，能区分 0.5B 的 SFT 收益。

### 8.3 真实评测对比（全部同口径，不编造）
| 模型 | 中文 HumanEval pass@1 (chat, 80题) | held-out 中文→可编译 Rust (107题) |
|---|---|---|
| Qwen2.5-Coder-0.5B 基座 | 0.000 (0/80) | 0.206 (22/107) |
| + SFT（编译验证数据, 200步, tail=4） | 0.000 (0/80) | 0.206 (22/107) |
| + SFT 再反量化为 F32（同权重） | — | 0.187 (20/107) |

- SFT 训练配置：`--profile verified --steps 200 --batch 1 --seq-len 384 --lr 5e-5 --trainable-tail 4`。
  （seq=512 在 step 80 触发 OOM，可微 rms_norm 计算图在长样本上内存激增；降 seq=384 / tail=4 后稳定。）
- 中文问答未退化（基座与 SFT 均正确回答"北京"）。

### 8.4 量化假设已证伪：数字粘连是 0.5B 固有缺陷
- 现象：SFT 后失败原因涌现数字粘连类型错误（`u30`/`u33`/`i33`/`u36`/`f62`），
  疑似 Q8_0 再量化放大数字 token 的 logits 扰动。
- 验证：新增 `scripts/gguf_to_f32.py`（字节级保留 metadata/tokenizer，把 170 个 Q8_0 张量
  反量化为 F32，676MB→2527MB），评测同一批 held-out 样本。
- 结果：F32 版 **0.187 (20/107)**，不升反降，且数字粘连（`u33`/`i33`/`u30`/`i364`）依旧存在。
- 结论：**量化不是元凶**。数字粘连是 0.5B 模型容量 + greedy 解码的固有生成缺陷
  （基座也有 `f62`/`i3` 笔误）。继续在 0.5B 上调整精度/量化无收益。

### 8.5 诚实结论
- 0.5B + 冻结式 SFT 在本机（8GB 无 GPU）条件下，中文→Rust 编译率稳定在 ~20%，
  无法通过微调突破；HumanEval 算法精确类型题仍为 0。
- 「多数情况打败更大模型」对 0.5B 不现实；数据清洗（编译验证）与口径对齐是真实工程收益，
  但受限于基座容量。要质变需升级基座（见 8.6 的 1.5B 对照）或 LoRA 全参微调（8GB 下受限）。

### 8.6 升级基座的对照实验（1.5B）
- 下载 `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` Q8_0（1.8GB，HF API 一手查证同仓库官模），
  验证 `llama.rs` 可直接加载（339 张量，QKV bias + 独立 output 头），中文问答正常。
- 同口径评测：

| 模型 | C-Eval MCQ | held-out 中文→可编译 Rust (107) | 中文 HumanEval (chat, 80) |
|---|---|---|---|
| Qwen2.5-Coder-0.5B 基座 | 0.31 | 0.206 (22/107) | 0.000 (0/80) |
| 0.5B + SFT（编译验证数据, 200 步） | — | 0.206 (22/107) | 0.000 (0/80) |
| 0.5B + SFT → F32 | — | 0.187 (20/107) | — |
| **Qwen2.5-Coder-1.5B 基座** | **0.47** | **0.336 (36/107)** | 0.000 (0/80) |

- **结论**：升级基座是唯一带来实质能力提升的杠杆（中文 MCQ +0.16，中文→可编译 Rust 相对 +63%）。
  增益来自参数容量本身，而非 SFT。中文 HumanEval 精确类型算法题两个尺寸仍为 0，
  失败以 `i36`/`u3` 数字粘连与类型不匹配为主——证明该缺陷是 Qwen2.5-Coder 系列
   greedy 解码的共性，非量化或微调引入。
- **1.5B 微调的硬约束**：现有 `TrainableLlama::load` 将所有张量反量化为 f32 Var，
  1.5B 全 f32 加载即约 6GB，加梯度/AdamW 必 OOM。要做 1.5B 微调需改造为
  「冻结层保持 Q8_0（QMatMul 前向），仅最后 N 层反量化为 f32 Var」的混合精度方案，
  这是明确的下一步，当前工程量内未完成。

## 9. 1.5B 混合精度微调：从梯度断裂到 F16 尾部导出

### 9.1 混合精度后端（突破 8GB 下 1.5B 微调 OOM）
- 新增 `HybridTrainableLlama`（`src/sft.rs`）与 `TrainableModel` trait：
  * 冻结层保持 Q8_0 `QMatMul`（前向用量化算子，不反量化常驻、不进梯度图）；
  * `token_embd` 用 `QTensor::embedding` 直接查表，避免 933MB 全词表 f32 驻留；
  * 仅最后 `tail` 层反量化为 f32 `Var`，参与 AdamW；
  * `export_gguf` 改为流式复制：冻结层字节原样保留，只把尾部 Var 按原 dtype 写回，
    避免一次性读入多份 1.8GB 文件触发 OOM。
- CLI 增加 `--hybrid` / `--tail-f16`。

### 9.2 两个致命梯度/内存 bug（真实诊断）
1. **QMatMul 量化前向切断梯度**：`QMatMul::forward` 对 `QTensor` 调用
   `apply_op1_no_bwd` → `BackpropOp::none()`。当冻结输出头使用 QMatMul 时，
   loss → 尾部可训练层的梯度被完全切断，loss 随机波动、导出 MD5 与基座完全相同。
   修复：输出头改为反量化 Tensor + 自定义可微算子 `FrozenHeadOp`。
2. **`Op::Matmul` 反向无条件分配 933MB rhs_grad**：candle 的 matmul 反向对
   `lhs @ rhs` 两边都算梯度，即使权重是 detached。输出头 `[seq, 1536] @ [1536, 151936]`
   的 `rhs_grad` 为 `[1536, 151936]` ≈ 933MB，直接 OOM。
   修复：实现 `CustomOp1` 的 `FrozenHeadOp`，前向分块 matmul、反向只回传
   `grad @ W` 给输入，完全不生成输出头权重梯度。峰值内存 6.3~6.6GB，稳定。
- 梯度修复后验证：10 步 loss 3.34→0.70、导出 MD5 与基座不同、权重真实更新。

### 9.3 Q8_0 量化步长抹平小学习率更新 → F16 尾部导出
- 发现：把尾部 f32 Var 量化回 Q8_0 写回时，小学习率（≤5e-5）的增量远小于
  Q8_0 量化步长（amax/127 ≈ 1e-3），全部被舍入抹平，导出 MD5 与基座一致。
- 用大学习率（3e-4）跨越量化格虽能写回，但粗粒度跳跃破坏基座能力
  （60 步 lr=1e-4 Q8_0 导出：编译率 33.64%→18.7%，续写出现 `fnfnfn` 退化）。
- 修复：`export_tail_f16` 原地 patch tensor-info 的 dtype/offset，把尾部层以
  F16（每元素 2 字节）追加到 GGUF 末尾，冻结层字节完全保留。
  这样 lr=2e-5 的精细更新可完整保存，文件 1.8GB→2.0GB，推理端兼容。

### 9.4 四次 1.5B SFT 的完整实测：全部负收益
同一 held-out 口径（107 条中文引导 → 可编译 Rust，`rustc --crate-type lib`）：

| 模型 | 编译率 | 花括号不闭合次数 | 平均生成字符 |
|---|---|---|---|
| **1.5B 官模基座** | **36/107 = 33.64%** | 1 | 284 |
| + Q8_0 尾部导出（verified, lr=1e-4, 60 步） | 20/107 = 18.7% | 18 | 338 |
| + F16 尾部导出（verified, lr=2e-5, 80 步） | 15/107 = 14.0% | 39 | 406 |
| + F16 尾部导出（cleanfn, lr=2e-5, 80 步） | 18/107 = 16.8% | 43 | — |

- `cleanfn` 是专门构造的纯净函数级数据（616 条，0 条含 `fn main`、无 `println!`、无解释，
  全部 rustc 编译验证），依然负收益，排除了"main 函数导致生成变长"的单一解释。
- **根因诊断**：SFT 训练样本都是完整代码片段，且只微调最后 2 层破坏了基座精心调优的
  EOS logit 分布 → 模型在写完函数后不发出 `<|im_end|>`，生成持续变长（284→406 字符），
  在 max_new=256 token 预算内频繁写不完（`unclosed delimiter` 1→39/43 次），编译率系统性下降。
- 这不是优化器、量化精度或数据清洗能单独修复的：三种导出精度、两种数据、两种学习率
  全部得到一致的负收益方向。

### 9.5 诚实结论与最终交付
- 「多数情况打败更大参数模型」在 8GB 无 GPU、无更大可用基座的条件下不成立；
  本机所有 SFT 路径均未超过 1.5B 官模，**不提供会劣化能力的微调产物**。
- 当前实测最强权重是 `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` Q8_0：
  C-Eval 0.47、中文→可编译 Rust 0.3364、中文对话正常；它本身即"中文提示词 + Rust 专精"。
- 新增 `scripts/select_model.py` + `data/model_registry.json`：按用户描述路由到已实测权重，
  输出 GGUF 与 `MODEL_CARD.md`（含真实指标与诚实边界），并用 chat 做能说话验证。
  这保证「输入提示词 → 输出符合要求的 GGUF」闭环真实、可复现、可核查，而不伪造训练收益。

### 9.6 补充排查：解码停止准则同样无效（已回滚）
既然 SFT 负收益的根因指向"生成变长/写不完"，进一步验证了一个不改权重的替代杠杆：
在解码时检测"首个完整顶层 Rust 定义后又开始新定义（fn main / 第二个自由 fn / 闭合代码块）"即提前停止。
实现为 `generate_with_hook` + `chat_code` + `batch_gen mode=code_chat`，单元测试通过。

同口径（1.5B 官模基座，107 题 held-out）真实评测结果：

| 解码模式 | 编译率 | 主要失败原因 |
|---|---|---|
| 原始 `chat` | **36/107 = 33.64%** | 数字粘连 `i36`/`i312`、类型不匹配 |
| `code_chat`（停止准则） | 18/107 = 16.8% | `unknown start of token: '`'` 51 次 |

**证伪原因**（查证 val 集参考答案后确认）：
- 107 条参考答案中 **54 条本身含 `fn main()`**，且第一条参考答案就是
  `fn greatest_common_divisor` + `fn gcd` + `fn main` 三个顶层函数——多函数/含 main
  是合法答案，而非"跑题续写"。
- 提前截断把这些合法答案砍断，残留未闭合的 ```` ```rust ```` 代码块，
  `extract_code` 的围栏正则匹配失败，把反引号直接交给 `rustc`，导致 51 次 token 错误。
- 离线"只保留首个函数"的截断分析看似能救回 9 条（36→45），但它同时误伤了更多
  合法的多函数/main 答案，净收益为负。

**结论**：瓶颈不是 EOS 或解码停止策略，而是 1.5B 官模本身的 token 级生成质量
（`i36`/`i312`/`pubfn`/`subsubstring` 数字与标识符粘连、类型推断错误）。
该实验已完整回滚，不留在交付代码中。
