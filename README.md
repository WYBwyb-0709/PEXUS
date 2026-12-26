# PEXUS

**PEXUS** 是一套纯 Rust / 纯 CPU 的自研 LLM 系统，核心组件 **Pexus Socius** 是一个在推理时**直接逐 token 输出权重文件字节内容**的语言模型：

> 它的输出经 base64 解码后写入文件，就是一份能被 `llm_weightgen::llama::Llama` 加载并跑前向推理的合法 GGUF 权重文件。
> 不是"写权重文件的脚本"，也不是"模型搜索器"——GGUF 的每一个字节都来自 LLM 自回归生成的 token。

以 **MIT License** 发布。

## 核心协议（速览）

| 项 | 值 |
|---|---|
| 输出 | 完整 GGUF 字节流的 base64 编码，仅编码字符，无解释/换行/空格/前后缀 |
| 权重格式 | GGUF v3，`llama` 架构，F16 little-endian |
| 文件 Schema | 12 个张量，详见 [PROTOCOL.md](PROTOCOL.md) |
| 总字节数 | N = 3105 字节 → base64 固定 4140 字符 = 2070 个 pair token |
| 停止条件 | 输出满 4140 字符即停止，无额外字符 |
| 验证 | LLM 输出 → base64 解码 → 写文件 → SHA256 → `Llama::load` → `forward` |
| 实测结果 | **4140/4140 字符一致、3105 字节逐字节匹配 Core、SHA256 `d7c697da…252c`、前向 logits `[1,4,16]` 有限**；teacher-forcing 2070/2070 = 100% |

```bash
cargo build --release -p pexus-socius

# 纯 LLM 自回归输出（只含 4140 个 base64 字符）
./target/release/pexus-socius generate \
  --model data/pexus/pexus_generator.safetensors \
  --out data/pexus/pexus_llm_output.b64

# 协议验收：解码 -> 写文件 -> SHA256 -> 加载 -> 前向
./target/release/pexus-socius verify \
  --input data/pexus/pexus_llm_output.b64 \
  --out data/pexus/pexus_socius_from_llm.gguf
```

- 一键复现：`bash scripts/run_pexus.sh`（训练 + 生成 + 验收）。完整协议与张量 schema 见 [PROTOCOL.md](PROTOCOL.md)。
- 诊断：`./target/release/pexus-socius diag` 输出 teacher-forcing 精确率与同构滑窗精确率，用于区分"记忆不足"与"自回归级联误差"。

## 生成器 LLM

- 词表：64×64 = 4096 个 base64 二字符 pair token + BOS + EOS。
- 结构：decoder-only Transformer，`dim=256, n_layers=4, n_heads=4, ffn_dim=512`，RMSNorm + 绝对位置编码 + SwiGLU + weight tying。
- 输入：仅 BOS 触发 token；推理用与训练严格同构的块对齐因果窗口（起点 `pos/128*128`，win=128），内存恒定。
- 训练：Core GGUF 的 base64 串作为逐 token 监督目标，AdamW + cross-entropy，全部在 CPU 上完成。

## 仓库结构

```
crates/
  pexus-socius/     ★ 核心：逐 token 输出权重字节的 LLM（core / model / main）
  llm-weightgen/    自研 TinyLM + HyperNet + GGUF v3 writer + Llama CPU 推理引擎
  llm-core/         早期基础库
  llm-cli/          命令行入口
scripts/
  run_pexus.sh      ★ 一键复现 Pexus Socius 全流程
  doctor.sh         端到端体检
  eval_*.py         评测脚本
  ...               自研主线数据与训练脚本
reports/           技术报告与评测记录
PROTOCOL.md         权重输出协议与 schema
LICENSE             MIT License
README_LEGACY.md    早期自研 TinyLM / HyperNet 主线文档（历史）
```

## 构建与验证

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release -p llm-weightgen --lib
cargo test --release -p pexus-socius
bash scripts/doctor.sh
```

## 历史主线

在 Pexus Socius 之前，本项目还包含一套完全自研的 4.2M 参数 TinyLM + 描述条件超网络（HyperNet），
用中文+Rust 语料训练、手写 GGUF v3 writer 直接生成领域专家权重并按描述融合（107 题中文→可编译 Rust 达 29/107）。
该主线文档保留在 [README_LEGACY.md](README_LEGACY.md) 与 [reports/selfbuilt_report.md](reports/selfbuilt_report.md)，
其 GGUF writer 与 CPU 推理引擎正是 Pexus Socius 协议验收所依赖的底层组件。
历史主线的诚实审计见 [scripts/corpus_audit.md](scripts/corpus_audit.md)（评测集去污隐患）与
[reports/model_comparison.md](reports/model_comparison.md)（与更大模型对比及风险标注）。
