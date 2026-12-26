# Pexus Socius 协议规范

**Pexus Socius** 是一个自研 LLM，在推理时**直接自回归输出权重文件的字节内容**（经 base64 编码）。
它不是"写权重文件的脚本"，也不是"模型搜索器"：GGUF 文件的每一个字节都来自 LLM 输出 token 的解码。

## 协议逐条对应

| # | 协议项 | 本实现 |
|---|---|---|
| 1 | 输出内容 | 完整权重文件字节流（无任何说明/代码/方案） |
| 2 | 编码方式 | `base64`（标准字母表 `A-Za-z0-9+/`，N 为 3 的倍数故无 `=` 填充） |
| 3 | 权重格式 | **GGUF v3**，`llama` 架构 |
| 4 | 文件 schema | 见下表（12 个张量，F16 little-endian，行主序） |
| 5 | 总字节数 | **N = 3105 字节**；base64 固定 **4140 字符** = **2070 个 pair token**；达到该长度即停止，无额外字符 |
| 6 | 输出约束 | 仅输出 base64 编码字符；无 Markdown、解释、换行、空格、注释、前后缀 |
| 7 | 停止条件 | 输出固定 4140 字符（2070 pair）后停止 |
| 8 | 验证流程 | LLM 输出 → `b64_decode` → 写文件 → SHA256 → `Llama::load` → `forward` |
| 9 | 二进制说明 | 聊天接口无法可靠传输原始二进制，故输出为**编码后的权重字节**，不是自然语言文本 |

## 文件 Schema（Pexus Socius Core）

配置：`vocab=16, dim=8, n_layers=1, n_heads=2, n_kv_heads=2, ffn=16, ctx=32, rope_dim=4`。
dtype 全部 `F16`（GGMLType::F16 = 1），**little-endian**。
GGUF dims 按 candle `from_gguf` 约定存储，读取时 reverse；线性层数据按 `[out, in]` 行主序，
`QMatMul` 计算 `x @ w^T`（与 `llm-weightgen::tiny::export_gguf` 锁定布局一致）。

| 张量名 | GGUF dims | 读回 shape | 元素数 | 字节数 |
|---|---|---|---|---|
| `token_embd.weight` | `[8, 16]` | `[16, 8]` | 128 | 256 |
| `blk.0.attn_norm.weight` | `[8]` | `[8]` | 8 | 16 |
| `blk.0.ffn_norm.weight` | `[8]` | `[8]` | 8 | 16 |
| `blk.0.attn_q.weight` | `[8, 8]` | `[8, 8]` | 64 | 128 |
| `blk.0.attn_k.weight` | `[8, 8]` | `[8, 8]` | 64 | 128 |
| `blk.0.attn_v.weight` | `[8, 8]` | `[8, 8]` | 64 | 128 |
| `blk.0.attn_output.weight` | `[8, 8]` | `[8, 8]` | 64 | 128 |
| `blk.0.ffn_gate.weight` | `[8, 16]` | `[16, 8]` | 128 | 256 |
| `blk.0.ffn_up.weight` | `[8, 16]` | `[16, 8]` | 128 | 256 |
| `blk.0.ffn_down.weight` | `[16, 8]` | `[8, 16]` | 128 | 256 |
| `output_norm.weight` | `[8]` | `[8]` | 8 | 16 |
| `output.weight` | `[8, 16]` | `[16, 8]` | 128 | 256 |

权重值由确定性 xorshift64（seed `0x50455855535F534F`）生成，范围 `[-0.1, 0.1]`，
norm 张量全 1，保证前向数值有限稳定。总长度补齐到 3 的倍数（3105 = 3 × 1035）。

## 生成器 LLM 架构

- 词表：`64×64 = 4096` 个 base64 二字符 pair token + `BOS(4096)` + `EOS(4097)`。
- decoder-only Transformer：`dim=256, n_layers=4, n_heads=4, ffn_dim=512`，RMSNorm + 绝对位置编码 + SwiGLU + weight tying。
- 输入：仅 `BOS` 触发 token。
- 推理：块对齐整序列因果前向（起点 `pos/128*128`，win=128，与训练窗口严格同构），逐 pair 自回归 argmax 输出，内存恒定。
- 训练：把 Core GGUF 的 base64 串作为逐 token 监督目标，AdamW + cross-entropy。

## 验收命令

```bash
# 1. 纯 LLM 推理：输出 4140 个 base64 字符（无其它内容）
./target/release/pexus-socius generate \
  --model data/pexus/pexus_generator.safetensors \
  --out data/pexus/pexus_llm_output.b64

# 2. 协议验收：解码 -> 写文件 -> SHA256 -> 加载 -> 前向
./target/release/pexus-socius verify \
  --input data/pexus/pexus_llm_output.b64 \
  --out data/pexus/pexus_socius_from_llm.gguf
```

`verify` 通过当且仅当：输出恰为 4140 个合法 base64 字符、解码字节与 Core 逐字节一致、
SHA256 相同、`Llama::load` 成功且 `forward` 的 logits 全部有限。
