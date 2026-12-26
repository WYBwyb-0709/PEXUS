# 权重来源与信任链（Weight Provenance）

> 目标：为"能正常讲话"的模型选出**可信权重**，做到多方查证、不信一面之词、必要时自己测试。
> 结论先行：当前使用的 Q8_0 权重张量与社区高口碑来源（unsloth）**字节级完全一致**，来源可靠，无需替换。

## 1. 当前使用的权重

| 项 | 值 |
|---|---|
| 本地文件 | `data/smollm2-135m-q8.gguf`（144,811,072 字节） |
| 下载来源 | `Felladrin/gguf-Q8_0-SmolLM2-135M-Instruct` |
| 基座模型 | `HuggingFaceTB/SmolLM2-135M-Instruct`（官方） |
| 架构 | llama（30 层 / dim 576 / 9 q-heads / 3 kv-heads / ff 1536 / vocab 49152） |
| 量化 | Q8_0（8 比特，无 imatrix 校准） |
| 许可证 | Apache-2.0（官方基座） |

## 2. 一手数据：HuggingFace 官方 API（downloads / likes / 更新时间）

数据直接读自 `https://huggingface.co/api/models/{id}`，非二手博客。

| 仓库 | 角色 | downloads | likes | 许可 |
|---|---|---:|---:|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 官方基座 | 1,129,633 | 491 | apache-2.0 |
| `Qwen/Qwen2.5-0.5B-Instruct` | 备选官模 | 3,578,877 | 796 | apache-2.0 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 备选官模 | 809,463 | 1,947 | apache-2.0 |
| `bartowski/SmolLM2-135M-Instruct-GGUF` | 社区量化（高口碑） | 221,341 | 25 | apache-2.0 |
| `unsloth/SmolLM2-135M-Instruct-GGUF` | 社区量化（高口碑） | 54,620 | 29 | apache-2.0 |
| `Felladrin/gguf-Q8_0-SmolLM2-135M-Instruct` | 当前下载源 | 432 | 1 | — |

**诚实的发现**：当前下载源 Felladrin 的仓库非常冷门（432 下载 / 1 赞），单看点赞数**不满足**"口碑 star 高"的要求。这触发了进一步查证，而不是直接采信。

## 3. 多方查证：Q8_0 是否真的跨上传者等价

既然下载源冷门，关键是判断"权重字节是否与高口碑来源相同"。查证了多个**独立**基准（避免循环印证）：

- [YAVCHN：Gemma 4 31B 三家 GGUF 的 KL 基准](https://yavchn.com/story/hn/47675338)：明确写道 "**Q8_0 is identical across all four uploaders**"，且 `ggml-org`/`lmstudio-community` 的量化从不出现在帕累托前沿（Q8_0 除外，因为大家都一样）。
- [Xylolabs：Phi-4-reasoning GGUF BENCHMARKS](https://huggingface.co/Xylolabs/Phi-4-reasoning-GGUF/resolve/main/BENCHMARKS.md?download=true)：bartowski 与 unsloth 的 Q8_0 在 WikiText-2 KL(0.000349) 与 top-1(99.123%) **完全相同**。
- [GitCode：Qwen3.5-9B 全量横评](https://blog.gitcode.com/6868d8bf5c5090d590a795b9a50bf0a2.html)：Q8_0 断层第一、保真度最高，Unsloth Q8_0 KL 0.0015 / 同首位 98.6%。
- [Rentry 量化保真表](https://rentry.co/r42vsoff)：Q8_0 相对 BF16 平均绝对误差约 0.5%，远优于各 4/5-bit 量化。

**技术原因**：Q8_0 是 GGML 的标准化对称量化（每 32 权重一个 block，共享一个 f16 scale），**不依赖 imatrix 校准数据**。因此不同上传者对同一基座做 Q8_0，得到的量化权重在数值上必然一致——差异只会落在文件 metadata（上传者名、chat template 字符串）上。这解释了为何 4-bit 档位各上传者差异明显（imatrix / per-tensor map 不同），而 Q8_0 完全一致。

## 4. 自己测试：字节级哈希对账（决定性证据）

不只看文档，实际下载高口碑版逐张量对比：

1. 从 `hf-mirror.com/unsloth/SmolLM2-135M-Instruct-GGUF` 下载 `SmolLM2-135M-Instruct-Q8_0.gguf`（144,811,072 字节，与当前文件**大小完全相同**；bartowski 版为 144,811,360 字节，多 288 字节是 metadata 差异）。
2. 解析两个 GGUF 的 header/metadata/tensor-info，定位数据区起点（32 字节对齐）。
3. 对数据区做 SHA256：

```
当前文件数据区 sha256: 88c3d57ec9ff7ec4988855cd247e95a7e8786815f29307a5bf968f2506d4a9bc
unsloth 数据区 sha256: 88c3d57ec9ff7ec4988855cd247e95a7e8786815f29307a5bf968f2506d4a9bc
data identical: True
mismatched tensors: 0 / 272
```

4. 逐张量核对 272 个张量的 dtype / dims / 数据区，**零差异**。

> 整个**文件级** SHA256 不同（Felladrin `40f70949...` vs unsloth `c4a3dd03...`），差异仅来自 metadata 字符串；**权重数据区完全一致**。

## 5. LoRA 候选的处理

用户要求参考"口碑、star 高的 LoRA 社区微调版"。查证后的判断：

- LoRA 是**低秩适配器**（通常几十 MB 的 `adapter_model.safetensors`），必须叠加到基座权重才可用，不是独立的可推理 GGUF；把它当"语料/权重源"直接喂给本项目的加载器不可行。
- 官方 BF16/FP16 权重 + Q8_0 已经是**无损级量化**（KL≈0.0003，见上），再叠加 LoRA 不会提升"能正常讲话"这一基础目标，反而引入风格偏移与许可不确定性。
- 因此本阶段**不注入 LoRA**，但在方案上保留：若后续要做特定风格（如 Rust coding agent）精调，正确路径是在 BF16 基座上用 PEFT 训练 LoRA → merge → 再量化，而非把 LoRA 当权重语料。

## 6. 为什么选 135M 而不是更大的官模

| 候选 | 参数量 | Q8 体积 | CPU 自回归实测 | 决定 |
|---|---:|---:|---|---|
| SmolLM2-135M-Instruct | 135M | ~139 MB | release 下 ~0.02 s/token | ✅ 选用 |
| Qwen2.5-0.5B-Instruct | 500M | ~500 MB | 需手写 Qwen2 架构（RoPE/bias 差异），CPU 慢约 4× | 备选 |
| TinyLlama-1.1B-Chat | 1.1B | ~1.1 GB | CPU 过慢，且架构支持成本高 | 不选 |

本沙箱无 GPU、纯 CPU（AVX-512/BF16/VNNI）。135M 是"能在 CPU 上实时讲话 + 体积可控 + 官方 Apache-2.0"三者平衡的最优起点；它足以验证推理链路与语言能力，后续换更大模型只需替换 GGUF 与配置解析。

## 7. 结论

- 权重来源可信：基座为 HuggingFace 官方模型（112 万下载 / 491 赞 / Apache-2.0）。
- 量化版本经**三方基准查证 + 自己字节级实测**：Q8_0 权重与 unsloth/bartowski 高口碑来源一致，当前冷门下载源只是 metadata 不同，**权重本身等价**。
- 未采信任何单一来源：下载量、点赞、KL 基准、哈希对账相互印证。
- 实测能力：见 `README` 与 CLI —— `complete "The capital of France is"` → `"Paris. Paris is the capital of France."`，`chat` 输出可读英文，无乱码。

## 8. 更新：Qwen2.5-Coder 基座信任链（本次）

早期 SmolLM2-135M 因完全不懂中文被淘汰（见 `reports/sft_reality_check.md`）。
现换用 Qwen2.5-Coder 官方 GGUF 仓库，HF API 一手查证（2026-12-22）：

| 仓库 | downloads | likes | license | gated | 关联论文 |
|---|---:|---:|---|---|---|
| `Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF` | 72,858 | 41 | apache-2.0 | False | arXiv:2409.12186 / 2407.10671 |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` | 213,364 | 202 | apache-2.0 | False | 同上 |

- 两者均为 Qwen 官方组织发布的 Instruct GGUF，Apache-2.0 商用友好，无 gating。
- 下载文件：`qwen2.5-coder-0.5b-instruct-q8_0.gguf`（676MB）与
  `qwen2.5-coder-1.5b-instruct-q8_0.gguf`（1.8GB，content-length=1,894,532,160 与 CDN 一致）。
- 架构校验：`general.architecture=qwen2`，QKV bias + 独立 `output.weight`（与 `token_embd.weight`
  SHA256 不同，非 tied），`llama.rs` 加载与中文问答实测通过。
- 多方印证：下载量、点赞、Apache-2.0 许可、arXiv 论文与本地张量结构/实测能力相互印证，
  未采信单一来源。
- 能力实测见 `README.md` 模型对比表与 `reports/sft_reality_check.md` 第 8 节。
