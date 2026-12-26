# Pexus Socius 调试复盘（2026-12-26）

## 一、协议契约

Pexus Socius 在推理时逐 token 输出 base64 编码的 GGUF 权重字节，GGUF 的每个字节都来自 LLM 输出 token 的解码，而非写文件脚本（`main.rs:1-7`、`PROTOCOL.md:3-4`）。Core 为 **3105 字节** GGUF v3 / `llama` 架构、12 个 F16 little-endian 张量，由 xorshift64 确定性生成并补齐到 3 的倍数；base64 无 `=` 填充，固定 **4140 字符**，切分为 **2070 个 pair token**（外加 BOS），词表为 64×64=4096 个 pair + BOS(4096) + EOS(4097)，输出满 4140 字符即停（`PROTOCOL.md:14,20-43`；`core.rs:75-184`；`model.rs:17-21,298-310`；`main.rs:177-180`）。验收链路为 `generate` → `verify`：解码 → 写文件 → SHA256 → `Llama::load` → `forward`（`main.rs:222-255`）。

## 二、逐个 bug：现象 → 根因 → 修复 → 验证

**1. `b64_decode` 字节重组公式错误**
现象：LLM 输出长度恰为 4140，但解码后文件头 magic 由 `GGUF` 变为 `G@F`，加载失败。根因：4 个 base64 字符重组为 3 字节的移位/掩码公式写错。修复：改为标准重组 `((v0<<2)|(v1>>4))`、`(((v1&0x0f)<<4)|(v2>>2))`、`(((v2&0x03)<<6)|v3)`，并严格拒绝非法字符与长度（`core.rs:222-243`）。验证：单元测试 `b64_roundtrip` 断言 `b64_decode(b64_encode(core_bytes())) == core_bytes()` 及非法字符报错（`core.rs:285-293`）。

**2. 连续滑窗与分块 teacher forcing 分布不匹配**
现象：分块 teacher 精确率 98.94%，而逐步扩张的连续滑窗 teacher 仅 82.81%。根因：训练按块起点前向整块，连续滑窗每步上下文起点漂移，绝对位置与注意力分布与训练不一致。修复：`generate_b64` 与 `teacher_accuracy_sliding` 统一采用块对齐起点 `(pos/128)*128`（`model.rs:314-339,435-448`）。验证：`diag` 中同构滑窗 teacher 前 512 为 **512/512=100%**（`main.rs:216-220`）。

**3. 训练窗口起点与末段覆盖不全**
现象：teacher 精确率恒卡在 **2048/2070（98.937%）**，首个错误位置 2049。根因：旧 `step_by(128)` 起点最大只到 1920，末窗仅覆盖到 `seq[2049]`，最后 21 个 token 从未训练，且 EOS padding 污染 loss。修复：新增块对齐 `window_starts`，对 `seq.len()=2071, win=128` 生成 0,128,…,2048 共 17 窗覆盖全部 2070 个预测位置；`train` 按 `len = win.min(seq.len()-1-s)` 精确截断，消除 EOS padding（`model.rs:343-345,376-405`）。验证：`diag` 输出 2048/2070、首错 2049，与末段缺口一致（`main.rs:211-215`）。

**4. `core_bytes()` 写死临时文件路径**
现象：并行测试互相覆盖临时 GGUF，出现随机解码/加载失败。根因：临时文件名固定。修复：以 `std::process::id()` 与 `AtomicU64` 原子计数器构造 `pexus_socius_core_build_{pid}_{uniq}.gguf`，写完即删（`core.rs:169-179`）。验证：文件名进程内唯一，消除了并发覆写。

**5. KV cache 逐步 `cat` 累积导致 OOM(137)**
现象：生成过程被 OOM killer 以 137 终止。根因：`Layer::step` / `forward_step` 每步 `Tensor::cat` 扩张 KV cache，显存/内存随序列长度线性增长。修复：改用块对齐整序列因果前向（起点 `pos/128*128`，win=128），内存恒定 O(win)，增量 cache 代码标记为 `#[allow(dead_code)]`（`model.rs:133-173,247-296,435-448`）。验证：纯自回归生成完整输出 4140 字符，不再 OOM。

## 三、经验教训

1. **训练/推理前向必须严格同构**：窗口起点、`pos_offset`、因果掩码与截断长度任一错位，都会伪装成"模型记忆不足"的分布不匹配。
2. **编解码单元测试是协议类任务的生命线**：`b64_roundtrip` 在最短链路立即抓出 magic 错误，远快于端到端训练反馈。
3. **端到端验收以「LLM 输出逐字节解码」为唯一权威口径**：`verify` 要求解码字节与 Core 逐字节一致、SHA256 相同且加载与前向通过（`main.rs:222-255`），输出长度正确或近似精确率都不能替代该判据。
