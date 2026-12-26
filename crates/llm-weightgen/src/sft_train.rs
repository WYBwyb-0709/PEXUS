//! SFT 训练编排：读 JSONL → ChatML 编码 → 掩码语言建模 loss → AdamW → 导出 GGUF。
//!
//! loss 只对 assistant 回答部分计算（prompt 部分掩码），使模型学会"看指令给回答"。
//! 训练数据混合由调用方控制（中文 / Rust / 比例），实现"按描述生成专精模型"。

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use candle_core::{Tensor, D};
use candle_nn::{AdamW, Optimizer};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::chat::{load_tokenizer, ChatModel};
use crate::sft::{HybridTrainableLlama, TrainableLlama, TrainableModel};

#[derive(Debug, Deserialize, Clone)]
pub struct SftExample {
    pub instruction: String,
    #[serde(default)]
    pub input: String,
    pub output: String,
}

/// 读取 JSONL 数据集。
pub fn load_jsonl(path: &Path) -> Result<Vec<SftExample>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let ex: SftExample = serde_json::from_str(line).map_err(|e| {
            anyhow!(
                "JSONL 解析失败 {} @ {}: {e}",
                path.display(),
                &line[..line.len().min(60)]
            )
        })?;
        if !ex.instruction.trim().is_empty() && !ex.output.trim().is_empty() {
            out.push(ex);
        }
    }
    Ok(out)
}

/// 按命名 profile 装载并混合训练数据，实现"按描述生成专精模型"。
///
/// - `zh`    ：仅中文指令数据（中文能力）
/// - `rust`  ：仅 Rust 代码数据（Rust 能力）
/// - `mixed` ：中文 : Rust ≈ 3 : 2 交错混合，兼顾"中文提示词 + Rust 能力"
///
/// 数据根目录相对 crate manifest，便于在 workspace 任意 cwd 下运行。
pub fn prepare_profile(profile: &str) -> Result<Vec<SftExample>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/sft");
    let zh_path = root.join("zh/train.jsonl");
    let rust_path = root.join("rust/train.jsonl");
    let bridge_path = root.join("bridge/train.jsonl"); // 中文指令 → Rust 代码
    let short_path = root.join("bridge_short/train.jsonl"); // 短而完整的中文→Rust
    match profile {
        "zh" => load_jsonl(&zh_path),
        "rust" => load_jsonl(&rust_path),
        "bridge" => load_jsonl(&bridge_path),
        "short" => load_jsonl(&short_path),
        "mixed" => {
            let mut zh = load_jsonl(&zh_path)?.into_iter();
            let mut rust = load_jsonl(&rust_path)?.into_iter();
            let mut out = Vec::new();
            // 3:2 交错取样；某一源耗尽后继续消费另一源
            loop {
                let mut took = false;
                for _ in 0..3 {
                    if let Some(x) = zh.next() {
                        out.push(x);
                        took = true;
                    }
                }
                for _ in 0..2 {
                    if let Some(x) = rust.next() {
                        out.push(x);
                        took = true;
                    }
                }
                if !took {
                    break;
                }
            }
            Ok(out)
        }
        // 用户目标 profile：中文通用对话 + 中文→Rust 桥接 交替混合
        "codezh" => {
            let mut zh = load_jsonl(&zh_path)?.into_iter();
            let mut bridge = load_jsonl(&bridge_path)?.into_iter();
            let mut out = Vec::new();
            loop {
                let mut took = false;
                for _ in 0..1 {
                    if let Some(x) = zh.next() {
                        out.push(x);
                        took = true;
                    }
                }
                for _ in 0..2 {
                    if let Some(x) = bridge.next() {
                        out.push(x);
                        took = true;
                    }
                }
                if !took {
                    break;
                }
            }
            Ok(out)
        }
        // rustc 编译验证 + 长度合格的高质量「中文引导 → 可编译 Rust 代码」
        "verified" => load_jsonl(&root.join("verified_bridge/train.jsonl")),
        // 纯净函数级：无 main / 无 println / 无解释，避免 SFT 让生成变长不闭合
        "cleanfn" => load_jsonl(&root.join("clean_fn_bridge/train.jsonl")),
        other => Err(anyhow!(
            "未知训练 profile: {other}（可选 zh / rust / bridge / short / mixed / codezh / verified / cleanfn）"
        )),
    }
}

/// 渲染成 ChatML（不带 system，避免小模型复述）。返回 (prompt_ids, full_ids)。
/// full_ids = prompt_ids + answer_ids + [eos]，loss 只对 answer+eos 计算。
fn encode_example(
    tok: &Tokenizer,
    eos: u32,
    ex: &SftExample,
    max_len: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let user = if ex.input.trim().is_empty() {
        ex.instruction.clone()
    } else {
        format!("{}\n\n{}", ex.instruction, ex.input)
    };
    let prompt = format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    let prompt_ids = tok
        .encode(prompt.as_str(), false)
        .map_err(|e| anyhow!("编码 prompt: {e}"))?
        .get_ids()
        .to_vec();
    // answer 后接 im_end（结束符 id 由 tokenizer 推断：Qwen2=151645，SmolLM2=2）
    let answer_ids = tok
        .encode(ex.output.as_str(), false)
        .map_err(|e| anyhow!("编码 answer: {e}"))?
        .get_ids()
        .to_vec();
    // 截断策略：优先保证 completion 有足够 token，否则 mask 全 0 → loss=0，
    // 样本对训练毫无贡献（这正是之前 initial_loss 显示 0 的根因）。
    const MIN_COMPLETION: usize = 16;
    if answer_ids.is_empty() {
        return Err(anyhow!("样本 output 编码为空"));
    }
    let mut kept_prompt = prompt_ids.clone();
    let mut kept_answer = answer_ids.clone();
    if kept_prompt.len() + kept_answer.len() + 1 > max_len {
        // 先砍 prompt，但至少保留 ChatML 结构骨架（约 12 token）
        let prompt_budget = max_len
            .saturating_sub(MIN_COMPLETION + 1)
            .max(12)
            .min(kept_prompt.len());
        kept_prompt.truncate(prompt_budget);
        // 再砍 answer，保证至少 MIN_COMPLETION（若 max_len 太小则尽力）
        let ans_budget = max_len
            .saturating_sub(kept_prompt.len() + 1)
            .max(1)
            .min(kept_answer.len());
        kept_answer.truncate(ans_budget);
    }
    let mut full = kept_prompt.clone();
    full.extend_from_slice(&kept_answer);
    full.push(eos); // <|im_end|>（eos 由 tokenizer 推断）
    let plen = kept_prompt.len().min(full.len());
    Ok((full[..plen].to_vec(), full))
}

/// 掩码交叉熵：只统计 completion 位置的 token logprob。
fn masked_loss(logits: &Tensor, targets: &Tensor, mask: &Tensor) -> Result<Tensor> {
    // logits: [seq, vocab]（seq = 输入长度），targets/mask: [seq-1]（预测下一个 token）
    // 用前 seq-1 个位置的 logits 预测 targets，故先对齐长度
    let logits = logits.narrow(0, 0, targets.dim(0)?)?;
    let logp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
    let picked = logp.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?; // [seq-1]
    let weighted = picked.mul(mask)?;
    let n = mask.sum_all()?;
    let n = n.to_scalar::<f32>()?.max(1.0);
    Ok(weighted
        .sum_all()?
        .div(&Tensor::new(-n, logits.device())?)?)
}

pub struct TrainConfig {
    pub steps: usize,
    pub batch: usize,
    pub seq_len: usize,
    pub lr: f64,
    pub log_every: usize,
    pub save_every: usize,
    pub seed: u64,
    /// 只训练最后 N 层（0=全量）。小内存机器用 2~4。
    pub trainable_tail: usize,
    /// 混合精度：冻结层保持 Q8_0，仅最后 trainable_tail 层反量化为 f32 Var。
    /// 用于 1.5B 等全 f32 加载会 OOM 的模型。
    pub hybrid: bool,
    /// 尾部可训练层以 F16 导出（避免 Q8_0 量化步长抹平小学习率更新）。
    pub tail_f16: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 300,
            batch: 2,
            seq_len: 128,
            lr: 2e-5,
            log_every: 10,
            save_every: 100,
            seed: 42,
            trainable_tail: 0,
            hybrid: false,
            tail_f16: false,
        }
    }
}

pub struct TrainOutcome {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps_done: usize,
    pub samples_seen: usize,
}

/// 执行训练。dataset 为混合后的样本（调用方已按比例打乱）。
pub fn train_sft(
    model_path: &Path,
    dataset: &[SftExample],
    cfg: &TrainConfig,
    out_gguf: &Path,
) -> Result<TrainOutcome> {
    if cfg.hybrid {
        let tail = if cfg.trainable_tail == 0 {
            4
        } else {
            cfg.trainable_tail
        };
        let model = HybridTrainableLlama::load(model_path, tail)?;
        println!(
            "[sft] 混合精度微调：冻结层保持 Q8_0，只训练最后 {} 层（embedding/head/norm 冻结）",
            model.trainable_layers()
        );
        train_sft_impl(model, model_path, dataset, cfg, out_gguf)
    } else {
        let mut model = TrainableLlama::load(model_path)?;
        if cfg.trainable_tail > 0 {
            let n = model.set_trainable_tail(cfg.trainable_tail);
            println!("[sft] 冻结式微调：只训练最后 {n} 层（embedding/head/norm 冻结）");
        }
        train_sft_impl(model, model_path, dataset, cfg, out_gguf)
    }
}

fn train_sft_impl<M: TrainableModel>(
    model: M,
    model_path: &Path,
    dataset: &[SftExample],
    cfg: &TrainConfig,
    out_gguf: &Path,
) -> Result<TrainOutcome> {
    let device = candle_core::Device::Cpu;
    let tok = load_tokenizer(model_path)?;
    // 结束符从 tokenizer 推断，避免把 Qwen2 的 <|im_end|>(151645) 错拼成 2。
    let eos = tok
        .token_to_id("<|im_end|>")
        .or_else(|| tok.token_to_id("<|endoftext|>"))
        .unwrap_or(2);
    let vars = model.vars_for_train();
    println!("[sft] 可训练张量数 = {}", vars.len());
    let mut opt = AdamW::new_lr(vars, cfg.lr)?;

    // 预编码全部样本（tokenize 一次性完成，训练循环里只做 tensor 组装）
    let mut encoded: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(dataset.len());
    for ex in dataset {
        let (p, f) = encode_example(&tok, eos, ex, cfg.seq_len)?;
        encoded.push((p, f));
    }
    // 确定性打乱
    let mut order: Vec<usize> = (0..encoded.len()).collect();
    let mut s = cfg.seed | 1;
    for i in (1..order.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        order.swap(i, (s as usize) % (i + 1));
    }

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut idx = 0usize;
    let mut samples_seen = 0usize;
    let mut steps_done = 0usize;

    for step in 0..cfg.steps {
        let mut total = 0.0f32;
        let mut nb = 0usize;
        for _ in 0..cfg.batch {
            if order.is_empty() {
                break;
            }
            let ei = order[idx % order.len()];
            idx += 1;
            let (prompt_ids, full_ids) = &encoded[ei];
            let seq = full_ids.len();
            if seq < 2 {
                continue;
            }
            let toks = Tensor::new(full_ids.as_slice(), &device)?;
            let targets = Tensor::new(&full_ids[1..], &device)?;
            // mask: prompt 位置 0，completion（含 eos）位置 1，长度 seq-1
            let plen = prompt_ids.len().saturating_sub(1).min(seq - 1);
            let mut mask_v = vec![0.0f32; seq - 1];
            for m in mask_v.iter_mut().skip(plen) {
                *m = 1.0;
            }
            let mask = Tensor::new(mask_v.as_slice(), &device)?;
            let logits = model.forward(&toks)?; // [seq, vocab]
            let loss = masked_loss(&logits, &targets, &mask)?;
            opt.backward_step(&loss)?;
            total += loss.to_scalar::<f32>()?;
            nb += 1;
            samples_seen += 1;
        }
        if nb == 0 {
            break;
        }
        let avg = total / nb as f32;
        if step == 0 {
            initial_loss = avg;
        }
        final_loss = avg;
        steps_done = step + 1;
        if (step + 1) % cfg.log_every == 0 || step + 1 == cfg.steps {
            println!(
                "[sft] step {:>4}/{}  loss {:.4}  samples {}",
                step + 1,
                cfg.steps,
                avg,
                samples_seen
            );
        }
        let save = |m: &M, dst: &Path| -> Result<()> {
            if cfg.tail_f16 {
                m.export_tail_f16(model_path, dst)
            } else {
                m.export_gguf(model_path, dst)
            }
        };
        if cfg.save_every > 0 && (step + 1) % cfg.save_every == 0 {
            save(&model, out_gguf)?;
            println!("[sft] 已保存检查点 → {}", out_gguf.display());
        }
    }
    // 最终导出
    if cfg.tail_f16 {
        model.export_tail_f16(model_path, out_gguf)?;
    } else {
        model.export_gguf(model_path, out_gguf)?;
    }
    Ok(TrainOutcome {
        initial_loss,
        final_loss,
        steps_done,
        samples_seen,
    })
}

/// 导出后验证：能续写且可读。
pub fn verify_speakable(path: &Path, probe: &str) -> Result<String> {
    let cm = ChatModel::load(path)?;
    cm.complete(probe, 24, 42)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_mask_boundary() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/smollm2-135m-q8.gguf");
        if !p.exists() {
            return;
        }
        let tok = load_tokenizer(&p).unwrap();
        let ex = SftExample {
            instruction: "用 Rust 写 hello world".into(),
            input: String::new(),
            output: "fn main() { println!(\"hello\"); }".into(),
        };
        let eos = tok.token_to_id("<|im_end|>").unwrap_or(2);
        let (prompt_ids, full_ids) = encode_example(&tok, eos, &ex, 256).unwrap();
        assert!(prompt_ids.len() > 3);
        assert!(full_ids.len() > prompt_ids.len());
        assert_eq!(full_ids.last().copied(), Some(eos));
        // prompt 段解码后应含 assistant 标记
        let back = tok.decode(&prompt_ids, false).unwrap();
        assert!(
            back.contains("assistant") && back.contains("user"),
            "{back:?}"
        );
    }
}
