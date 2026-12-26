//! Pexus Socius —— 一个在推理时直接输出权重文件字节内容的 LLM。
//!
//! 严格区分「LLM 的输出」与「任何写权重文件的脚本」：
//!   - `train`    训练生成器 LLM（唯一一次接触真实权重字节用于构造训练目标）
//!   - `generate` 仅调用 LLM 自回归推理，输出 base64 编码的权重字节流（纯字符，无额外内容）
//!   - `verify`   只接收 LLM 的输出字符串，解码 -> 写文件 -> SHA256 -> 加载 -> 前向
//! `generate` 不含任何写 GGUF 的代码；GGUF 字节完全来自 LLM 输出 token 的解码。

#![allow(
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::doc_lazy_continuation,
    clippy::doc_overindented_list_items
)]

mod core;
mod model;

use anyhow::Result;
use candle_core::Device;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "pexus-socius",
    about = "Pexus Socius: LLM 逐 token 输出权重文件字节"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 导出 Pexus Socius Core 参考权重，打印 schema / 字节数 / SHA256 / 前向验证
    Core {
        #[arg(short, long, default_value = "data/pexus/pexus_socius_core.gguf")]
        out: PathBuf,
        /// 可选：把目标 base64 参考串写出，供诊断对比
        #[arg(long)]
        b64_out: Option<PathBuf>,
    },
    /// 训练生成器 LLM（把 Core 权重的 base64 编码作为逐 token 监督目标）
    Train {
        #[arg(long, default_value = "data/pexus/pexus_generator.safetensors")]
        out: PathBuf,
        #[arg(long, default_value_t = 4000)]
        steps: usize,
        #[arg(long, default_value_t = 128)]
        win: usize,
        #[arg(long, default_value_t = 2)]
        batch: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, default_value_t = 4)]
        layers: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 512)]
        ffn: usize,
    },
    /// 纯 LLM 推理：输出 base64 编码的权重字节流（只含编码字符，无换行/空格/解释）
    Generate {
        #[arg(long, default_value = "data/pexus/pexus_generator.safetensors")]
        model: PathBuf,
        /// 输出文件（若省略则直接打印到 stdout，无换行）
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, default_value_t = 4)]
        layers: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 512)]
        ffn: usize,
    },
    /// 诊断：teacher-forcing 精确率（判断是记忆不足还是自回归级联误差）
    Diag {
        #[arg(long, default_value = "data/pexus/pexus_generator.safetensors")]
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, default_value_t = 4)]
        layers: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 512)]
        ffn: usize,
    },
    /// 协议验收：接收 LLM 输出 -> base64 解码 -> 写文件 -> SHA256 -> 加载 -> 前向
    Verify {
        /// 含 LLM 输出（纯 base64）的文件
        #[arg(short, long)]
        input: PathBuf,
        /// 解码后写入的权重文件路径
        #[arg(short, long, default_value = "data/pexus/pexus_socius_from_llm.gguf")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let dev = Device::Cpu;
    match cli.cmd {
        Cmd::Core { out, b64_out } => {
            let bytes = core::core_bytes();
            let b64 = core::b64_encode(&bytes);
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            if let Some(p) = b64_out {
                std::fs::write(&p, &b64)?;
            }
            let (sha, summary) = core::verify_bytes(&bytes, &out)?;
            println!("[pexus-socius] Core 权重文件: {}", out.display());
            println!("[pexus-socius] 总字节数 N = {} (3 的倍数)", bytes.len());
            println!(
                "[pexus-socius] base64 输出长度 = {} 字符 (无 '=' 填充)",
                b64.len()
            );
            println!("[pexus-socius] SHA256 = {sha}");
            println!("[pexus-socius] 前向验证: {summary}");
        }
        Cmd::Train {
            out,
            steps,
            win,
            batch,
            lr,
            dim,
            layers,
            heads,
            ffn,
        } => {
            let cfg = model::Config {
                dim,
                n_layers: layers,
                n_heads: heads,
                ffn_dim: ffn,
                max_seq: 4096,
            };
            let (seq, b64, bytes) = model::target_tokens();
            println!(
                "[pexus-socius] 训练目标: Core {} 字节 -> base64 {} 字符 -> {} 个 token (含 BOS)",
                bytes.len(),
                b64.len(),
                seq.len()
            );
            let (_m, vm) = model::train(&cfg, steps, win, batch, lr, &dev)?;
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            vm.save(&out)?;
            println!("[pexus-socius] 生成器已保存: {}", out.display());
        }
        Cmd::Generate {
            model: mp,
            out,
            dim,
            layers,
            heads,
            ffn,
        } => {
            let cfg = model::Config {
                dim,
                n_layers: layers,
                n_heads: heads,
                ffn_dim: ffn,
                max_seq: 4096,
            };
            let (m, _vm) = model::ByteLM::load(&mp, &cfg, &dev)?;
            let bytes = core::core_bytes();
            let n_chars = bytes.len() / 3 * 4;
            let b64 = model::generate_b64(&m, n_chars)?;
            assert_eq!(b64.len(), n_chars, "输出长度必须精确等于协议固定长度");
            match out {
                Some(p) => {
                    if let Some(parent) = p.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&p, &b64)?;
                    println!(
                        "[pexus-socius] LLM 输出已写入: {} ({} 字符)",
                        p.display(),
                        b64.len()
                    );
                }
                None => print!("{b64}"),
            }
        }
        Cmd::Diag {
            model: mp,
            dim,
            layers,
            heads,
            ffn,
        } => {
            let cfg = model::Config {
                dim,
                n_layers: layers,
                n_heads: heads,
                ffn_dim: ffn,
                max_seq: 4096,
            };
            let (m, _vm) = model::ByteLM::load(&mp, &cfg, &dev)?;
            let (ok, total, first_err) = model::teacher_accuracy(&m, 128, &dev)?;
            println!(
                "[pexus-socius] teacher-forcing 精确 {ok}/{total} ({:.3}%)，首个错误位置 {first_err:?}",
                100.0 * ok as f64 / total as f64
            );
            let (sok, stotal) = model::teacher_accuracy_sliding(&m, 512, &dev)?;
            println!(
                "[pexus-socius] 同构滑窗 teacher 精确(前512) {sok}/{stotal} ({:.3}%)",
                100.0 * sok as f64 / stotal as f64
            );
        }
        Cmd::Verify { input, out } => {
            let b64 = std::fs::read_to_string(&input)?;
            let b64 = b64.trim_matches('\n').trim_matches('\r');
            let bytes = core::b64_decode(b64)?;
            let expected = core::core_bytes();
            let exp_b64 = core::b64_encode(&expected);
            let char_ok = b64
                .bytes()
                .zip(exp_b64.bytes())
                .filter(|(a, b)| a == b)
                .count();
            let first_diff = b64.bytes().zip(exp_b64.bytes()).position(|(a, b)| a != b);
            println!(
                "[pexus-socius] base64 逐字符一致 {char_ok}/{}，首个差异位置 {:?}",
                exp_b64.len(),
                first_diff
            );
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            let (sha, summary) = core::verify_bytes(&bytes, &out)?;
            println!("[pexus-socius] 协议验收通过");
            println!("[pexus-socius] 输出文件: {}", out.display());
            println!("[pexus-socius] 解码字节数: {}", bytes.len());
            println!("[pexus-socius] SHA256 = {sha}");
            println!(
                "[pexus-socius] 与 Core 参考逐字节一致: {}",
                bytes == expected
            );
            println!("[pexus-socius] 前向验证: {summary}");
            if bytes != expected {
                return Err(anyhow::anyhow!("LLM 输出解码后与 Core 参考不一致"));
            }
        }
    }
    Ok(())
}
