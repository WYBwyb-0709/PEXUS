use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use llm_weightgen::{chat::ChatModel, exporter, hyper, llama::SampleOpts, sft_train, tiny, train};

#[derive(Parser)]
#[command(name = "llm-weightgen", about = "Rust LLM 工具链：官模推理 + 权重生成")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// 加载官模 GGUF 进行对话（"能正常讲话"）
    Chat {
        /// GGUF 权重路径
        #[arg(short, long, default_value = "data/smollm2-135m-q8.gguf")]
        model: String,
        /// 用户输入
        #[arg(short, long)]
        prompt: String,
        /// 可选 system 提示（默认不注入，避免小模型复述）
        #[arg(short, long)]
        system: Option<String>,
        /// 最多生成 token 数
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        /// 温度（0 为贪心）
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// 随机种子
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// 纯文本续写（语言建模验证）
    Complete {
        #[arg(short, long, default_value = "data/smollm2-135m-q8.gguf")]
        model: String,
        /// 前缀文本
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 48)]
        max_new: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// 训练 5M 权重生成器（语料为 GGUF 权重字节）
    Train {
        #[arg(short, long, default_value = "data/smollm2-135m-q8.gguf")]
        corpus: String,
        #[arg(short, long, default_value_t = 100)]
        steps: usize,
        #[arg(short, long, default_value = "data/generator.safetensors")]
        output: String,
    },
    /// 自研主线：根据描述，由超网络直接生成 GGUF 权重文件
    Generate {
        #[arg(short, long)]
        desc: String,
        /// 超网络权重
        #[arg(long, default_value = "data/tiny/hyper.safetensors")]
        hyper: String,
        /// 自研领域专家 GGUF（逗号分隔，顺序 zh,rust,mix）
        #[arg(
            long,
            default_value = "data/tiny/expert_zh.gguf,data/tiny/expert_rust.gguf,data/tiny/expert_mix.gguf"
        )]
        experts: String,
        /// 可选：显式覆盖门控权重（逗号分隔，如 0.45,0.40,0.15）
        #[arg(long)]
        weights: Option<String>,
        #[arg(short, long, default_value = "data/output.gguf")]
        output: String,
    },
    /// 训练自研描述条件超网络（以领域专家 GGUF 权重为语料/监督）
    HyperTrain {
        #[arg(long, default_value = "data/tiny/hyper.safetensors")]
        out: String,
        #[arg(long, default_value_t = 800)]
        steps: usize,
    },
    /// 检查 GGUF 文件结构
    Inspect {
        #[arg(short, long)]
        file: String,
    },
    /// 导出 GGUF 权重并验证导出后仍能说话
    Export {
        /// 源 GGUF（默认精挑细选的官模 Q8）
        #[arg(short, long, default_value = "data/smollm2-135m-q8.gguf")]
        src: String,
        /// 输出 GGUF 路径
        #[arg(short, long, default_value = "data/exported-model.gguf")]
        dst: String,
    },
    /// 监督微调：按 profile 混合数据，训练中文 / Rust 专精小模型
    Sft {
        /// 数据配比：zh（中文）/ rust（Rust 代码）/ mixed（中文+Rust，默认）
        #[arg(long, default_value = "mixed")]
        profile: String,
        /// 基座 GGUF（默认精挑细选的官模 Q8）
        #[arg(short, long, default_value = "data/smollm2-135m-q8.gguf")]
        model: String,
        /// 训练步数
        #[arg(short, long, default_value_t = 300)]
        steps: usize,
        /// 每步 batch 大小
        #[arg(long, default_value_t = 2)]
        batch: usize,
        /// 序列最大长度
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        /// 学习率
        #[arg(long, default_value_t = 2e-5)]
        lr: f64,
        /// 输出 GGUF 路径
        #[arg(short, long, default_value = "data/sft-model.gguf")]
        out: String,
        /// 只训练最后 N 层（0=全量；小内存机器用 2~4）
        #[arg(long, default_value_t = 0)]
        trainable_tail: usize,
        /// 每隔多少步保存检查点（0=只在最后保存）
        #[arg(long, default_value_t = 100)]
        save_every: usize,
        /// 混合精度：冻结层保持 Q8_0，仅最后 trainable_tail 层反量化为 f32 Var
        #[arg(long, default_value_t = false)]
        hybrid: bool,
        /// 尾部可训练层以 F16 导出（配合 --hybrid，保留小学习率微调更新）
        #[arg(long, default_value_t = false)]
        tail_f16: bool,
    },
    /// 自研主线：训练自研 5M TinyLM（中文+Rust 真实语料）并直接导出 GGUF
    TinyTrain {
        #[arg(long, default_value = "data/tiny/corpus_mix.tokens")]
        corpus: String,
        #[arg(long, default_value = "data/tiny/corpus_val.tokens")]
        val_corpus: String,
        /// 可选 u8 掩码文件（1=答案段计 loss，0=提示词段不计 loss）
        #[arg(long)]
        mask_corpus: Option<String>,
        /// 样本对齐打包：token 流按 seq+1 分页，窗口严格落在样本边界
        #[arg(long)]
        packed: bool,
        #[arg(long, default_value_t = 600)]
        steps: usize,
        #[arg(long, default_value_t = 128)]
        seq: usize,
        /// 每步并行 micro-batch 数（等效 tokens = batch × seq）
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 3e-4)]
        lr: f64,
        /// 全局 L2 梯度裁剪阈值（0=不裁剪，仅记录梯度范数）
        #[arg(long, default_value_t = 0.0)]
        grad_clip: f64,
        #[arg(long, default_value = "data/tiny/tiny.safetensors")]
        model: String,
        #[arg(short, long, default_value = "data/tiny/tiny_selfbuilt.gguf")]
        out: String,
    },
    /// 自研主线：加载自研 GGUF 续写（验证生成的权重能讲话）
    TinySpeak {
        #[arg(short, long, default_value = "data/tiny/tiny_selfbuilt.gguf")]
        model: String,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        /// 采样温度（0 = 贪心解码）
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// top-k 截断（0 = 不限制）
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        /// top-p 核采样（1 = 不启用）
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// 重复惩罚（1 = 不启用，建议 1.1~1.3）
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// 自研主线：把已训练 safetensors 重新导出为 GGUF（修复导出布局后用于重生成历史基座）
    TinyExport {
        #[arg(short, long)]
        model: String,
        #[arg(short, long)]
        out: String,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter("warn").init();
    let cli = Cli::parse();
    match cli.command {
        Command::Chat {
            model,
            prompt,
            system,
            max_new,
            temperature,
            seed,
        } => {
            let cm = ChatModel::load(std::path::Path::new(&model))
                .map_err(|e| anyhow!("加载模型失败: {e}"))?;
            let temp = if temperature <= 0.0 {
                None
            } else {
                Some(temperature)
            };
            let reply = cm.chat(&prompt, system.as_deref(), max_new, temp, seed)?;
            println!("{reply}");
            Ok(())
        }
        Command::Complete {
            model,
            prompt,
            max_new,
            seed,
        } => {
            let cm = ChatModel::load(std::path::Path::new(&model))
                .map_err(|e| anyhow!("加载模型失败: {e}"))?;
            let out = cm.complete(&prompt, max_new, seed)?;
            println!("{out}");
            Ok(())
        }
        Command::Train {
            corpus,
            steps,
            output,
        } => train::run_train(&corpus, steps, &output),
        Command::Generate {
            desc,
            hyper,
            experts,
            weights,
            output,
        } => {
            let paths: Vec<std::path::PathBuf> = experts
                .split(',')
                .map(|s| std::path::PathBuf::from(s.trim()))
                .collect();
            let gate: Option<Vec<f32>> = weights.map(|s| {
                s.split(',')
                    .map(|x| x.trim().parse::<f32>().unwrap_or(0.0))
                    .collect()
            });
            hyper::generate_gguf_with_gate(
                &desc,
                &paths,
                std::path::Path::new(&hyper),
                std::path::Path::new("data/tiny/vocab_meta.json"),
                std::path::Path::new(&output),
                gate.as_deref(),
            )?;
            Ok(())
        }
        Command::HyperTrain { out, steps } => {
            hyper::train_and_save(std::path::Path::new(&out), steps)
        }
        Command::Inspect { file } => train::run_inspect(&file),
        Command::Export { src, dst } => {
            let src_p = std::path::Path::new(&src);
            let dst_p = std::path::Path::new(&dst);
            let n = exporter::export_gguf(src_p, dst_p)?;
            println!("[export] 已导出 {} 字节 → {dst}", n);
            let spoken = exporter::verify_export_can_speak(dst_p)?;
            println!("[verify] 导出模型回读生成: {spoken}");
            Ok(())
        }
        Command::Sft {
            profile,
            model,
            steps,
            batch,
            seq_len,
            lr,
            out,
            trainable_tail,
            save_every,
            hybrid,
            tail_f16,
        } => {
            let dataset = sft_train::prepare_profile(&profile)?;
            println!("[sft] profile={profile}  样本数={}", dataset.len());
            let cfg = sft_train::TrainConfig {
                steps,
                batch,
                seq_len,
                lr,
                trainable_tail,
                save_every,
                hybrid,
                tail_f16,
                ..Default::default()
            };
            let outcome = sft_train::train_sft(
                std::path::Path::new(&model),
                &dataset,
                &cfg,
                std::path::Path::new(&out),
            )?;
            println!(
                "[sft] 完成 loss {:.4} → {:.4}  steps={} samples={}",
                outcome.initial_loss, outcome.final_loss, outcome.steps_done, outcome.samples_seen
            );
            let spoken = sft_train::verify_speakable(
                std::path::Path::new(&out),
                "The capital of France is",
            )?;
            println!("[verify] 微调模型续写: {spoken}");
            Ok(())
        }
        Command::TinyTrain {
            corpus,
            val_corpus,
            mask_corpus,
            packed,
            steps,
            seq,
            batch,
            lr,
            grad_clip,
            model,
            out,
        } => {
            let cfg = tiny::TinyTrainConfig {
                corpus: std::path::PathBuf::from(&corpus),
                val_corpus: std::path::PathBuf::from(&val_corpus),
                mask_corpus: mask_corpus.map(std::path::PathBuf::from),
                packed,
                steps,
                seq,
                batch,
                lr,
                grad_clip,
                ..Default::default()
            };
            let mut vm = candle_nn::VarMap::new();
            tiny::train_tiny(
                &cfg,
                &mut vm,
                std::path::Path::new(&model),
                std::path::Path::new("data/tiny/vocab_meta.json"),
                std::path::Path::new(&out),
            )
        }
        Command::TinySpeak {
            model,
            prompt,
            max_new,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
        } => {
            let opts = SampleOpts {
                temperature: if temperature <= 0.0 {
                    None
                } else {
                    Some(temperature)
                },
                top_k,
                top_p,
                repeat_penalty,
                ..Default::default()
            };
            let out = tiny::generate_from_gguf(
                std::path::Path::new(&model),
                &prompt,
                max_new,
                &opts,
                seed,
            )?;
            println!("{out}");
            Ok(())
        }
        Command::TinyExport { model, out } => {
            let dev = candle_core::Device::Cpu;
            let mut vm = candle_nn::VarMap::new();
            let vb = candle_nn::VarBuilder::from_varmap(&vm, candle_core::DType::F32, &dev);
            let m = tiny::TinyLM::new(vb, tiny::TinyConfig::default())?;
            vm.load(std::path::Path::new(&model))?;
            m.export_gguf(
                std::path::Path::new(&out),
                std::path::Path::new("data/tiny/vocab_meta.json"),
            )?;
            println!("[tiny] 已重导出自研 GGUF: {out}");
            Ok(())
        }
    }
}
