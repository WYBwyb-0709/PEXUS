//! 训练循环、权重生成与 GGUF 组装的 CLI 入口。

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use gguf::GGMLType;

use crate::generator::{Config, Generator};
use crate::gguf_io::{validate_gguf, write_gguf, MetaValue, OutputTensor};

/// 把描述文本映射成固定维度的条件向量（hash 展开，非语义理解）。
pub fn description_to_cond(desc: &str, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| {
            let mut h = DefaultHasher::new();
            desc.hash(&mut h);
            i.hash(&mut h);
            let v = (h.finish() % 10000) as f32 / 10000.0;
            v * 2.0 - 1.0
        })
        .collect()
}

/// 描述 hash 派生确定性种子（同一描述生成同样权重）。
fn seed_from_desc(desc: &str) -> u64 {
    let mut h = DefaultHasher::new();
    desc.hash(&mut h);
    h.finish()
}

/// 从 GGUF 语料抽取前 n 个字节作为训练目标。
fn load_corpus_bytes(path: &str, limit: usize) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    // 从文件后 80% 开始取，跳过 header/metadata 区域
    let start = bytes.len().saturating_mul(1) / 5;
    let end = (start + limit).min(bytes.len());
    Ok(bytes[start..end].to_vec())
}

/// 训练入口。
pub fn run_train(corpus: &str, steps: usize, output: &str) -> Result<()> {
    let device = Device::Cpu;
    let cfg = Config::default();
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
    let model = Generator::new(vb, cfg)?;
    println!("[train] 模型参数量: {}", model.num_parameters());

    let vars = vm.all_vars();
    let mut opt = AdamW::new_lr(vars, 1e-3)?;

    let data = load_corpus_bytes(corpus, 4096)?;
    println!("[train] 语料字节数: {}", data.len());

    // 固定描述作为条件（演示：不同描述可通过重复训练得到不同条件）
    let desc = "rust coding agent with strong logic";
    let cond_vec = description_to_cond(desc, model.config().cond_dim);
    let cond = Tensor::new(cond_vec.as_slice(), &device)?;

    let seq = 32usize; // 训练用短序列，省内存
    let batch = 4usize;
    let mut initial_loss = 0.0f32;

    for step in 0..steps {
        let mut total_loss = 0.0f32;
        for b in 0..batch {
            let offset = (step * batch + b) % (data.len().saturating_sub(seq + 1).max(1));
            let toks: Vec<u32> = data[offset..offset + seq]
                .iter()
                .map(|&v| v as u32)
                .collect();
            let targets: Vec<u32> = data[offset + 1..offset + seq + 1]
                .iter()
                .map(|&v| v as u32)
                .collect();
            let tokens = Tensor::new(toks.as_slice(), &device)?;
            let target = Tensor::new(targets.as_slice(), &device)?;
            let logits = model.forward(&tokens.unsqueeze(0)?, &cond.unsqueeze(0)?)?;
            // cross_entropy 要求 rank 2，展平 batch*seq
            let logits2 = logits.reshape((seq, model.config().vocab))?;
            let loss = candle_nn::loss::cross_entropy(&logits2, &target)?;
            let grads = loss.backward()?;
            opt.step(&grads)?;
            total_loss += loss.to_scalar::<f32>()?;
        }
        let avg = total_loss / batch as f32;
        if step == 0 {
            initial_loss = avg;
        }
        if step % 10 == 0 || step + 1 == steps {
            println!("[train] step {step:>4}/{steps}  loss {avg:.4}");
        }
    }

    let final_loss = if steps > 0 { initial_loss } else { 0.0 };
    vm.save(output).map_err(|e| anyhow!("保存模型失败: {e}"))?;
    println!("[train] 已保存: {output}（首步 loss {initial_loss:.4}）");
    let _ = final_loss;
    Ok(())
}

/// 生成入口：描述 -> 权重字节 -> GGUF 文件。
pub fn run_generate(desc: &str, model_path: &str, output: &str) -> Result<()> {
    let device = Device::Cpu;
    let cfg = Config::default();
    let mut vm = VarMap::new();
    let path = std::path::Path::new(model_path);
    if path.exists() {
        vm.load(path).map_err(|e| anyhow!("加载模型失败: {e}"))?;
    } else {
        println!("[generate] 未找到 {model_path}，使用随机初始化权重");
    }
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
    let model = Generator::new(vb, cfg)?;

    let cond_vec = description_to_cond(desc, model.config().cond_dim);
    let seed = seed_from_desc(desc);
    println!("[generate] 描述: {desc}");
    println!("[generate] 种子: {seed}");

    // 自回归生成权重字节（贪心采样，保证同描述可复现）
    // 每个张量分多块生成，块间用不同起始 token + 条件扰动，避免数据重复
    let seq = model.config().max_seq;
    let blocks_per_tensor = 16usize;
    let tensor_names = [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate.weight",
        "output.weight",
    ];
    let mut tensors: Vec<OutputTensor> = Vec::with_capacity(tensor_names.len());

    for (ti, name) in tensor_names.iter().enumerate() {
        let mut data: Vec<u8> = Vec::with_capacity(blocks_per_tensor * (seq - 1));
        for block in 0..blocks_per_tensor {
            let mut cond_block: Vec<f32> = cond_vec.clone();
            cond_block[0] += (ti * 100 + block) as f32 * 0.01;
            let cb = Tensor::new(cond_block.as_slice(), &device)?;
            let mut tokens = vec![0u32; seq];
            tokens[0] = (ti * 1000 + block + 1) as u32 % model.config().vocab as u32;
            for t in 0..seq.saturating_sub(1) {
                let input = Tensor::new(tokens.as_slice(), &device)?;
                let logits = model.forward(&input.unsqueeze(0)?, &cb.unsqueeze(0)?)?;
                let last = logits.i((0, t))?; // [vocab]
                let probs = candle_nn::ops::softmax(&last, D::Minus1)?;
                let vals = probs.to_vec1::<f32>()?;
                let next = vals
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                data.push((next % 256) as u8);
                tokens[t + 1] = next as u32;
            }
        }
        // F32 要求 4 字节对齐
        while !data.len().is_multiple_of(4) {
            data.push(0);
        }
        let dim0 = (data.len() / 4) as u64;
        println!("[generate] 张量 {name}: {} 字节", data.len());
        tensors.push(OutputTensor {
            name: (*name).into(),
            dimensions: vec![dim0, 1],
            dtype: GGMLType::F32,
            data,
        });
    }
    let total: usize = tensors.iter().map(|t| t.data.len()).sum();
    println!("[generate] 生成字节合计: {total}");
    let meta = vec![
        (
            "general.architecture".into(),
            MetaValue::String("llama".into()),
        ),
        ("general.description".into(), MetaValue::String(desc.into())),
        ("general.seed".into(), MetaValue::Uint32(seed as u32)),
    ];
    write_gguf(std::path::Path::new(output), &tensors, &meta)?;

    let parsed = validate_gguf(std::path::Path::new(output))?;
    println!("[generate] 已写出: {output}");
    println!(
        "[generate] GGUF 校验: version={}, tensors={}",
        parsed.header.version,
        parsed.tensors.len()
    );
    Ok(())
}

/// 检查 GGUF 文件结构。
pub fn run_inspect(file: &str) -> Result<()> {
    let path = std::path::Path::new(file);
    let parsed = validate_gguf(path)?;
    let size = std::fs::metadata(path)?.len();
    println!("文件: {file}");
    println!("大小: {size} 字节");
    println!("版本: {}", parsed.header.version);
    println!("张量数: {}", parsed.tensors.len());
    for (i, t) in parsed.tensors.iter().take(10).enumerate() {
        println!(
            "  [{i}] {} shape={:?} type={:?} offset={}",
            t.name, t.dimensions, t.tensor_type, t.offset
        );
    }
    if parsed.tensors.len() > 10 {
        println!("  ... 还有 {} 个张量", parsed.tensors.len() - 10);
    }
    Ok(())
}
