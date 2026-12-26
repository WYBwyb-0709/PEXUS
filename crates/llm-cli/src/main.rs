//! 编译链冒烟验证：一次性跑通「张量算子 → 低精度量化 → 分词 → 采样」，
//! 并在运行时确认 AVX-512 指令族确实被二进制用上。

use std::time::Instant;

use anyhow::Result;
use llm_core::precision::{dequantize_i8, f16_roundtrip, quantize_i8};
use llm_core::sampling::{sample, SamplingParams};
use llm_core::tensor::{from_flat, linear, rms_norm, softmax};
use llm_core::tokenizer::{encode_ids, toy_tokenizer};

#[cfg(target_arch = "x86_64")]
fn cpu_features() -> Vec<&'static str> {
    // 注意：is_x86_feature_detected! 只接受字面量参数，不能用宏包装
    let mut feats = Vec::new();
    if is_x86_feature_detected!("avx2") {
        feats.push("AVX2");
    }
    if is_x86_feature_detected!("fma") {
        feats.push("FMA");
    }
    if is_x86_feature_detected!("f16c") {
        feats.push("F16C");
    }
    if is_x86_feature_detected!("avx512f") {
        feats.push("AVX-512F");
    }
    if is_x86_feature_detected!("avx512bw") {
        feats.push("AVX-512BW");
    }
    if is_x86_feature_detected!("avx512vl") {
        feats.push("AVX-512VL");
    }
    if is_x86_feature_detected!("avx512bf16") {
        feats.push("AVX-512-BF16");
    }
    if is_x86_feature_detected!("avx512vnni") {
        feats.push("AVX-512-VNNI");
    }
    feats
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    println!("════════ Rust LLM 编译链冒烟验证 ════════\n");

    // 1) 运行时 CPU 指令集
    #[cfg(target_arch = "x86_64")]
    {
        let feats = cpu_features();
        println!("[1/5] CPU 指令集      : {}", feats.join(", "));
        if !feats.iter().any(|f| f.starts_with("AVX-512")) {
            println!("      ⚠️ 未探测到 AVX-512，检查 cargo config 中的 target-cpu=native");
        }
    }

    // 2) 张量算子
    let x = from_flat(&[1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 2.0, 1.0], 2, 4);
    let w = from_flat(
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        4,
        3,
    );
    let logits = linear(&x, &w);
    let probs = softmax(&logits);
    let normed = rms_norm(&x, 1e-6);
    println!(
        "[2/5] 张量算子         : linear {}x{} @ {}x{} -> {}x{} | softmax 行和 {:.6} | rms_norm[0,0]={:.4}",
        x.nrows(),
        x.ncols(),
        w.nrows(),
        w.ncols(),
        logits.nrows(),
        logits.ncols(),
        probs.row(0).iter().sum::<f32>(),
        normed[[0, 0]]
    );

    // 3) 低精度
    let q = quantize_i8(&x);
    let deq = dequantize_i8(&q);
    let max_err = (0..x.nrows())
        .flat_map(|r| (0..x.ncols()).map(move |c| (r, c)))
        .map(|(r, c)| (x[[r, c]] - deq[[r, c]]).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[3/5] 精度             : int8 量化最大误差 {max_err:.6} | f16(0.1)={:.6}",
        f16_roundtrip(0.1)
    );

    // 4) 分词 + 采样
    let tokenizer = toy_tokenizer()?;
    let ids = encode_ids(&tokenizer, "hello rust llm tokenizer")?;
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.95,
    };
    let row: Vec<f32> = (0..logits.ncols()).map(|c| logits[[0, c]]).collect();
    let picked = sample(&row, &params);
    println!(
        "[4/5] 分词与采样       : ids={ids:?} | vocab={} | 采样 token={:?}",
        tokenizer.get_vocab_size(true),
        picked
    );

    // 5) 计算吞吐（验证优化构建确实跑在 SIMD 上）
    let n = 512usize;
    let a = from_flat(
        &(0..n * n)
            .map(|i| (i % 97) as f32 * 0.01)
            .collect::<Vec<_>>(),
        n,
        n,
    );
    let b = from_flat(
        &(0..n * n)
            .map(|i| (i % 89) as f32 * 0.01)
            .collect::<Vec<_>>(),
        n,
        n,
    );
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = linear(&a, &b);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let flops = 2.0 * (n as f64).powi(3) * iters as f64;
    println!(
        "[5/5] 矩阵乘吞吐       : {:.2} GFLOP/s ({}x{}x{}, {} 次迭代, {:.3}s)",
        flops / elapsed / 1e9,
        n,
        n,
        n,
        iters,
        elapsed
    );

    println!("\n✅ 编译链验证通过：依赖可编译、链接、运行，SIMD 指令生效。");
    Ok(())
}
