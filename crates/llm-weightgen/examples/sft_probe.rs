//! 验证：可训练模型与推理模型 logits 一致 + 训练 loss 真实下降。
use candle_core::Tensor;
use candle_nn::{AdamW, Optimizer};
use llm_weightgen::{llama::Llama, sft::TrainableLlama};
use std::path::Path;

fn main() {
    let p = Path::new("data/smollm2-135m-q8.gguf");
    // 1. 加载两个模型
    let infer = Llama::load(p).unwrap();
    let train = TrainableLlama::load(p).unwrap();
    let dev = train.device.clone();

    // 2. 同一序列对比 logits
    let ids: Vec<u32> = vec![1, 361, 743, 315, 406, 290, 338, 271];
    let t = Tensor::new(ids.as_slice(), &dev)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let logits_infer = infer.forward(&t).unwrap(); // [1,seq,vocab]
    let logits_train = train
        .forward(&Tensor::new(ids.as_slice(), &dev).unwrap())
        .unwrap(); // [seq,vocab]
    let a = logits_infer.squeeze(0).unwrap();
    let diff = a
        .sub(&logits_train)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    println!("[对齐] 推理版 vs 可训练版 logits 最大差 = {diff:.5} (量化误差级别)");
    // 3. 训练 20 步（固定同一段 token，观察 loss 下降 = 优化器真的在工作）
    let vars = train.vars();
    println!("[训练] 可训练参数张量数 = {}", vars.len());
    let mut opt = AdamW::new_lr(vars, 1e-4).unwrap();
    let seq = 64usize;
    // 用一段真实文本 token：重复一个短句让它可记忆
    let base: Vec<u32> = vec![1, 361, 743, 315, 406, 290, 338, 271, 314, 325, 346, 411];
    let ids_train: Vec<u32> = (0..seq).map(|i| base[i % base.len()]).collect();
    let toks = Tensor::new(ids_train.as_slice(), &dev).unwrap();
    let target = Tensor::new(
        (1..=seq)
            .map(|i| ids_train[i % seq])
            .collect::<Vec<_>>()
            .as_slice(),
        &dev,
    )
    .unwrap();
    for step in 0..20 {
        let logits = train.forward(&toks).unwrap(); // [seq,vocab]
        let loss = candle_nn::loss::cross_entropy(&logits, &target).unwrap();
        opt.backward_step(&loss).unwrap();
        if step % 5 == 0 || step == 19 {
            println!(
                "[训练] step {step:>2} loss {:.4}",
                loss.to_scalar::<f32>().unwrap()
            );
        }
    }
}
