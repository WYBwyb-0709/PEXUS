use llm_weightgen::chat::{load_tokenizer, ChatModel};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let p = Path::new("data/smollm2-135m-q8.gguf");
    let tok = load_tokenizer(p)?;
    for s in [
        "请用Rust写一个函数，计算阶乘",
        "The capital of France is",
        "fn main() { println!(\"hi\"); }",
    ] {
        let ids = tok.encode(s, false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let v: Vec<u32> = ids.get_ids().to_vec();
        let back = tok
            .decode(&v, false)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        println!("输入: {s:?}");
        println!("  token 数: {}", v.len());
        println!("  ids: {:?}", &v[..v.len().min(20)]);
        println!("  解码回: {back:?}");
        println!(
            "  非ASCII字节token占比: {:.2}",
            v.iter().filter(|&&t| t >= 49152 - 256).count() as f32 / v.len() as f32
        );
    }
    // 看 ChatML 完整 prompt 的编码
    let cm_prompt = "<|im_start|>user\n请用Rust写个阶乘函数<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok
        .encode(cm_prompt, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let v: Vec<u32> = ids.get_ids().to_vec();
    println!("\nChatML 中文 prompt ids: {:?}", &v[..v.len().min(30)]);
    let _ = ChatModel::load(p)?;
    Ok(())
}
