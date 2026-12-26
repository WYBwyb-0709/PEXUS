//! 批量生成：一次加载 GGUF，处理 JSONL 里所有 prompt，输出生成文本。
//! 输入每行: {"id":"...", "prompt":"...", "max_new":N, "seed":S}
//! 输出每行: {"id":"...", "text":"..."}
use anyhow::Result;
use llm_weightgen::chat::ChatModel;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Req {
    id: String,
    prompt: String,
    #[serde(default = "def_max")]
    max_new: usize,
    #[serde(default = "def_seed")]
    seed: u64,
    #[serde(default)]
    mode: String,
    #[serde(default)]
    temperature: Option<f32>,
}
fn def_max() -> usize {
    128
}
fn def_seed() -> u64 {
    42
}

#[derive(Serialize)]
struct Out {
    id: String,
    text: String,
}

fn main() -> Result<()> {
    let model_arg = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/qwen/qwen2.5-coder-0.5b-q8.gguf".into());
    eprintln!("[batch] 加载模型一次: {model_arg}");
    let chat = ChatModel::load(Path::new(&model_arg))?;
    eprintln!("[batch] 模型已加载，开始批量生成");

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Req = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[batch] 跳过坏行: {e}");
                continue;
            }
        };
        // mode=chat 走 ChatML 模板（与 SFT 训练口径一致）；否则纯续写
        let text = if req.mode == "chat" {
            chat.chat(&req.prompt, None, req.max_new, req.temperature, req.seed)?
        } else {
            chat.complete(&req.prompt, req.max_new, req.seed)?
        };
        let o = Out { id: req.id, text };
        serde_json::to_writer(&mut out, &o)?;
        out.write_all(b"\n")?;
        n += 1;
        if n.is_multiple_of(20) {
            eprintln!(
                "[batch] 已完成 {n} 条，用时 {:.1}s",
                t0.elapsed().as_secs_f64()
            );
        }
    }
    eprintln!(
        "[batch] 完成 {n} 条，总用时 {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
