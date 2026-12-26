//! 对话封装：从 GGUF 还原官方 tokenizer，按 ChatML 组装 prompt，
//! 调用 llama 推理生成文本。让"能正常讲话"可用且可验证。

use std::path::Path;

use anyhow::{anyhow, Result};
use candle_core::quantized::gguf_file;
use candle_core::quantized::tokenizer::TokenizerFromGguf;
use tokenizers::Tokenizer;

use crate::llama::Llama;

/// 一个可直接对话的模型：权重 + tokenizer。
pub struct ChatModel {
    pub model: Llama,
    pub tokenizer: Tokenizer,
    /// 结束符 id：优先 <|im_end|>（Qwen2/SmolLM2 ChatML），回退 <|endoftext|>，再回退 2。
    pub eos: u32,
}

impl ChatModel {
    /// 从同一个 GGUF 同时加载权重与 tokenizer。
    pub fn load(path: &Path) -> Result<Self> {
        let model = Llama::load(path)?;
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let ct = gguf_file::Content::read(&mut f)
            .map_err(|e| anyhow!("读取 GGUF tokenizer 失败: {e}"))?;
        let mut tokenizer =
            Tokenizer::from_gguf(&ct).map_err(|e| anyhow!("还原 tokenizer 失败: {e}"))?;
        // 自研 GGUF 的 ByteLevel 训练配置为 add_prefix_space=false；
        // candle 的 from_gguf 对 pre="gpt2" 固定用默认 true，需按显式标志覆盖，
        // 保证推理编码与语料编码逐 id 一致（否则 prompt 前多出 Ġ token 造成分布错位）。
        if let Some(flag) = ct.metadata.get("selfbuilt.bytelevel.add_prefix_space") {
            if !flag.to_bool().unwrap_or(true) {
                let pt: tokenizers::pre_tokenizers::PreTokenizerWrapper =
                    tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, true)
                        .into();
                tokenizer.with_pre_tokenizer(Some(pt));
                tokenizer.with_post_processor(None::<tokenizers::processors::PostProcessorWrapper>);
            }
        }
        let eos = tokenizer
            .token_to_id("<|im_end|>")
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(2);
        Ok(Self {
            model,
            tokenizer,
            eos,
        })
    }

    /// 把用户消息渲染成 SmolLM2 的 ChatML prompt。
    /// 注意：135M 小模型会复述 system 里的 "You are a helpful assistant"，
    /// 因此默认（system=None）不插入 system 消息，实测回复更自然。
    pub fn render_prompt(user: &str, system: Option<&str>) -> String {
        match system.filter(|s| !s.is_empty()) {
            Some(sys) => format!(
                "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            ),
            None => format!(
                "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            ),
        }
    }

    /// 编码文本为 token id（不加 special token——模板里已显式写了）。
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("编码失败: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// 解码 token id 为文本（跳过 special token）。
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow!("解码失败: {e}"))
    }

    /// 对话生成：输入用户消息，返回 assistant 的回复文本。
    pub fn chat(
        &self,
        user: &str,
        system: Option<&str>,
        max_new: usize,
        temperature: Option<f32>,
        seed: u64,
    ) -> Result<String> {
        let prompt = Self::render_prompt(user, system);
        let ids = self.encode(&prompt)?;
        let ctx_len = self.model.cfg.context.min(1024); // 实测用 1024 上下文，省内存
        let avail = ctx_len.saturating_sub(ids.len());
        let n = max_new.min(avail);
        // 前 2 个 token 屏蔽 eos，防止小模型过早结束对话
        let generated = self
            .model
            .generate_with_eos(&ids, n, temperature, seed, 2, self.eos)?;
        let end = generated
            .iter()
            .position(|&t| t == self.eos)
            .unwrap_or(generated.len());
        self.decode(&generated[..end])
    }

    /// 纯文本续写（不走 chat 模板），用于语言建模验证。
    pub fn complete(&self, prompt: &str, max_new: usize, seed: u64) -> Result<String> {
        let ids = self.encode(prompt)?;
        let generated =
            self.model
                .generate_with_eos(&ids, max_new, Some(0.0), seed, 0, self.eos)?;
        let end = generated
            .iter()
            .position(|&t| t == self.eos)
            .unwrap_or(generated.len());
        self.decode(&generated[..end])
    }
}

/// 仅加载 tokenizer（不加载权重），用于检查分词。
pub fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let ct = gguf_file::Content::read(&mut f).map_err(|e| anyhow!("读取 GGUF 失败: {e}"))?;
    Tokenizer::from_gguf(&ct).map_err(|e| anyhow!("还原 tokenizer 失败: {e}"))
}

/// tokenizer 往返一致性 + ChatML 模板 + 真实生成的可读性验证。
#[cfg(test)]
mod tests {
    use super::*;

    fn gguf_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/smollm2-135m-q8.gguf")
    }

    #[test]
    fn tokenizer_roundtrip() {
        if !gguf_path().exists() {
            return;
        }
        let tok = load_tokenizer(&gguf_path()).unwrap();
        let text = "Once upon a time, there was a little robot who loved Rust.";
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        assert!(ids.len() > 5, "分词过少: {ids:?}");
        let back = tok.decode(&ids, true).unwrap();
        assert_eq!(back.trim(), text.trim(), "解码不一致: {back:?}");
        // ChatML special token 必须是单 token（否则模板会被切碎）
        assert_eq!(tok.token_to_id("<|im_start|>"), Some(1));
        assert_eq!(tok.token_to_id("<|im_end|>"), Some(2));
    }

    #[test]
    fn chatml_template_is_wellformed() {
        let p = ChatModel::render_prompt("Hello?", Some("Be brief."));
        assert!(p.contains("<|im_start|>system\nBe brief.<|im_end|>"));
        assert!(p.contains("<|im_start|>user\nHello?<|im_end|>"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        // 默认不带 system：避免 135M 小模型复述 "You are a helpful assistant"
        let p2 = ChatModel::render_prompt("Hello?", None);
        assert!(p2.starts_with("<|im_start|>user\n"));
        assert!(!p2.contains("<|im_start|>system"));
    }

    /// 续写（语言建模）能力：这是"能正常讲话"的核心证据。
    #[test]
    fn complete_produces_readable_continuation() {
        if !gguf_path().exists() {
            return;
        }
        let cm = ChatModel::load(&gguf_path()).unwrap();
        let out = cm.complete("The capital of France is", 24, 42).unwrap();
        println!("[complete] {out:?}");
        assert!(
            out.to_ascii_lowercase().contains("paris"),
            "应续写出 Paris: {out:?}"
        );
    }

    /// 对话能力：小模型回复质量有限，但必须是可读文本（非乱码/非 system 复述）。
    #[test]
    fn chat_generates_readable_text() {
        if !gguf_path().exists() {
            return;
        }
        let cm = ChatModel::load(&gguf_path()).unwrap();
        let reply = cm
            .chat("What is the capital of France?", None, 24, Some(0.0), 7)
            .unwrap();
        println!("[chat] {reply:?}");
        let letters = reply.chars().filter(|c| c.is_ascii_alphabetic()).count();
        assert!(letters >= 3, "生成不像文本: {reply:?}");
        assert!(
            !reply.contains("You are a helpful"),
            "不应复述 system: {reply:?}"
        );
    }
}
