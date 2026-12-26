//! 分词器封装：Rust 侧的 tokenizer 加载与编码。
//!
//! 生产环境用 `Tokenizer::from_file` / `from_bytes` 加载 HuggingFace 上导出的
//! `tokenizer.json`（经典 1.0 格式，Llama/Qwen 等已发布模型通用）。
//! 这里内置一个 WordLevel 玩具分词器，让冒烟测试不依赖任何外部模型文件。

use anyhow::{anyhow, Result};
use tokenizers::models::wordlevel::WordLevelBuilder;
use tokenizers::models::ModelWrapper;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::Tokenizer;

/// 构造一个不依赖外部文件的玩具分词器（WordLevel + 空白切分）。
pub fn toy_tokenizer() -> Result<Tokenizer> {
    let mut vocab: ahash::AHashMap<String, u32> = ahash::AHashMap::default();
    for (i, tok) in ["<unk>", "hello", "world", "rust", "llm", "tokenizer"]
        .iter()
        .enumerate()
    {
        vocab.insert(tok.to_string(), i as u32);
    }

    let model = WordLevelBuilder::new()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .map_err(|e| anyhow!("构建 WordLevel 模型失败: {e}"))?;

    let mut tokenizer = Tokenizer::new(ModelWrapper::WordLevel(model));
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Whitespace(Whitespace)));
    Ok(tokenizer)
}

/// 把文本编码成 token id 序列。
pub fn encode_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer
        .encode(text, true)
        .map_err(|e| anyhow!("分词失败 ({text}): {e}"))?;
    Ok(encoding.get_ids().to_vec())
}

/// 从磁盘加载 HuggingFace tokenizer.json。
pub fn load_from_file(path: &str) -> Result<Tokenizer> {
    Tokenizer::from_file(path).map_err(|e| anyhow!("加载 tokenizer.json 失败 ({path}): {e}"))
}

/// 从内存中的 JSON 字节加载 tokenizer.json。
pub fn load_from_bytes(bytes: &[u8]) -> Result<Tokenizer> {
    Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("解析 tokenizer.json 失败: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_known_tokens() {
        let tokenizer = toy_tokenizer().unwrap();
        let ids = encode_ids(&tokenizer, "hello rust llm").unwrap();
        assert_eq!(ids, vec![1, 3, 4]);
    }

    #[test]
    fn vocab_size_is_reported() {
        let tokenizer = toy_tokenizer().unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 6);
    }

    #[test]
    fn loads_tokenizer_json_from_bytes() {
        // 经典 1.0 格式，与 HuggingFace 导出的 tokenizer.json 一致
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2},
                "unk_token": "<unk>"
            }
        }"#;
        let tokenizer = load_from_bytes(json.as_bytes()).unwrap();
        let ids = encode_ids(&tokenizer, "hello world").unwrap();
        assert_eq!(ids, vec![1, 2]);
    }
}
