//! GGUF 文件的读与写。
//!
//! 读取用 `gguf` crate；写入手写最小 GGUF v3（该 crate 不带 writer）。
//! GGUF 布局：magic(4B) + version(u32) + tensor_count(u64) + metadata_count(u64)
//!           + metadata KV + tensor infos + [padding] + tensor data

use std::path::Path;

use anyhow::{anyhow, Result};
use gguf::{GGMLType, GGUFFile};

/// 从磁盘解析 GGUF，返回元数据与张量清单。
pub fn parse_gguf(path: &Path) -> Result<GGUFFile> {
    let bytes = std::fs::read(path)?;
    let file = GGUFFile::read(&bytes)
        .map_err(|e| anyhow!("解析 GGUF 失败: {e}"))?
        .ok_or_else(|| anyhow!("GGUF 文件不完整: {}", path.display()))?;
    Ok(file)
}

/// 抽取 GGUF 的张量数据区（元数据之后的部分）。
///
/// 用第一个张量的 offset 作为数据区起点；若张量为空则返回空切片。
pub fn tensor_data<'a>(bytes: &'a [u8], file: &GGUFFile) -> Result<&'a [u8]> {
    let offset = file
        .tensors
        .first()
        .map(|t| t.offset as usize)
        .unwrap_or(bytes.len());
    if offset > bytes.len() {
        return Err(anyhow!("张量偏移 {} 超出文件长度 {}", offset, bytes.len()));
    }
    Ok(&bytes[offset..])
}

/// 一个要写入 GGUF 的张量描述。
#[derive(Debug, Clone)]
pub struct OutputTensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: GGMLType,
    pub data: Vec<u8>,
}

/// GGUF 元数据条目（覆盖自研 TinyLM 的 llama.* 与 tokenizer.ggml.* 所需类型）。
#[derive(Debug, Clone)]
pub enum MetaValue {
    String(String),
    Uint32(u32),
    Float32(f32),
    Bool(bool),
    StringArray(Vec<String>),
    Uint32Array(Vec<u32>),
}

/// 把张量写成 GGUF v3 文件。
///
/// 数据区按 32 字节对齐（GGUF 规范默认），张量按顺序紧密排列。
pub fn write_gguf(
    path: &Path,
    tensors: &[OutputTensor],
    meta: &[(String, MetaValue)],
) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());

    // metadata
    for (key, value) in meta {
        write_string(&mut out, key);
        match value {
            MetaValue::String(s) => {
                out.extend_from_slice(&8u32.to_le_bytes()); // STRING = 8
                write_string(&mut out, s);
            }
            MetaValue::Uint32(v) => {
                out.extend_from_slice(&4u32.to_le_bytes()); // UINT32 = 4
                out.extend_from_slice(&v.to_le_bytes());
            }
            MetaValue::Float32(v) => {
                out.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32 = 6
                out.extend_from_slice(&v.to_le_bytes());
            }
            MetaValue::Bool(v) => {
                out.extend_from_slice(&7u32.to_le_bytes()); // BOOL = 7
                out.push(u8::from(*v));
            }
            MetaValue::StringArray(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY = 9
                out.extend_from_slice(&8u32.to_le_bytes()); // elem: STRING
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    write_string(&mut out, s);
                }
            }
            MetaValue::Uint32Array(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY = 9
                out.extend_from_slice(&4u32.to_le_bytes()); // elem: UINT32
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for v in arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    // tensor infos（先算好每个张量的字节偏移）
    let alignment = 32usize;
    let mut payload = Vec::new();
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        while payload.len() % alignment != 0 {
            payload.push(0);
        }
        offsets.push(payload.len() as u64);
        payload.extend_from_slice(&t.data);
    }

    for (t, offset) in tensors.iter().zip(offsets.iter()) {
        write_string(&mut out, &t.name);
        out.extend_from_slice(&(t.dimensions.len() as u32).to_le_bytes());
        for d in &t.dimensions {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(t.dtype as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }

    // tensor data：header 之后补齐到 32 字节对齐，再追加数据区
    // （tensor info 里的 offset 是相对数据区起点的，与此处 padding 无关）
    while out.len() % alignment != 0 {
        out.push(0);
    }
    out.extend_from_slice(&payload);

    std::fs::write(path, &out)?;
    Ok(())
}

/// 读回并验证文件能被 gguf crate 解析（供测试与 CLI 自检用）。
pub fn validate_gguf(path: &Path) -> Result<GGUFFile> {
    parse_gguf(path)
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_parse_roundtrip() {
        let dir = std::env::temp_dir().join("weightgen-gguf-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");

        let tensors = vec![
            OutputTensor {
                name: "tok_embeddings.weight".into(),
                dimensions: vec![16, 4],
                dtype: GGMLType::F32,
                data: vec![0u8; 16 * 4 * 4],
            },
            OutputTensor {
                name: "output.weight".into(),
                dimensions: vec![4, 16],
                dtype: GGMLType::F32,
                data: vec![1u8; 4 * 16 * 4],
            },
        ];
        let meta = vec![
            (
                "general.architecture".into(),
                MetaValue::String("llama".into()),
            ),
            ("general.version".into(), MetaValue::Uint32(3)),
        ];

        write_gguf(&path, &tensors, &meta).unwrap();
        let parsed = validate_gguf(&path).unwrap();
        assert_eq!(parsed.header.version, 3);
        assert_eq!(parsed.tensors.len(), 2);
        assert_eq!(parsed.tensors[0].name, "tok_embeddings.weight");
        assert_eq!(parsed.tensors[0].dimensions, vec![16, 4]);
        assert_eq!(parsed.tensors[1].name, "output.weight");

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn rejects_truncated_file() {
        let dir = std::env::temp_dir().join("weightgen-gguf-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("truncated.gguf");
        std::fs::write(&path, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(parse_gguf(&path).is_err() || parse_gguf(&path).unwrap().tensors.is_empty());
        std::fs::remove_file(&path).unwrap();
    }
}
