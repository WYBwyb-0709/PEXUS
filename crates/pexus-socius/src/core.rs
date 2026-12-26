//! Pexus Socius 协议核心：目标权重（Pexus Socius Core）的确定性构造、base64 编解码与加载验证。
//!
//! 协议（详见 PROTOCOL.md）：
//!   1. LLM 输出 = 完整权重文件字节流的 base64 编码（仅字符，无解释/代码/空白/前后缀）。
//!   2. 权重格式 = GGUF v3，F16 little-endian，llama 架构。
//!   3. 文件 schema（张量名 / GGUF dims / 元素数 / 数据类型）：
//!        token_embd.weight       [8, 16]   F16   (candle reverse -> [16, 8])
//!        blk.0.attn_norm.weight  [8]       F16
//!        blk.0.ffn_norm.weight   [8]       F16
//!        blk.0.attn_q.weight     [8, 8]    F16
//!        blk.0.attn_k.weight     [8, 8]    F16
//!        blk.0.attn_v.weight     [8, 8]    F16
//!        blk.0.attn_output.weight [8, 8]    F16
//!        blk.0.ffn_gate.weight   [8, 16]   F16
//!        blk.0.ffn_up.weight     [8, 16]   F16
//!        blk.0.ffn_down.weight   [16, 8]   F16
//!        output_norm.weight      [8]       F16
//!        output.weight           [8, 16]   F16
//!      线性层 data 为 [out, in] 行主序（candle reverse dims 后按 [out,in] 解释，
//!      QMatMul 计算 x @ w^T，与 tiny.rs::export_gguf 的锁定布局一致）。
//!   4. 停止条件：输出固定长度 4*N/3 个 base64 字符后停止（N 为 3 的倍数，无 '=' 填充）。
//!   5. 验证：base64 解码 -> 写文件 -> SHA256 -> llm_weightgen::llama::Llama::load -> forward。

use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};
use gguf::GGMLType;
use half::f16;
use llm_weightgen::gguf_io::{write_gguf, MetaValue, OutputTensor};
use llm_weightgen::llama::Llama;
use sha2::{Digest, Sha256};

pub const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// 确定性 xorshift64 伪随机源，保证 Core 权重字节完全可复现。
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// [-0.1, 0.1] 的小权重，保证前向数值有限稳定。
    fn weight(&mut self) -> f16 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        f16::from_f32((u as f32 - 0.5) * 0.2)
    }
}

fn f16_bytes(vals: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn rand_f16(rng: &mut Rng, n: usize) -> Vec<u8> {
    let vals: Vec<f16> = (0..n).map(|_| rng.weight()).collect();
    f16_bytes(&vals)
}

fn ones_f16(n: usize) -> Vec<u8> {
    f16_bytes(&vec![f16::from_f32(1.0); n])
}

/// 确定性构造 Pexus Socius Core 的完整 GGUF 字节流。
/// 末尾补零使总字节数为 3 的倍数（无 base64 '=' 填充，使 2-char token 词表完备）。
pub fn core_bytes() -> Vec<u8> {
    let mut rng = Rng::new(0x50455855535F534F); // "PEXUS_SO"
    let d = 8usize;
    let ffn = 16usize;
    let v = 16usize;

    // 线性层 data 按 [out, in] 行主序，dims 填 [in, out]
    let mut tensors = vec![
        OutputTensor {
            name: "token_embd.weight".into(),
            dimensions: vec![d as u64, v as u64], // reverse -> [v, d]
            dtype: GGMLType::F16,
            data: rand_f16(&mut rng, v * d), // [v, d] 行主序
        },
        OutputTensor {
            name: "blk.0.attn_norm.weight".into(),
            dimensions: vec![d as u64],
            dtype: GGMLType::F16,
            data: ones_f16(d),
        },
        OutputTensor {
            name: "blk.0.ffn_norm.weight".into(),
            dimensions: vec![d as u64],
            dtype: GGMLType::F16,
            data: ones_f16(d),
        },
    ];
    for name in [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
    ] {
        tensors.push(OutputTensor {
            name: format!("blk.0.{name}"),
            dimensions: vec![d as u64, d as u64],
            dtype: GGMLType::F16,
            data: rand_f16(&mut rng, d * d), // [out=d, in=d]
        });
    }
    for name in ["ffn_gate.weight", "ffn_up.weight"] {
        tensors.push(OutputTensor {
            name: format!("blk.0.{name}"),
            dimensions: vec![d as u64, ffn as u64], // reverse -> [ffn, d]
            dtype: GGMLType::F16,
            data: rand_f16(&mut rng, ffn * d), // [out=ffn, in=d]
        });
    }
    tensors.push(OutputTensor {
        name: "blk.0.ffn_down.weight".into(),
        dimensions: vec![ffn as u64, d as u64], // reverse -> [d, ffn]
        dtype: GGMLType::F16,
        data: rand_f16(&mut rng, d * ffn), // [out=d, in=ffn]
    });
    tensors.push(OutputTensor {
        name: "output_norm.weight".into(),
        dimensions: vec![d as u64],
        dtype: GGMLType::F16,
        data: ones_f16(d),
    });
    tensors.push(OutputTensor {
        name: "output.weight".into(),
        dimensions: vec![d as u64, v as u64], // reverse -> [v, d]
        dtype: GGMLType::F16,
        data: rand_f16(&mut rng, v * d), // [out=v, in=d]
    });

    let meta = vec![
        (
            "general.architecture".into(),
            MetaValue::String("llama".into()),
        ),
        (
            "general.name".into(),
            MetaValue::String("Pexus Socius Core".into()),
        ),
        ("llama.vocab_size".into(), MetaValue::Uint32(v as u32)),
        ("llama.context_length".into(), MetaValue::Uint32(32)),
        ("llama.embedding_length".into(), MetaValue::Uint32(d as u32)),
        ("llama.block_count".into(), MetaValue::Uint32(1)),
        (
            "llama.feed_forward_length".into(),
            MetaValue::Uint32(ffn as u32),
        ),
        ("llama.attention.head_count".into(), MetaValue::Uint32(2)),
        ("llama.attention.head_count_kv".into(), MetaValue::Uint32(2)),
        ("llama.rope.dimension_count".into(), MetaValue::Uint32(4)),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            MetaValue::Float32(1e-5),
        ),
        ("llama.rope.freq_base".into(), MetaValue::Float32(10000.0)),
    ];

    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let uniq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!(
        "pexus_socius_core_build_{}_{}.gguf",
        std::process::id(),
        uniq
    ));
    write_gguf(&tmp, &tensors, &meta).expect("写 Core GGUF 失败");
    let mut bytes = std::fs::read(&tmp).expect("读 Core GGUF 失败");
    let _ = std::fs::remove_file(&tmp);
    while bytes.len() % 3 != 0 {
        bytes.push(0);
    }
    bytes
}

/// 标准 base64 编码（无换行）。N 为 3 的倍数时无 '=' 填充。
pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_val(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// 严格 base64 解码：任何非法字符或长度错误都报错（协议要求只输出编码字符）。
pub fn b64_decode(s: &str) -> Result<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 4 != 0 {
        return Err(anyhow!("base64 长度非 4 的倍数: {}", b.len()));
    }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for c in b.chunks_exact(4) {
        let v0 = b64_val(c[0]).ok_or_else(|| anyhow!("非法 base64 字符 {}", c[0] as char))?;
        let v1 = b64_val(c[1]).ok_or_else(|| anyhow!("非法 base64 字符 {}", c[1] as char))?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if c[2] != b'=' {
            let v2 = b64_val(c[2]).ok_or_else(|| anyhow!("非法 base64 字符 {}", c[2] as char))?;
            out.push((((v1 & 0x0f) << 4) | (v2 >> 2)) as u8);
            if c[3] != b'=' {
                let v3 =
                    b64_val(c[3]).ok_or_else(|| anyhow!("非法 base64 字符 {}", c[3] as char))?;
                out.push((((v2 & 0x03) << 6) | v3) as u8);
            }
        }
    }
    Ok(out)
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("{:x}", h.finalize())
}

/// 协议验收：写文件 -> SHA256 -> 加载 -> 跑一次真实前向推理。
/// 返回 (sha256, 前向 logits 摘要)。
pub fn verify_bytes(bytes: &[u8], path: &std::path::Path) -> Result<(String, String)> {
    std::fs::write(path, bytes)?;
    let sha = sha256_hex(bytes);
    let model = Llama::load(path).map_err(|e| anyhow!("加载失败: {e}"))?;
    let dev = Device::Cpu;
    let toks = Tensor::from_vec(vec![1u32, 2, 3, 4u32], (1, 4), &dev)?;
    let logits = model.forward(&toks).map_err(|e| anyhow!("前向失败: {e}"))?;
    let dims = logits.dims().to_vec();
    let flat = logits.flatten_all()?.to_vec1::<f32>()?;
    let finite = flat.iter().all(|x| x.is_finite());
    let max = flat.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = flat.iter().copied().fold(f32::INFINITY, f32::min);
    if !finite {
        return Err(anyhow!("前向 logits 含非有限值"));
    }
    let top = flat
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, v)| format!("argmax={i} val={v:.5}"))
        .unwrap_or_default();
    Ok((
        sha,
        format!("logits shape={dims:?} finite=true min={min:.5} max={max:.5} {top}"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b64_roundtrip() {
        let data = core_bytes();
        assert_eq!(data.len() % 3, 0);
        let s = b64_encode(&data);
        assert!(!s.contains('='));
        assert_eq!(s.len(), data.len() / 3 * 4);
        assert_eq!(b64_decode(&s).unwrap(), data);
        assert!(b64_decode("abc!").is_err());
    }

    #[test]
    fn core_gguf_loads_and_runs_forward() {
        let data = core_bytes();
        let p = std::env::temp_dir().join("pexus_core_test.gguf");
        let (sha, summary) = verify_bytes(&data, &p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(sha.len(), 64);
        assert!(summary.contains("finite=true"), "{summary}");
    }
}
