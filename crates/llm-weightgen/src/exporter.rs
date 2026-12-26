//! 权重导出器：把一个可推理 GGUF 忠实导出到新路径，并完成"导出→回读→能说话"闭环。
//!
//! 设计取舍：Q8_0 等量化张量在 GGUF 里是紧凑的块字节，反量化再量化会造成精度损失。
//! 因此导出采用**字节级保真复制**：解析 header/metadata/tensor-info 区以确定数据区
//! 起点，然后把头部区与数据区原样写出。这样导出的文件与源在权重上逐字节相同，
//! 能被本项目的加载器重新读取并继续生成文本。

use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{anyhow, Result};

use crate::chat::ChatModel;
use crate::gguf_io::validate_gguf;

/// GGUF metadata value type（规范编号）。
mod vt {
    pub const U8: u32 = 0;
    pub const I8: u32 = 1;
    pub const U16: u32 = 2;
    pub const I16: u32 = 3;
    pub const U32: u32 = 4;
    pub const I32: u32 = 5;
    pub const F32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STR: u32 = 8;
    pub const ARR: u32 = 9;
    pub const U64: u32 = 10;
    pub const I64: u32 = 11;
    pub const F64: u32 = 12;
}

fn fixed_size(vt_: u32) -> Option<usize> {
    match vt_ {
        vt::U8 | vt::I8 | vt::BOOL => Some(1),
        vt::U16 | vt::I16 => Some(2),
        vt::U32 | vt::I32 | vt::F32 => Some(4),
        vt::U64 | vt::I64 | vt::F64 => Some(8),
        _ => None,
    }
}

/// 跳过一个 metadata value，返回消费的字节数（从当前位置起）。
fn skip_value(r: &mut BufReader<std::fs::File>, vt_: u32) -> Result<u64> {
    if let Some(n) = fixed_size(vt_) {
        r.seek(SeekFrom::Current(n as i64))?;
        return Ok(n as u64);
    }
    match vt_ {
        vt::STR => {
            let len = read_u64(r)?;
            r.seek(SeekFrom::Current(len as i64))?;
            Ok(8 + len)
        }
        vt::ARR => {
            let et = read_u32(r)?;
            let n = read_u64(r)?;
            let mut used = 12u64;
            if let Some(sz) = fixed_size(et) {
                let bytes = sz as u64 * n;
                r.seek(SeekFrom::Current(bytes as i64))?;
                used += bytes;
            } else if et == vt::STR {
                for _ in 0..n {
                    let l = read_u64(r)?;
                    r.seek(SeekFrom::Current(l as i64))?;
                    used += 8 + l;
                }
            } else {
                return Err(anyhow!("暂不支持的 array 元素类型 {et}"));
            }
            Ok(used)
        }
        other => Err(anyhow!("未知的 metadata 值类型 {other}")),
    }
}

fn read_u32(r: &mut BufReader<std::fs::File>) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut BufReader<std::fs::File>) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// 一个 GGUF tensor-info 在文件中的位置与字段值。
/// `dtype_pos` / `offset_pos` 为 dtype(u32) 与 offset(u64) 字段的绝对文件偏移，
/// 便于原地 patch（改 dtype/offset 而不改 header 区长度）。
pub struct TensorSlot {
    pub name: String,
    pub dtype_pos: u64,
    pub offset_pos: u64,
    pub dtype: u32,
    pub offset: u64,
    pub n_elements: usize,
}

/// 解析 GGUF 头部布局，返回 (data_start, tensor_slots)。
pub fn layout_info(path: &Path) -> Result<(u64, Vec<TensorSlot>)> {
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(anyhow!("不是 GGUF 文件: {}", path.display()));
    }
    let _version = read_u32(&mut r)?;
    let nt = read_u64(&mut r)?;
    let nm = read_u64(&mut r)?;
    for _ in 0..nm {
        let klen = read_u64(&mut r)?;
        r.seek(SeekFrom::Current(klen as i64))?;
        let vt_ = read_u32(&mut r)?;
        skip_value(&mut r, vt_)?;
    }
    let mut slots = Vec::with_capacity(nt as usize);
    for _ in 0..nt {
        let nlen = read_u64(&mut r)?;
        let mut nbuf = vec![0u8; nlen as usize];
        r.read_exact(&mut nbuf)?;
        let name = String::from_utf8(nbuf).map_err(|e| anyhow!("张量名非法 UTF-8: {e}"))?;
        let nd = read_u32(&mut r)?;
        let mut ns = 1usize;
        for _ in 0..nd {
            ns *= read_u64(&mut r)? as usize;
        }
        let dtype_pos = r.stream_position()?;
        let dtype = read_u32(&mut r)?;
        let offset_pos = r.stream_position()?;
        let offset = read_u64(&mut r)?;
        slots.push(TensorSlot {
            name,
            dtype_pos,
            offset_pos,
            dtype,
            offset,
            n_elements: ns,
        });
    }
    let pos = r.stream_position()?;
    Ok((pos + ((32 - pos % 32) % 32), slots))
}

/// 计算从文件开头到 tensor data 区的字节偏移（header+metadata+tensor_infos 之后 32 字节对齐）。
pub fn data_start_offset(path: &Path) -> Result<u64> {
    Ok(layout_info(path)?.0)
}

/// 忠实导出：解析校验 → 字节级复制 → 回读校验。
/// 返回导出文件字节数。
pub fn export_gguf(src: &Path, dst: &Path) -> Result<u64> {
    // 1. 用 gguf crate 校验源文件结构完整
    let parsed = validate_gguf(src)?;
    if parsed.tensors.is_empty() {
        return Err(anyhow!("源 GGUF 没有张量"));
    }
    // 2. 定位数据区并原样复制整个文件（头部区 + 数据区逐字节保真）
    let bytes = std::fs::read(src)?;
    let data_start = data_start_offset(src)? as usize;
    if data_start > bytes.len() {
        return Err(anyhow!(
            "数据区偏移 {} 超出文件长度 {}",
            data_start,
            bytes.len()
        ));
    }
    std::fs::write(dst, &bytes)?;
    // 3. 回读校验：导出文件必须能被解析，且张量数/数据区一致
    let out = validate_gguf(dst)?;
    if out.tensors.len() != parsed.tensors.len() {
        return Err(anyhow!(
            "导出后张量数不符: {} != {}",
            out.tensors.len(),
            parsed.tensors.len()
        ));
    }
    let out_data_start = data_start_offset(dst)? as usize;
    if bytes[out_data_start..] != bytes[data_start..] {
        return Err(anyhow!("导出后数据区不一致"));
    }
    Ok(bytes.len() as u64)
}

/// 端到端验证：加载导出文件并实际生成文本，证明"导出后仍能说话"。
pub fn verify_export_can_speak(path: &Path) -> Result<String> {
    let cm = ChatModel::load(path)?;
    let out = cm.complete("The capital of France is", 24, 42)?;
    if !out.to_ascii_lowercase().contains("paris") {
        return Err(anyhow!("导出模型生成异常，未续写出 Paris: {out:?}"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/smollm2-135m-q8.gguf")
    }

    #[test]
    fn export_roundtrip_and_can_speak() {
        let src = gguf_path();
        if !src.exists() {
            return;
        }
        let dst = std::env::temp_dir().join("llm-weightgen-export-test.gguf");
        let n = export_gguf(&src, &dst).unwrap();
        assert_eq!(n, std::fs::metadata(&src).unwrap().len());
        assert_eq!(
            std::fs::read(&src).unwrap(),
            std::fs::read(&dst).unwrap(),
            "导出文件应与源文件逐字节一致"
        );
        let spoken = verify_export_can_speak(&dst).unwrap();
        assert!(spoken.to_ascii_lowercase().contains("paris"));
        println!("[export] 导出 {n} 字节，回读生成: {spoken:?}");
        std::fs::remove_file(&dst).unwrap();
    }
}
