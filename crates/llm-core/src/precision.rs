//! 低精度数值：f16 往返 + 对称 int8 量化。
//!
//! 权重从 bf16/fp16 降到 int8 是推理侧最有效的省显存手段，
//! 这里提供最小可用的量化/反量化实现作为后续量化内核的基准。

use half::f16;

use crate::tensor::Tensor2;

/// f32 -> f16 -> f32 往返，用于评估精度损失。
///
/// # Examples
///
/// ```
/// use half::f16;
///
/// let x = 1.234_5_f32;
/// let y = f16::from_f32(x).to_f32();
/// assert!((x - y).abs() < 1e-3);
/// ```
pub fn f16_roundtrip(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

/// 对称 int8 量化结果：每行一个缩放因子。
#[derive(Debug, Clone)]
pub struct QuantizedI8 {
    /// 行主序的量化数据
    pub data: Vec<i8>,
    /// 每行的缩放因子 `scale = max(|row|) / 127`
    pub scales: Vec<f32>,
    /// 原始形状 (rows, cols)
    pub shape: (usize, usize),
}

/// 对称 int8 量化（逐行）。
///
/// # Panics
///
/// 行内全为 0 时缩放因子取 `1.0`，避免除零。
pub fn quantize_i8(x: &Tensor2) -> QuantizedI8 {
    let (rows, cols) = x.dim();
    let mut data = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows);

    for r in 0..rows {
        let mut max_abs = 0.0f32;
        for c in 0..cols {
            max_abs = max_abs.max(x[[r, c]].abs());
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales.push(scale);
        for c in 0..cols {
            data.push((x[[r, c]] / scale).round().clamp(-127.0, 127.0) as i8);
        }
    }

    QuantizedI8 {
        data,
        scales,
        shape: (rows, cols),
    }
}

/// int8 反量化回 f32。
pub fn dequantize_i8(q: &QuantizedI8) -> Tensor2 {
    let (rows, cols) = q.shape;
    let mut out = ndarray::Array2::<f32>::zeros((rows, cols));
    for r in 0..rows {
        let scale = q.scales[r];
        for c in 0..cols {
            out[[r, c]] = q.data[r * cols + c] as f32 * scale;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::from_flat;

    #[test]
    fn int8_roundtrip_error_is_bounded() {
        let x = from_flat(&[0.5, -0.25, 1.0, -0.9], 2, 2);
        let q = quantize_i8(&x);
        let y = dequantize_i8(&q);
        for r in 0..2 {
            for c in 0..2 {
                let err = (x[[r, c]] - y[[r, c]]).abs();
                assert!(err < 0.01, "误差 {err} 过大");
            }
        }
    }

    #[test]
    fn f16_keeps_about_three_decimal_digits() {
        let x = 0.1_f32;
        assert!((f16_roundtrip(x) - x).abs() < 1e-3);
    }
}
