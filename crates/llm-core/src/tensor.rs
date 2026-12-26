//! Transformer 基础算子：矩阵乘、softmax、RMSNorm。
//!
//! 刻意使用显式循环而非 ndarray 的广播算子：LLM 热路径需要能精确控制
//! 内存布局与 SIMD 友好的访问顺序，后续换成手写 SIMD 内核时改动面最小。

use ndarray::Array2;

/// 二维张量（行 × 列），行优先存储。
pub type Tensor2 = Array2<f32>;

/// 线性层：`x @ w`，`w` 形状为 `[in_features, out_features]`。
///
/// # Panics
///
/// 当 `x` 的列数与 `w` 的行数不匹配时 panic。
pub fn linear(x: &Tensor2, w: &Tensor2) -> Tensor2 {
    assert_eq!(
        x.ncols(),
        w.nrows(),
        "维度不匹配: x 是 {}x{}, w 是 {}x{}",
        x.nrows(),
        x.ncols(),
        w.nrows(),
        w.ncols()
    );
    x.dot(w)
}

/// 数值稳定的行 softmax：先减去行最大值再取指数，避免 f32 溢出。
pub fn softmax(logits: &Tensor2) -> Tensor2 {
    let (rows, cols) = logits.dim();
    let mut out = Array2::<f32>::zeros((rows, cols));

    for r in 0..rows {
        let mut max = f32::NEG_INFINITY;
        for c in 0..cols {
            max = max.max(logits[[r, c]]);
        }
        let mut sum = 0.0f32;
        for c in 0..cols {
            let e = (logits[[r, c]] - max).exp();
            out[[r, c]] = e;
            sum += e;
        }
        if sum > 0.0 {
            for c in 0..cols {
                out[[r, c]] /= sum;
            }
        }
    }
    out
}

/// RMSNorm（LLaMA 系模型的标准归一化）：
/// `y = x / sqrt(mean(x^2) + eps)`
pub fn rms_norm(x: &Tensor2, eps: f32) -> Tensor2 {
    let (rows, cols) = x.dim();
    let mut out = Array2::<f32>::zeros((rows, cols));

    for r in 0..rows {
        let mut sum_sq = 0.0f32;
        for c in 0..cols {
            sum_sq += x[[r, c]] * x[[r, c]];
        }
        let scale = 1.0 / ((sum_sq / cols as f32) + eps).sqrt();
        for c in 0..cols {
            out[[r, c]] = x[[r, c]] * scale;
        }
    }
    out
}

/// 从行主序的扁平数组构造张量，便于从权重文件（safetensors）加载。
pub fn from_flat(values: &[f32], rows: usize, cols: usize) -> Tensor2 {
    assert_eq!(
        values.len(),
        rows * cols,
        "数据长度 {} 与形状 {}x{} 不符",
        values.len(),
        rows,
        cols
    );
    Array2::from_shape_vec((rows, cols), values.to_vec()).expect("形状校验已通过")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_rows_sum_to_one() {
        let logits = from_flat(&[1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0], 2, 3);
        let probs = softmax(&logits);
        for r in 0..probs.nrows() {
            let sum: f32 = (0..probs.ncols()).map(|c| probs[[r, c]]).sum();
            assert!((sum - 1.0).abs() < 1e-5, "第 {r} 行和为 {sum}");
        }
        // 大数值不溢出：三个相等的大 logit 应得到均匀分布
        for c in 0..3 {
            assert!(
                (probs[[1, c]] - 1.0 / 3.0).abs() < 1e-5,
                "第 1 行第 {c} 列 = {}，应为 1/3",
                probs[[1, c]]
            );
        }
        // 第一行单调递增
        assert!(probs[[0, 0]] < probs[[0, 1]] && probs[[0, 1]] < probs[[0, 2]]);
    }

    #[test]
    fn rms_norm_is_scale_invariant() {
        let x = from_flat(&[1.0, 2.0, 3.0, 4.0], 1, 4);
        let y = rms_norm(&x, 1e-6);
        let rms: f32 = (0..4).map(|c| y[[0, c]] * y[[0, c]]).sum::<f32>() / 4.0;
        assert!((rms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn linear_shapes() {
        let x = from_flat(&[1.0, 2.0, 3.0, 4.0], 2, 2);
        let w = from_flat(&[1.0, 0.0, 0.0, 1.0], 2, 2);
        let y = linear(&x, &w);
        assert_eq!(y.dim(), (2, 2));
        assert!((y[[0, 0]] - 1.0).abs() < 1e-6);
        assert!((y[[1, 1]] - 4.0).abs() < 1e-6);
    }
}
