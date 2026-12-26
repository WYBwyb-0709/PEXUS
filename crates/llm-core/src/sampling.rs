//! 解码侧采样：temperature + top-k + top-p（nucleus）+ 概率抽样。

use rand::distr::weighted::WeightedIndex;
use rand::distr::Distribution;
use rand::rng;

/// 采样参数。
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    /// 温度：`0.0` 退化为贪心（argmax），越大越发散
    pub temperature: f32,
    /// top-k：只保留概率最高的 k 个 token，`0` 表示不限制
    pub top_k: usize,
    /// top-p（nucleus）：保留累计概率达到该阈值的最小 token 集合，`1.0` 表示不限制
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
        }
    }
}

/// 从 logits 中采样出一个 token 的下标。
///
/// 处理顺序：温度缩放 → softmax → top-k 截断 → top-p 截断 → 按概率抽样。
///
/// # Returns
///
/// logits 为空时返回 `None`。
pub fn sample(logits: &[f32], params: &SamplingParams) -> Option<usize> {
    if logits.is_empty() {
        return None;
    }

    // temperature = 0 → 贪心
    if params.temperature <= 0.0 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        return Some(best);
    }

    let scaled: Vec<f32> = logits.iter().map(|v| v / params.temperature).collect();
    let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scaled.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 {
        return Some(0);
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // top-k 截断：保留 k 个，其余置 0
    if params.top_k > 0 && params.top_k < probs.len() {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &idx in order.iter().skip(params.top_k) {
            probs[idx] = 0.0;
        }
    }

    // top-p 截断：按概率降序累加，超出阈值的后续置 0
    if params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut acc = 0.0f32;
        for (rank, &idx) in order.iter().enumerate() {
            acc += probs[idx];
            if acc >= params.top_p && rank > 0 {
                for &drop in order.iter().skip(rank) {
                    probs[drop] = 0.0;
                }
                break;
            }
        }
    }

    let total: f32 = probs.iter().sum();
    if total <= 0.0 {
        return Some(0);
    }
    for p in probs.iter_mut() {
        *p /= total;
    }

    let idx = WeightedIndex::new(&probs).ok()?.sample(&mut rng());
    Some(idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_at_zero_temperature() {
        let logits = [0.1, 5.0, 0.2];
        for _ in 0..20 {
            assert_eq!(
                sample(
                    &logits,
                    &SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    }
                ),
                Some(1)
            );
        }
    }

    #[test]
    fn top_k_restricts_candidates() {
        let logits = [10.0, 9.0, -50.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
        };
        for _ in 0..50 {
            let idx = sample(&logits, &params).unwrap();
            assert!(idx < 2, "采样越界: {idx}");
        }
    }

    #[test]
    fn empty_logits_returns_none() {
        assert_eq!(sample(&[], &SamplingParams::default()), None);
    }
}
