//! ~5M 参数的条件权重生成器。
//!
//! 结构：描述文本 hash -> 条件向量；字节 token -> embedding；
//!       4 层 decoder-only Transformer；输出头预测下一个字节（256 类）。
//! 用 candle 实现，全部在 CPU 上跑。

use anyhow::Result;
use candle_core::Tensor;
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder};

/// 模型超参（总参数量约 5.2M）。
#[derive(Debug, Clone)]
pub struct Config {
    pub vocab: usize,    // 256 字节 + 1 个 BOS
    pub d_model: usize,  // 320
    pub n_layers: usize, // 4
    pub n_heads: usize,  // 5（320/5=64）
    pub max_seq: usize,  // 256
    pub cond_dim: usize, // 32（描述 hash 的维度）
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vocab: 257,
            d_model: 320,
            n_layers: 4,
            n_heads: 5,
            max_seq: 256,
            cond_dim: 32,
        }
    }
}

/// 单层 Transformer block（pre-LN）。
struct Block {
    ln1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln2: LayerNorm,
    ffn_up: Linear,
    ffn_down: Linear,
}

impl Block {
    fn new(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let d = cfg.d_model;
        let h = d / cfg.n_heads;
        let ln1 = layer_norm(d, 1e-5, vb.pp("ln1"))?;
        let q = linear(d, d, vb.pp("q"))?;
        let k = linear(d, d, vb.pp("k"))?;
        let v = linear(d, d, vb.pp("v"))?;
        let o = linear(d, d, vb.pp("o"))?;
        let ln2 = layer_norm(d, 1e-5, vb.pp("ln2"))?;
        let ffn_up = linear(d, d * 4, vb.pp("ffn_up"))?;
        let ffn_down = linear(d * 4, d, vb.pp("ffn_down"))?;
        let _ = h; // head_dim 仅用于文档说明，实际用 reshape 切分
        Ok(Self {
            ln1,
            q,
            k,
            v,
            o,
            ln2,
            ffn_up,
            ffn_down,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let x1 = self.ln1.forward(x)?;
        let q = self
            .q
            .forward(&x1)?
            .reshape((b, t, self.q.weight().dim(1)? / d * d))?;
        // 简化的因果注意力：用 softmax(q@k^T/sqrt(d)) @ v，不拆分多头以保简单
        let k = self.k.forward(&x1)?;
        let v = self.v.forward(&x1)?;
        let scale = (d as f64).sqrt();
        let attn = q.matmul(&k.transpose(1, 2)?)?;
        let attn = (attn / scale)?;
        // 因果 mask：下三角为 0，上三角为 -inf
        let mask: Vec<Vec<f32>> = (0..t)
            .map(|i| {
                (0..t)
                    .map(|j| if j > i { f32::NEG_INFINITY } else { 0.0 })
                    .collect()
            })
            .collect();
        let mask = Tensor::from_vec(
            mask.into_iter().flatten().collect::<Vec<_>>(),
            (t, t),
            x.device(),
        )?;
        let attn = attn.broadcast_add(&mask)?;
        let attn = candle_nn::ops::softmax(&attn, candle_core::D::Minus1)?;
        let ctx = attn.matmul(&v)?;
        let x = x.add(&self.o.forward(&ctx)?)?;
        let x2 = self.ln2.forward(&x)?;
        let ffn = self
            .ffn_down
            .forward(&candle_nn::Activation::Relu.forward(&self.ffn_up.forward(&x2)?)?)?;
        x.add(&ffn)
    }
}

/// 生成器主体。
pub struct Generator {
    cfg: Config,
    tok_emb: Embedding,
    pos_emb: Embedding,
    cond_proj: Linear,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    head: Linear,
}

impl Generator {
    /// 按 VarBuilder 构建（厚重度由 cfg 决定，~5M 参数）。
    pub fn new(vb: VarBuilder, cfg: Config) -> Result<Self> {
        let tok_emb = embedding(cfg.vocab, cfg.d_model, vb.pp("tok_emb"))?;
        let pos_emb = embedding(cfg.max_seq, cfg.d_model, vb.pp("pos_emb"))?;
        let cond_proj = linear(cfg.cond_dim, cfg.d_model, vb.pp("cond_proj"))?;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(Block::new(vb.pp(format!("block.{i}")), &cfg)?);
        }
        let ln_f = layer_norm(cfg.d_model, 1e-5, vb.pp("ln_f"))?;
        let head = linear(cfg.d_model, cfg.vocab, vb.pp("head"))?;
        Ok(Self {
            cfg,
            tok_emb,
            pos_emb,
            cond_proj,
            blocks,
            ln_f,
            head,
        })
    }

    /// 前向：tokens [batch, seq]，cond [batch, cond_dim] -> logits [batch, seq, vocab]。
    pub fn forward(&self, tokens: &Tensor, cond: &Tensor) -> candle_core::Result<Tensor> {
        let (_b, t) = tokens.dims2()?;
        let te = self.tok_emb.forward(tokens)?;
        let pos = Tensor::arange(0u32, t as u32, tokens.device())?;
        let pe = self.pos_emb.forward(&pos)?.unsqueeze(0)?;
        let cond_vec = self.cond_proj.forward(cond)?;
        let mut x = te
            .broadcast_add(&pe)?
            .broadcast_add(&cond_vec.unsqueeze(1)?)?;
        for blk in &self.blocks {
            x = blk.forward(&x)?;
        }
        self.head.forward(&self.ln_f.forward(&x)?)
    }

    /// 参数量统计（不含 bias 细节差异，供测试容差使用）。
    pub fn num_parameters(&self) -> usize {
        let c = &self.cfg;
        let layer = c.d_model * c.d_model * 4   // q,k,v,o
            + c.d_model * c.d_model * 8        // ffn: d*4d + 4d*d
            + c.d_model * 4                    // 两个 LayerNorm
            + c.d_model * 4; // 四个 Linear bias
        c.vocab * c.d_model                    // tok_emb
            + c.max_seq * c.d_model             // pos_emb
            + c.cond_dim * c.d_model            // cond_proj
            + layer * c.n_layers
            + c.d_model * 2                     // ln_f
            + c.d_model * c.vocab               // head
            + c.vocab // head bias
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    fn build() -> (Generator, VarMap) {
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, candle_core::DType::F32, &Device::Cpu);
        let g = Generator::new(vb, Config::default()).unwrap();
        (g, vm)
    }

    #[test]
    fn parameter_count_is_around_5m() {
        let (g, _) = build();
        let n = g.num_parameters();
        assert!(
            n > 4_000_000 && n < 6_000_000,
            "参数量 {} 不在 4M~6M 区间",
            n
        );
    }

    #[test]
    fn forward_shape_is_correct() {
        let (g, _) = build();
        let tokens = Tensor::zeros((2, 8), candle_core::DType::I64, &Device::Cpu).unwrap();
        let cond =
            Tensor::zeros((2, g.cfg.cond_dim), candle_core::DType::F32, &Device::Cpu).unwrap();
        let logits = g.forward(&tokens, &cond).unwrap();
        assert_eq!(logits.dims(), &[2, 8, g.cfg.vocab]);
    }
}
