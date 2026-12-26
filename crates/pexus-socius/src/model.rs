//! Pexus Socius 生成器 LLM：自研字节级 decoder-only Transformer。
//!
//! 词表 = 全部 64×64=4096 个 base64 二字符组合 + BOS(4096) + EOS(4097)。
//! 输入触发 token（BOS），逐 token 自回归输出 base64 编码的权重字节流；
//! 输出序列经 base64 解码后即 Pexus Socius Core GGUF 的完整字节。
//!
//! 用绝对位置编码（pos_emb）使每个输出位置有唯一信号，从而可精确记忆固定长度
//! 的权重字节序列。前向、反向、采样全部用 candle 在 CPU 上完成，无任何脚本代写。

use anyhow::{anyhow, Result};
use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};

use crate::core::{b64_encode, core_bytes, B64_ALPHABET};

pub const PAIR_VOCAB: usize = 4096; // 64 * 64
pub const BOS: u32 = 4096;
#[allow(dead_code)]
pub const EOS: u32 = 4097;
pub const VOCAB: usize = 4098;

#[derive(Debug, Clone)]
pub struct Config {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub max_seq: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            dim: 256,
            n_layers: 4,
            n_heads: 4,
            ffn_dim: 512,
            max_seq: 4096,
        }
    }
}

fn linear(x: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    match x.rank() {
        2 => x.matmul(w),
        3 => x.matmul(&w.broadcast_left(x.dim(0)?)?),
        r => candle_core::bail!("linear 不支持 rank {r}"),
    }
}

fn rms_norm(x: &Tensor, alpha: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    let hidden = x.dim(D::Minus1)?;
    let mean = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden as f64)?;
    let rms = (mean + eps as f64)?.sqrt()?;
    x.broadcast_div(&rms)?.broadcast_mul(alpha)
}

/// candle 0.11 的 get_with_hints 返回 Tensor，需显式转 Var。
fn get_var<S: Into<candle_core::Shape>>(
    vb: &VarBuilder,
    shape: S,
    name: &str,
    init: candle_nn::Init,
) -> Result<Var> {
    let t = vb.get_with_hints(shape, name, init)?;
    Ok(Var::from_tensor(&t)?)
}

struct Layer {
    attn_norm: Var,
    ffn_norm: Var,
    wq: Var,
    wk: Var,
    wv: Var,
    wo: Var,
    w_gate: Var,
    w_up: Var,
    w_down: Var,
}

impl Layer {
    fn new(vb: VarBuilder, c: &Config) -> Result<Self> {
        let kaiming = candle_nn::init::DEFAULT_KAIMING_NORMAL;
        let d = c.dim;
        Ok(Self {
            attn_norm: get_var(&vb, (d,), "attn_norm", candle_nn::init::ONE)?,
            ffn_norm: get_var(&vb, (d,), "ffn_norm", candle_nn::init::ONE)?,
            wq: get_var(&vb, (d, d), "wq", kaiming)?,
            wk: get_var(&vb, (d, d), "wk", kaiming)?,
            wv: get_var(&vb, (d, d), "wv", kaiming)?,
            wo: get_var(&vb, (d, d), "wo", kaiming)?,
            w_gate: get_var(&vb, (d, c.ffn_dim), "w_gate", kaiming)?,
            w_up: get_var(&vb, (d, c.ffn_dim), "w_up", kaiming)?,
            w_down: get_var(&vb, (c.ffn_dim, d), "w_down", kaiming)?,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor, c: &Config) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let nh = c.n_heads;
        let hd = d / nh;
        let xn = rms_norm(x, self.attn_norm.as_tensor(), 1e-5)?;
        let proj = |w: &Var| -> Result<Tensor> {
            Ok(linear(&xn, w.as_tensor())?
                .reshape((b, t, nh, hd))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = proj(&self.wq)?;
        let k = proj(&self.wk)?;
        let v = proj(&self.wv)?;
        let scale = (hd as f64).sqrt();
        let mask = mask.reshape((1, 1, t, t))?;
        let att = (q.matmul(&k.transpose(D::Minus1, D::Minus2)?.contiguous()?)? / scale)?
            .broadcast_add(&mask)?;
        let att = candle_nn::ops::softmax(&att, D::Minus1)?;
        let ctx = att
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, d))?;
        let x = (x + linear(&ctx, self.wo.as_tensor())?)?;

        let xn2 = rms_norm(&x, self.ffn_norm.as_tensor(), 1e-5)?;
        let gate = linear(&xn2, self.w_gate.as_tensor())?;
        let up = linear(&xn2, self.w_up.as_tensor())?;
        let silu = (gate.clone() / (gate.neg()?.exp()? + 1.0)?)?;
        let ffn = linear(&silu.mul(&up)?, self.w_down.as_tensor())?;
        Ok((x + ffn)?)
    }

    /// 单步增量前向（配 KV cache）：输入 [1,1,d]，返回 (输出, 新 k, 新 v)。
    #[allow(dead_code)]
    fn step(
        &self,
        x: &Tensor,
        kc: &Tensor,
        vc: &Tensor,
        c: &Config,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, _, d) = x.dims3()?;
        let nh = c.n_heads;
        let hd = d / nh;
        let xn = rms_norm(x, self.attn_norm.as_tensor(), 1e-5)?;
        let proj = |w: &Var| -> Result<Tensor> {
            Ok(linear(&xn, w.as_tensor())?
                .reshape((b, 1, nh, hd))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = proj(&self.wq)?;
        let k = proj(&self.wk)?;
        let v = proj(&self.wv)?;
        let k_all = Tensor::cat(&[kc, &k], 2)?; // [1, nh, t+1, hd]
        let v_all = Tensor::cat(&[vc, &v], 2)?;
        let scale = (hd as f64).sqrt();
        let att = (q.matmul(&k_all.transpose(D::Minus1, D::Minus2)?.contiguous()?)? / scale)?;
        let att = candle_nn::ops::softmax(&att, D::Minus1)?;
        let ctx = att
            .matmul(&v_all)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, 1, d))?;
        let x = (x + linear(&ctx, self.wo.as_tensor())?)?;

        let xn2 = rms_norm(&x, self.ffn_norm.as_tensor(), 1e-5)?;
        let gate = linear(&xn2, self.w_gate.as_tensor())?;
        let up = linear(&xn2, self.w_up.as_tensor())?;
        let silu = (gate.clone() / (gate.neg()?.exp()? + 1.0)?)?;
        let ffn = linear(&silu.mul(&up)?, self.w_down.as_tensor())?;
        Ok(((x + ffn)?, k_all, v_all))
    }
}

pub struct ByteLM {
    cfg: Config,
    tok_emb: Var,
    pos_emb: Var,
    final_norm: Var,
    layers: Vec<Layer>,
}

fn causal_mask(t: usize, dev: &Device) -> Result<Tensor> {
    let mut m = vec![0.0f32; t * t];
    for i in 0..t {
        for j in (i + 1)..t {
            m[i * t + j] = -1e9;
        }
    }
    Ok(Tensor::from_vec(m, (t, t), dev)?)
}

impl ByteLM {
    fn make(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let kaiming = candle_nn::init::DEFAULT_KAIMING_NORMAL;
        let d = cfg.dim;
        let tok_emb = get_var(&vb, (VOCAB, d), "tok_emb", kaiming)?;
        let pos_emb = get_var(&vb, (cfg.max_seq, d), "pos_emb", kaiming)?;
        let final_norm = get_var(&vb, (d,), "final_norm", candle_nn::init::ONE)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(Layer::new(vb.pp(format!("blk.{i}")), cfg)?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            tok_emb,
            pos_emb,
            final_norm,
            layers,
        })
    }

    /// 先构造模型注册变量，再 vm.load（顺序不可颠倒）。
    pub fn load(path: &std::path::Path, cfg: &Config, dev: &Device) -> Result<(Self, VarMap)> {
        let mut vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, dev);
        let m = Self::make(vb, cfg)?;
        vm.load(path)?;
        Ok((m, vm))
    }

    pub fn new_random(vm: &mut VarMap, cfg: &Config, dev: &Device) -> Result<Self> {
        let vb = VarBuilder::from_varmap(vm, DType::F32, dev);
        Self::make(vb, cfg)
    }

    /// 前向：tokens [b, t]，pos_offset 为窗口起始绝对位置。
    /// 返回 logits [b, t, VOCAB]（weight tying：输出头 = tok_emb^T）。
    pub fn forward(&self, tokens: &Tensor, pos_offset: usize) -> Result<Tensor> {
        let (b, t) = tokens.dims2()?;
        let dev = tokens.device();
        let pos: Vec<u32> = (pos_offset as u32..(pos_offset + t) as u32).collect();
        let pos_t = Tensor::new(pos.as_slice(), dev)?;
        let mut x = (self.tok_emb.as_tensor().embedding(&tokens.flatten_all()?)?
            + self.pos_emb.as_tensor().embedding(&pos_t.flatten_all()?)?)?
        .reshape((b, t, self.cfg.dim))?;
        let mask = causal_mask(t, dev)?;
        for l in &self.layers {
            x = l.forward(&x, &mask, &self.cfg)?;
        }
        let x = rms_norm(&x, self.final_norm.as_tensor(), 1e-5)?;
        let head = self.tok_emb.as_tensor().t()?.contiguous()?;
        Ok(linear(&x, &head)?)
    }

    #[allow(dead_code)]
    pub fn new_cache(&self, dev: &Device) -> Result<KVCache> {
        let nh = self.cfg.n_heads;
        let hd = self.cfg.dim / nh;
        let mut k = Vec::with_capacity(self.cfg.n_layers);
        let mut v = Vec::with_capacity(self.cfg.n_layers);
        for _ in 0..self.cfg.n_layers {
            k.push(Tensor::zeros((1, nh, 0, hd), DType::F32, dev)?);
            v.push(Tensor::zeros((1, nh, 0, hd), DType::F32, dev)?);
        }
        Ok(KVCache { k, v })
    }

    /// 预计算输出头（weight tying：tok_emb^T），生成期间只算一次。
    #[allow(dead_code)]
    pub fn head_matrix(&self) -> Result<Tensor> {
        Ok(self.tok_emb.as_tensor().t()?.contiguous()?)
    }

    /// 单 token 增量前向，严格等价于整序列因果前向的最后一步。
    #[allow(dead_code)]
    pub fn forward_step(
        &self,
        tok: u32,
        pos: usize,
        cache: &mut KVCache,
        head: &Tensor,
    ) -> Result<Tensor> {
        let dev = Device::Cpu;
        let t = Tensor::new(&[tok], &dev)?;
        let p = Tensor::new(&[pos as u32], &dev)?;
        let mut x = (self.tok_emb.as_tensor().embedding(&t)?
            + self.pos_emb.as_tensor().embedding(&p)?)?
        .reshape((1, 1, self.cfg.dim))?;
        for (i, l) in self.layers.iter().enumerate() {
            let (o, k, v) = l.step(&x, &cache.k[i], &cache.v[i], &self.cfg)?;
            cache.k[i] = k;
            cache.v[i] = v;
            x = o;
        }
        let x = rms_norm(&x, self.final_norm.as_tensor(), 1e-5)?;
        Ok(linear(&x, head)?.squeeze(0)?.squeeze(0)?)
    }
}

#[allow(dead_code)]
pub struct KVCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
}

/// 把目标 GGUF 的 base64 串编码成生成器训练 token 序列：[BOS] + pairs。
pub fn target_tokens() -> (Vec<u32>, String, Vec<u8>) {
    let bytes = core_bytes();
    let b64 = b64_encode(&bytes);
    let mut toks = vec![BOS];
    for pair in b64.as_bytes().chunks_exact(2) {
        let c1 = B64_ALPHABET.iter().position(|&x| x == pair[0]).unwrap() as u32;
        let c2 = B64_ALPHABET.iter().position(|&x| x == pair[1]).unwrap() as u32;
        toks.push(c1 * 64 + c2);
    }
    assert_eq!(toks.len() - 1, b64.len() / 2);
    (toks, b64, bytes)
}

/// 与 generate_b64 完全同构的滑窗，但喂真实 token（teacher forcing），
/// 用于区分「滑窗分布不匹配」与「自回归级联误差」。
pub fn teacher_accuracy_sliding(
    m: &ByteLM,
    n_pairs: usize,
    dev: &Device,
) -> Result<(usize, usize)> {
    let (seq, _, _) = target_tokens();
    let win = 128usize;
    let mut ctx: Vec<u32> = vec![BOS];
    let mut ok = 0usize;
    for pos in 0..n_pairs {
        let block_start = (pos / win) * win;
        let inp = Tensor::from_vec(ctx[block_start..].to_vec(), (1, pos + 1 - block_start), dev)?;
        let logits = m.forward(&inp, block_start)?;
        let last = logits
            .squeeze(0)?
            .narrow(0, pos - block_start, 1)?
            .squeeze(0)?;
        let pred = last.argmax(D::Minus1)?.to_scalar::<u32>()? as usize;
        let tgt = seq[pos + 1] as usize;
        if pred == tgt {
            ok += 1;
        }
        ctx.push(seq[pos + 1]); // 关键：喂真实 token
    }
    Ok((ok, n_pairs))
}

/// 块对齐窗口起点：0, win, 2*win, ...，与 generate_b64 的 (pos/win)*win 严格一致。
/// 对 seq.len()=2071, win=128 → 0,128,...,2048（17 窗，覆盖全部 2070 个预测位置）。
pub fn window_starts(seq_len: usize, win: usize) -> Vec<usize> {
    (0..seq_len.saturating_sub(1)).step_by(win).collect()
}

/// teacher forcing 全序列 argmax 精确率诊断（块对齐窗口，与推理严格同构）。
pub fn teacher_accuracy(
    m: &ByteLM,
    win: usize,
    dev: &Device,
) -> Result<(usize, usize, Option<usize>)> {
    let (seq, _, _) = target_tokens();
    let mut ok = 0usize;
    let mut total = 0usize;
    let mut first_err = None;
    for s in window_starts(seq.len(), win) {
        let len = win.min(seq.len() - 1 - s);
        let inp = Tensor::from_vec(seq[s..s + len].to_vec(), (1, len), dev)?;
        let logits = m.forward(&inp, s)?;
        let pred = logits.squeeze(0)?.argmax(D::Minus1)?.to_vec1::<u32>()?;
        for i in 0..len {
            let p = pred[i] as usize;
            let t = seq[s + 1 + i] as usize;
            if p == t {
                ok += 1;
            } else if first_err.is_none() {
                first_err = Some(s + 1 + i);
            }
            total += 1;
        }
    }
    Ok((ok, total, first_err))
}

/// 训练生成器：块对齐 teacher forcing，窗口起点与自回归推理严格同构，
/// 无 EOS padding 污染 loss；绝对位置编码保证每个窗口的数值与推理一致。
pub fn train(
    cfg: &Config,
    steps: usize,
    win: usize,
    batch: usize,
    lr: f64,
    dev: &Device,
) -> Result<(ByteLM, VarMap)> {
    let (seq, _, _) = target_tokens();
    let starts = window_starts(seq.len(), win);
    if starts.is_empty() {
        return Err(anyhow!("序列过短，无法切窗"));
    }
    let mut vm = VarMap::new();
    let m = ByteLM::new_random(&mut vm, cfg, dev)?;
    let mut opt = AdamW::new_lr(vm.all_vars(), lr)?;
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..steps {
        let mut total: Option<Tensor> = None;
        for k in 0..batch {
            let s = starts[(step * batch + k) % starts.len()];
            let len = win.min(seq.len() - 1 - s);
            let xi = Tensor::from_vec(seq[s..s + len].to_vec(), (1, len), dev)?;
            let ti =
                Tensor::from_vec(seq[s + 1..s + 1 + len].to_vec(), (1, len), dev)?.flatten_all()?;
            let logits = m.forward(&xi, s)?;
            let l = candle_nn::loss::cross_entropy(&logits.squeeze(0)?.contiguous()?, &ti)?;
            total = Some(match total {
                None => l,
                Some(acc) => acc.add(&l)?,
            });
        }
        let loss = (total.unwrap() / batch as f64)?;
        let lv = loss.to_scalar::<f32>()?;
        if step == 0 {
            first_loss = lv;
        }
        last_loss = lv;
        let grads: GradStore = loss.backward()?;
        opt.step(&grads)?;
        if step % 200 == 0 || step + 1 == steps {
            println!("[pexus] step {step:>5}/{steps}  loss {lv:.6}");
        }
    }
    println!("[pexus] 训练完成 loss {first_loss:.6} -> {last_loss:.6}");
    let (ok, total, first_err) = teacher_accuracy(&m, win, dev)?;
    println!(
        "[pexus] teacher-forcing 精确 {ok}/{total} ({:.3}%)，首个错误位置 {first_err:?}",
        100.0 * ok as f64 / total as f64
    );
    Ok((m, vm))
}

/// 纯自回归推理：仅输入触发 token BOS，逐 token 输出 base64 字符，无任何后处理。
/// 采用与训练严格同构的块对齐窗口（起点 = pos/128*128，因果注意力上下文完全一致），
/// 内存恒定 O(win)，消除连续滑窗带来的分布不匹配。
pub fn generate_b64(m: &ByteLM, n_b64_chars: usize) -> Result<String> {
    let dev = Device::Cpu;
    let n_pairs = n_b64_chars / 2;
    let win = 128usize;
    let mut ctx: Vec<u32> = vec![BOS];
    let mut out = String::with_capacity(n_b64_chars);
    let (target, _, _) = target_tokens();
    let t0 = std::time::Instant::now();
    for pos in 0..n_pairs {
        let block_start = (pos / win) * win;
        let len = pos + 1 - block_start;
        let inp = Tensor::from_vec(ctx[block_start..].to_vec(), (1, len), &dev)?;
        let logits = m.forward(&inp, block_start)?;
        let last = logits.squeeze(0)?.narrow(0, len - 1, 1)?.squeeze(0)?;
        let id = last.argmax(D::Minus1)?.to_scalar::<u32>()? as usize;
        if id >= PAIR_VOCAB {
            return Err(anyhow!("生成非法 pair token {id} at pos {pos}"));
        }
        out.push(B64_ALPHABET[(id / 64) as usize] as char);
        out.push(B64_ALPHABET[(id % 64) as usize] as char);
        ctx.push(id as u32);
        if (pos + 1) % 256 == 0 || pos + 1 == n_pairs {
            let ok = out
                .as_bytes()
                .chunks_exact(2)
                .enumerate()
                .filter(|(i, p)| {
                    let ti = (target[*i + 1] / 64) as usize;
                    let tj = (target[*i + 1] % 64) as usize;
                    p[0] == B64_ALPHABET[ti] && p[1] == B64_ALPHABET[tj]
                })
                .count();
            println!(
                "[pexus] 生成 {}/{} pair，逐 pair 精确 {}/{} ({:.1}%)，耗时 {:.1}s",
                pos + 1,
                n_pairs,
                ok,
                pos + 1,
                100.0 * ok as f64 / (pos + 1) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_cover_alphabet() {
        let (toks, b64, bytes) = target_tokens();
        assert_eq!(toks[0], BOS);
        assert_eq!(toks.len() - 1, b64.len() / 2);
        assert_eq!(b64.len(), bytes.len() / 3 * 4);
        assert!(toks.iter().all(|&t| (t as usize) < PAIR_VOCAB || t == BOS));
    }
}
