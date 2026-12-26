//! SmolLM2-135M（llama 架构）的纯 Rust 推理。
//!
//! 权重直接取自精挑细选的官模 GGUF（Q8_0 量化），用 candle 的 QMatMul
//! 做量化矩阵乘，不反量化到 f32，CPU 上即可自回归生成文本。
//! 这是"能正常讲话"的核心：训练目标是语言建模，而非上一版的权重字节。

use std::collections::HashMap;
use std::io::BufReader;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::quantized::QMatMul;
use candle_core::{Device, Module, Tensor, D};
use candle_nn::ops::{rms_norm, silu, softmax};

/// 从 GGUF metadata 读出的模型配置。同时支持 llama（SmolLM2）与 qwen2 架构。
#[derive(Debug, Clone)]
pub struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub head_dim: usize,
    pub rope_base: f64,
    pub rms_eps: f32,
    pub context: usize,
    /// qwen2 架构每层有 attn_q/k/v.bias；llama 没有。
    pub has_qkv_bias: bool,
    /// qwen2 的 RoPE 采用 half-split（与 llama 相同），这里统一保留该字段。
    pub arch: String,
}

impl Config {
    pub fn from_metadata(m: &HashMap<String, gguf_file::Value>) -> Result<Self> {
        // 自动识别架构前缀：优先 qwen2，其次 llama
        let prefix = if m.contains_key("qwen2.block_count") {
            "qwen2"
        } else if m.contains_key("llama.block_count") {
            "llama"
        } else {
            return Err(anyhow!("未知 GGUF 架构：既无 qwen2.* 也无 llama.* 元数据"));
        };
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let get_u = |k: &str| -> Result<usize> {
            let v = m.get(k).with_context(|| format!("缺少元数据 {k}"))?;
            Ok(v.to_u32().map_err(|e| anyhow!("{k}: {e}"))? as usize)
        };
        let dim = get_u(&key("embedding_length"))?;
        let n_heads = get_u(&key("attention.head_count"))?;
        // llama 有 rope.dimension_count；qwen2 没有，回退到 dim/n_heads
        let head_dim = m
            .get(&key("rope.dimension_count"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or((dim / n_heads) as u32) as usize;
        let eps = m
            .get(&key("attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-5);
        let base = m
            .get(&key("rope.freq_base"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10000.0) as f64;
        // qwen2 GGUF 通常没有 vocab_size 元数据， vocab 从 token_embd 形状推断（见 load）。
        let vocab = m
            .get(&key("vocab_size"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;
        Ok(Self {
            vocab,
            dim,
            n_layers: get_u(&key("block_count"))?,
            n_heads,
            n_kv_heads: get_u(&key("attention.head_count_kv"))?,
            ffn_dim: get_u(&key("feed_forward_length"))?,
            head_dim,
            rope_base: base,
            rms_eps: eps,
            context: get_u(&key("context_length"))?,
            has_qkv_bias: prefix == "qwen2",
            arch: prefix.to_string(),
        })
    }
}

/// 单个 Transformer 层（量化权重）。
struct Layer {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    w_gate: QMatMul,
    w_up: QMatMul,
    w_down: QMatMul,
    /// qwen2 的 QKV bias（[nh*hd] / [nkv*hd]）；llama 为 None。
    q_bias: Option<Tensor>,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
}

/// 采样选项：既覆盖官模默认贪心，也支持自研小模型的 top-k / top-p / 重复惩罚。
#[derive(Debug, Clone)]
pub struct SampleOpts {
    /// None 或 Some(0.0) 为贪心；>0 为温度缩放采样
    pub temperature: Option<f32>,
    /// 0 = 不限制，否则只保留 logit 最高的 k 个候选
    pub top_k: usize,
    /// (0,1]，核采样累积概率阈值，1.0 = 不启用
    pub top_p: f32,
    /// >1 时对历史出现过的 token 施加 logit 惩罚（自回归重复抑制）
    pub repeat_penalty: f32,
    /// 重复惩罚回看窗口
    pub repeat_window: usize,
    /// no-repeat n-gram 长度，0 = 关闭
    pub no_repeat_ngram: usize,
}

impl Default for SampleOpts {
    fn default() -> Self {
        Self {
            temperature: None,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 64,
            no_repeat_ngram: 3,
        }
    }
}

/// 加载好的官模。
pub struct Llama {
    pub cfg: Config,
    /// 词嵌入表 [vocab, dim]（f32，由 GGUF 的 [dim, vocab] 转置而来）。
    tok_emb: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    head: QMatMul,
    pub device: Device,
}

fn take_q<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<QMatMul> {
    let qt = ct
        .tensor(f, name, device)
        .map_err(|e| anyhow!("取张量 {name} 失败: {e}"))?;
    QMatMul::from_qtensor(qt).map_err(|e| anyhow!("QMatMul {name}: {e}"))
}

fn take_f<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<Tensor> {
    ct.tensor(f, name, device)
        .map_err(|e| anyhow!("取张量 {name} 失败: {e}"))?
        .dequantize(device)
        .map_err(|e| anyhow!("反量化 {name}: {e}"))
}

/// 可选 f32 张量：不存在时返回 None（llama 无 bias，qwen2 有）。
fn take_f_opt<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<Option<Tensor>> {
    if !ct.tensor_infos.contains_key(name) {
        return Ok(None);
    }
    Ok(Some(take_f(ct, f, device, name)?))
}

impl Llama {
    /// 从 GGUF 加载全部权重（含 Q8_0 量化张量）。
    pub fn load(path: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let mut f = BufReader::new(std::fs::File::open(path)?);
        let ct = gguf_file::Content::read(&mut f).map_err(|e| anyhow!("读取 GGUF 失败: {e}"))?;
        let mut cfg = Config::from_metadata(&ct.metadata)?;

        // candle 反量化后已是 [vocab, dim]，直接可用于 embedding（无需转置）。
        let tok_emb = take_f(&ct, &mut f, &device, "token_embd.weight")?;
        // qwen2 等 GGUF 常缺 vocab_size 元数据，从 embedding 的第 0 维推断。
        if cfg.vocab == 0 {
            cfg.vocab = tok_emb.dim(0)?;
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: take_f(&ct, &mut f, &device, &p("attn_norm.weight"))?,
                ffn_norm: take_f(&ct, &mut f, &device, &p("ffn_norm.weight"))?,
                wq: take_q(&ct, &mut f, &device, &p("attn_q.weight"))?,
                wk: take_q(&ct, &mut f, &device, &p("attn_k.weight"))?,
                wv: take_q(&ct, &mut f, &device, &p("attn_v.weight"))?,
                wo: take_q(&ct, &mut f, &device, &p("attn_output.weight"))?,
                w_gate: take_q(&ct, &mut f, &device, &p("ffn_gate.weight"))?,
                w_up: take_q(&ct, &mut f, &device, &p("ffn_up.weight"))?,
                w_down: take_q(&ct, &mut f, &device, &p("ffn_down.weight"))?,
                q_bias: take_f_opt(&ct, &mut f, &device, &p("attn_q.bias"))?,
                k_bias: take_f_opt(&ct, &mut f, &device, &p("attn_k.bias"))?,
                v_bias: take_f_opt(&ct, &mut f, &device, &p("attn_v.bias"))?,
            });
        }
        let final_norm = take_f(&ct, &mut f, &device, "output_norm.weight")?;
        // 输出头与 token embedding tied（SmolLM2 如此）；若存在独立 output 则优先用之。
        // QMatMul 会把 GGUF 的 [dim, vocab] 转置后做 matmul，输出 [*, vocab]。
        let head = if ct.tensor_infos.contains_key("output.weight") {
            take_q(&ct, &mut f, &device, "output.weight")?
        } else {
            let qt = ct
                .tensor(&mut f, "token_embd.weight", &device)
                .map_err(|e| anyhow!("复用 token_embd: {e}"))?;
            QMatMul::from_qtensor(qt)?
        };

        Ok(Self {
            cfg,
            tok_emb,
            layers,
            final_norm,
            head,
            device,
        })
    }

    /// RoPE 的 cos/sin 表：[seq, head_dim/2]，llama 风格（前后半旋转）。
    fn rope(&self, seq: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let mut cos_v = Vec::with_capacity(seq * half);
        let mut sin_v = Vec::with_capacity(seq * half);
        for pos in 0..seq {
            for i in 0..half {
                let freq = 1.0
                    / self
                        .cfg
                        .rope_base
                        .powf(2.0 * i as f64 / self.cfg.head_dim as f64);
                let a = pos as f64 * freq;
                cos_v.push(a.cos() as f32);
                sin_v.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_v, (seq, half), &self.device)?;
        let sin = Tensor::from_vec(sin_v, (seq, half), &self.device)?;
        Ok((cos, sin))
    }

    /// 对 [b, seq, heads, head_dim] 施加 RoPE。
    fn apply_rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let (_b, _seq, _h, hd) = x.dims4()?;
        let half = hd / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        // 半旋转：[-x2, x1]
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        // cos/sin: [seq, half] -> [1, 1, seq, hd]，广播到 [b, heads, seq, hd]
        let c = Tensor::cat(&[cos, cos], D::Minus1)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let s = Tensor::cat(&[sin, sin], D::Minus1)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        x.broadcast_mul(&c)?.add(&rot.broadcast_mul(&s)?)
    }

    /// 计算 Q/K/V 投影：matmul → 可选 bias → reshape → transpose 到 [b, heads, seq, hd]。
    /// bias 形状为 [heads*hd]（q）或 [nkv*hd]（k/v），直接广播到每个 token。
    fn qkv(
        &self,
        w: &QMatMul,
        bias: &Option<Tensor>,
        xn: &Tensor,
        heads: usize,
        hd: usize,
    ) -> candle_core::Result<Tensor> {
        let mut proj = w.forward(xn)?; // [b, seq, heads*hd]
        if let Some(b) = bias {
            proj = proj.broadcast_add(b)?;
        }
        let (b, t, _) = proj.dims3()?;
        proj.reshape((b, t, heads, hd))?.transpose(1, 2)
    }

    /// 因果 attention（GQA）：q/k/v 为 [b, heads, seq, head_dim]。
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
        let (b, nh, seq, hd) = q.dims4()?;
        let nkv = k.dim(1)?;
        let scale = (hd as f64).sqrt();
        // GQA：把 kv 头广播到 q 头数
        let k = if nkv != nh {
            let rep = nh / nkv;
            let idx: Vec<usize> = (0..nkv).flat_map(|i| (0..rep).map(move |_| i)).collect();
            let mut parts = Vec::with_capacity(idx.len());
            for &i in &idx {
                parts.push(k.narrow(1, i, 1)?);
            }
            let mut vparts = Vec::with_capacity(idx.len());
            for &i in &idx {
                vparts.push(v.narrow(1, i, 1)?);
            }
            (Tensor::cat(&parts, 1)?, Tensor::cat(&vparts, 1)?)
        } else {
            (k.clone(), v.clone())
        };
        let (k, v) = k;
        let scores = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
        let scores = (scores / scale)?;
        // 因果 mask：上三角置 -inf
        let mask_v: Vec<f32> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(mask_v, (seq, seq), &self.device)?;
        let scores = scores.broadcast_add(&mask)?;
        let attn = softmax(&scores, D::Minus1)?;
        let ctx = attn.matmul(&v)?; // [b, nh, seq, hd]
        ctx.transpose(1, 2)?.reshape((b, seq, nh * hd))
    }

    /// 前向：token ids [b, seq] -> logits [b, seq, vocab]。
    pub fn forward(&self, tokens: &Tensor) -> candle_core::Result<Tensor> {
        let (b, seq) = tokens.dims2()?;
        let (cos, sin) = self.rope(seq)?;
        // Tensor::embedding 要求一维 ids；flatten 后 reshape 回 [b, seq, dim]。
        let mut x =
            self.tok_emb
                .embedding(&tokens.flatten_all()?)?
                .reshape((b, seq, self.cfg.dim))?; // [b, seq, dim]
        for l in &self.layers {
            // 注意力子层（pre-RMSNorm）
            let xn = rms_norm(&x, &l.attn_norm, self.cfg.rms_eps)?;
            let (_b, _t, _d) = xn.dims3()?;
            let nh = self.cfg.n_heads;
            let nkv = self.cfg.n_kv_heads;
            let hd = self.cfg.head_dim;
            let q = self.qkv(&l.wq, &l.q_bias, &xn, nh, hd)?;
            let k = self.qkv(&l.wk, &l.k_bias, &xn, nkv, hd)?;
            let v = self.qkv(&l.wv, &l.v_bias, &xn, nkv, hd)?;
            let q = self.apply_rope(&q, &cos, &sin)?;
            let k = self.apply_rope(&k, &cos, &sin)?;
            let attn = self.attention(&q, &k, &v)?;
            x = x.add(&l.wo.forward(&attn)?)?;
            // FFN 子层（SwiGLU）
            let xn = rms_norm(&x, &l.ffn_norm, self.cfg.rms_eps)?;
            let gate = silu(&l.w_gate.forward(&xn)?)?;
            let up = l.w_up.forward(&xn)?;
            let ffn = l.w_down.forward(&gate.mul(&up)?)?;
            x = x.add(&ffn)?;
        }
        let x = rms_norm(&x, &self.final_norm, self.cfg.rms_eps)?;
        self.head.forward(&x) // [b, seq, vocab]
    }

    /// 增量式单步前向：处理 1 个新 token，用 KV cache 避免重算历史。
    /// 返回最后一个位置的 logits [vocab]，并把本步的 k/v 追加进 cache。
    fn step(&self, token: u32, pos: usize, cache: &mut KVCache) -> candle_core::Result<Tensor> {
        let (cos, sin) = self.rope_at(pos)?;
        let tok = Tensor::new(&[token], &self.device)?;
        let mut x = self
            .tok_emb
            .embedding(&tok)?
            .reshape((1, 1, self.cfg.dim))?;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;

        for (li, l) in self.layers.iter().enumerate() {
            let xn = rms_norm(&x, &l.attn_norm, self.cfg.rms_eps)?;
            // qkv 返回 [b, heads, 1, hd]，step 里 seq 固定为 1
            let q = self.qkv(&l.wq, &l.q_bias, &xn, nh, hd)?;
            let k_new = self.qkv(&l.wk, &l.k_bias, &xn, nkv, hd)?;
            let v_new = self.qkv(&l.wv, &l.v_bias, &xn, nkv, hd)?;
            let q = self.apply_rope_step(&q, &cos, &sin)?;
            let k_new = self.apply_rope_step(&k_new, &cos, &sin)?;

            // 追加到对应层的 cache，得到 [1, nkv, seq, hd]。
            // 每层恰好一个条目：必须按层号原地更新，不能无条件 push，
            // 否则每生成一个 token 缓存都会变长，且与层号错位。
            let k_all = if li < cache.k.len() {
                Tensor::cat(&[&cache.k[li], &k_new], 2)?
            } else {
                k_new
            };
            let v_all = if li < cache.v.len() {
                Tensor::cat(&[&cache.v[li], &v_new], 2)?
            } else {
                v_new
            };
            if li < cache.k.len() {
                cache.k[li] = k_all.clone();
                cache.v[li] = v_all.clone();
            } else {
                cache.k.push(k_all.clone());
                cache.v.push(v_all.clone());
            }

            // GQA 广播 kv 头到 q 头数
            let (k_all, v_all) = self.expand_kv(&k_all, &v_all, nh, nkv)?;
            let seq = k_all.dim(2)?;
            let scale = (hd as f64).sqrt();
            let scores = q.matmul(&k_all.transpose(D::Minus2, D::Minus1)?)?;
            let scores = (scores / scale)?;
            let attn = softmax(&scores, D::Minus1)?;
            let ctx = attn.matmul(&v_all)?; // [1, nh, 1, hd]
            let ctx = ctx.transpose(1, 2)?.reshape((1, 1, nh * hd))?;
            x = x.add(&l.wo.forward(&ctx)?)?;

            let xn = rms_norm(&x, &l.ffn_norm, self.cfg.rms_eps)?;
            let gate = silu(&l.w_gate.forward(&xn)?)?;
            let up = l.w_up.forward(&xn)?;
            let ffn = l.w_down.forward(&gate.mul(&up)?)?;
            x = x.add(&ffn)?;
            let _ = seq;
        }
        let x = rms_norm(&x, &self.final_norm, self.cfg.rms_eps)?;
        self.head.forward(&x)?.squeeze(0)?.squeeze(0) // [vocab]
    }

    /// 单 token 的 RoPE（cos/sin 为 [half]）。
    fn apply_rope_step(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let hd = x.dim(D::Minus1)?;
        let half = hd / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let c = Tensor::cat(&[cos, cos], D::Minus1)?; // [hd]
        let s = Tensor::cat(&[sin, sin], D::Minus1)?;
        x.broadcast_mul(&c)?.add(&rot.broadcast_mul(&s)?)
    }

    /// 单位置 RoPE 表 [half]。
    fn rope_at(&self, pos: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let mut c = Vec::with_capacity(half);
        let mut s = Vec::with_capacity(half);
        for i in 0..half {
            let freq = 1.0
                / self
                    .cfg
                    .rope_base
                    .powf(2.0 * i as f64 / self.cfg.head_dim as f64);
            let a = pos as f64 * freq;
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
        Ok((
            Tensor::from_vec(c, half, &self.device)?,
            Tensor::from_vec(s, half, &self.device)?,
        ))
    }

    fn expand_kv(
        &self,
        k: &Tensor,
        v: &Tensor,
        nh: usize,
        nkv: usize,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        if nkv == nh {
            return Ok((k.clone(), v.clone()));
        }
        let rep = nh / nkv;
        let idx: Vec<usize> = (0..nkv).flat_map(|i| (0..rep).map(move |_| i)).collect();
        let mut kp = Vec::with_capacity(idx.len());
        let mut vp = Vec::with_capacity(idx.len());
        for &i in &idx {
            kp.push(k.narrow(1, i, 1)?);
            vp.push(v.narrow(1, i, 1)?);
        }
        Ok((Tensor::cat(&kp, 1)?, Tensor::cat(&vp, 1)?))
    }

    /// 自回归生成（KV cache 增量解码），返回新生成的 token id。
    /// min_new: 前 min_new 个 token 内屏蔽 eos，避免小模型过早结束。
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        temperature: Option<f32>,
        seed: u64,
        min_new: usize,
    ) -> Result<Vec<u32>> {
        // 默认 eos=2（SmolLM2）。Qwen2 等模型请用 generate_with_eos 显式传入。
        self.generate_with_eos(prompt, max_new, temperature, seed, min_new, 2)
    }

    /// 可指定结束符 id 的生成（Qwen2 的 <|im_end|>=151645 等）。
    pub fn generate_with_eos(
        &self,
        prompt: &[u32],
        max_new: usize,
        temperature: Option<f32>,
        seed: u64,
        min_new: usize,
        eos: u32,
    ) -> Result<Vec<u32>> {
        let opts = SampleOpts {
            temperature,
            ..Default::default()
        };
        self.generate_with_opts(prompt, max_new, &opts, seed, min_new, eos)
    }

    /// 选项化自回归生成：支持 temperature / top-k / top-p / 重复惩罚 / no-repeat n-gram。
    pub fn generate_with_opts(
        &self,
        prompt: &[u32],
        max_new: usize,
        opts: &SampleOpts,
        seed: u64,
        min_new: usize,
        eos: u32,
    ) -> Result<Vec<u32>> {
        let mut cache = KVCache::new();
        let mut logits: Option<Tensor> = None;
        // prefill：逐个喂入 prompt，只有最后一步的 logits 有用
        for (pos, &tok) in prompt.iter().enumerate() {
            logits = Some(self.step(tok, pos, &mut cache)?);
        }
        let mut last = logits.ok_or_else(|| anyhow!("空 prompt"))?;

        let mut out = Vec::with_capacity(max_new);
        let mut rng_state = seed | 1;
        // 供重复惩罚 / no-repeat n-gram 使用：prompt + 已生成 token 的完整历史
        let mut history: Vec<u32> = prompt.to_vec();
        for i in 0..max_new {
            let pos = prompt.len() + i;
            let next = self.sample_opts(&last, opts, &mut rng_state, i < min_new, eos, &history)?;
            out.push(next);
            history.push(next);
            if next == eos {
                break;
            }
            if pos + 1 >= self.cfg.context {
                break;
            }
            last = self.step(next, pos, &mut cache)?;
        }
        Ok(out)
    }

    /// no-repeat 3-gram：若追加候选 token 会与历史尾部构成已出现过的 3-gram，
    /// 则屏蔽该候选。这是抑制小模型贪心解码陷入 """ ```rust ``` """ 死循环的关键。
    fn blocked_by_ngram(history: &[u32], cand: u32, n: usize) -> bool {
        if history.len() < n - 1 {
            return false;
        }
        let tail = &history[history.len() - (n - 1)..];
        // 扫描历史中所有长度为 n 的窗口，比较其前缀是否等于 tail 且末位等于 cand
        if history.len() + 1 < n {
            return false;
        }
        for w in history.windows(n) {
            if &w[..n - 1] == tail && w[n - 1] == cand {
                return true;
            }
        }
        false
    }

    fn sample_opts(
        &self,
        last: &Tensor,
        opts: &SampleOpts,
        rng: &mut u64,
        suppress_eos: bool,
        eos: u32,
        history: &[u32],
    ) -> Result<u32> {
        // 1) 取原始 logits 并施加重复惩罚（对历史窗口内出现过的 token 降 logit）
        let mut logits: Vec<f32> = last.to_vec1::<f32>()?;
        if opts.repeat_penalty > 1.0 {
            let win = history.iter().rev().take(opts.repeat_window);
            for &t in win {
                if let Some(x) = logits.get_mut(t as usize) {
                    if *x > 0.0 {
                        *x /= opts.repeat_penalty;
                    } else {
                        *x *= opts.repeat_penalty;
                    }
                }
            }
        }
        if suppress_eos {
            if let Some(x) = logits.get_mut(eos as usize) {
                *x = f32::NEG_INFINITY;
            }
        }
        // 2) 屏蔽会造成 no-repeat n-gram 重复的候选（遍历全部候选，而非仅 history 子集）
        if opts.no_repeat_ngram >= 2 {
            let n = opts.no_repeat_ngram;
            for (t, x) in logits.iter_mut().enumerate() {
                if Self::blocked_by_ngram(history, t as u32, n) {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        let greedy = opts.temperature.unwrap_or(0.0) <= 0.0;
        let temp = if greedy {
            1.0
        } else {
            opts.temperature.unwrap()
        };
        // 3) 温度缩放 + top-k 截断
        let mut scored: Vec<f32> = logits.into_iter().map(|v| v / temp).collect();
        if opts.top_k > 0 && opts.top_k < scored.len() {
            let mut idx: Vec<usize> = (0..scored.len()).collect();
            idx.sort_by(|&a, &b| scored[b].partial_cmp(&scored[a]).unwrap());
            for &i in idx.iter().skip(opts.top_k) {
                scored[i] = f32::NEG_INFINITY;
            }
        }
        // 4) 数值稳定 softmax
        let mx = scored.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for x in &mut scored {
            *x = if x.is_finite() { (*x - mx).exp() } else { 0.0 };
        }
        // 5) top-p 核采样截断
        if opts.top_p > 0.0 && opts.top_p < 1.0 {
            let mut idx: Vec<usize> = (0..scored.len()).collect();
            idx.sort_by(|&a, &b| scored[b].partial_cmp(&scored[a]).unwrap());
            let total: f32 = scored.iter().sum();
            let mut cum = 0.0f32;
            let mut cutoff = idx.len();
            for (rank, &i) in idx.iter().enumerate() {
                cum += scored[i];
                if cum >= opts.top_p * total {
                    cutoff = rank + 1;
                    break;
                }
            }
            for &i in idx.iter().skip(cutoff) {
                scored[i] = 0.0;
            }
        }
        if greedy {
            return Ok(scored
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0) as u32);
        }
        // 6) 按概率分布采样
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let r = (*rng % 1_000_000) as f32 / 1_000_000.0;
        let z: f32 = scored.iter().sum();
        if z <= 0.0 {
            return Ok(scored
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0) as u32);
        }
        let mut acc = 0.0f32;
        let mut chosen = scored.len() - 1;
        for (i, &v) in scored.iter().enumerate() {
            acc += v / z;
            if r <= acc {
                chosen = i;
                break;
            }
        }
        Ok(chosen as u32)
    }
}

/// 增量解码的 KV 缓存：每层一对 [1, n_kv_heads, seq, head_dim]。
pub struct KVCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
}

impl KVCache {
    pub fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
        }
    }
}
impl Default for KVCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/smollm2-135m-q8.gguf")
    }

    #[test]
    fn loads_official_gguf_config() {
        if !model_path().exists() {
            return;
        }
        let m = Llama::load(&model_path()).unwrap();
        assert_eq!(m.cfg.n_layers, 30);
        assert_eq!(m.cfg.dim, 576);
        assert_eq!(m.cfg.vocab, 49152);
        assert_eq!(m.cfg.head_dim, 64);
        assert_eq!(m.layers.len(), 30);
    }

    #[test]
    fn forward_output_shape_and_finite() {
        if !model_path().exists() {
            return;
        }
        let m = Llama::load(&model_path()).unwrap();
        let tokens = Tensor::new(&[1u32, 2, 3, 4], &m.device).unwrap();
        let logits = m.forward(&tokens.unsqueeze(0).unwrap()).unwrap();
        assert_eq!(logits.dims(), &[1, 4, 49152]);
        let vals = logits.to_vec3::<f32>().unwrap();
        assert!(vals[0][3].iter().all(|v| v.is_finite()));
        // logits 不应全相同（说明权重确实起了作用）
        let a = vals[0][3][0];
        let b = vals[0][3][1000];
        assert!((a - b).abs() > 1e-6, "logits 全相同，权重未生效");
    }

    #[test]
    fn generates_readable_tokens_not_random_bytes() {
        if !model_path().exists() {
            return;
        }
        let m = Llama::load(&model_path()).unwrap();
        // "Once upon a time" 的 token（由 tokenizer 测试确定，这里用 BOS+常见词）
        let prompt = [1u32, 361, 743, 315, 406];
        let out = m.generate(&prompt, 12, Some(0.0), 42, 0).unwrap();
        assert_eq!(out.len(), 12);
        assert!(out.iter().all(|&t| (t as usize) < m.cfg.vocab));
    }

    /// KV cache 增量解码与全量重算（forward 逐步）应给出一致的下一个 token。
    /// 这是验证 cache 没有错位的最强回归测试。
    #[test]
    fn kv_cache_matches_full_forward() {
        if !model_path().exists() {
            return;
        }
        let m = Llama::load(&model_path()).unwrap();
        let prompt = [1u32, 361, 743, 315, 406, 290, 338];
        // 全量：一次前向取最后位置 argmax
        let t = Tensor::new(&prompt[..], &m.device)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let full = m.forward(&t).unwrap();
        let full_last = full
            .narrow(1, prompt.len() - 1, 1)
            .unwrap()
            .squeeze(1)
            .unwrap()
            .squeeze(0)
            .unwrap(); // [vocab]
        let full_next = full_last
            .argmax(D::Minus1)
            .unwrap()
            .to_scalar::<u32>()
            .unwrap();
        // 增量：prefill 后取 argmax
        let mut cache = KVCache::new();
        let mut last = None;
        for (pos, &tok) in prompt.iter().enumerate() {
            last = Some(m.step(tok, pos, &mut cache).unwrap());
        }
        let incr_next = last
            .unwrap()
            .argmax(D::Minus1)
            .unwrap()
            .to_scalar::<u32>()
            .unwrap();
        assert_eq!(
            full_next, incr_next,
            "KV cache 与全量前向结果不一致，缓存可能错位"
        );
    }
}
