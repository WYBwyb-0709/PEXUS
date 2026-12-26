//! 完全自研的 5M 参数 TinyLM 与 GGUF 权重生成器。
//!
//! 与"加载官模"路线彻底解耦：网络结构、训练、tokenizer、GGUF 写出、推理全部自研，
//! 训练语料为本机真实中文 + Rust 文本（经自研 BPE tokenizer 编码）。
//! 写出的 GGUF 是标准 llama 架构 + gpt2 BPE tokenizer 元数据，能被本仓库的
//! `llama.rs` / `chat.rs` 引擎直接加载对话。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Result};
use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use gguf::GGMLType;

use crate::gguf_io::{write_gguf, MetaValue, OutputTensor};

/// 自研 TinyLM 超参（约 5.0M 参数）。
#[derive(Debug, Clone)]
pub struct TinyConfig {
    pub vocab: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub head_dim: usize,
    pub ctx: usize,
    pub rope_base: f64,
    pub rms_eps: f32,
}

impl Default for TinyConfig {
    fn default() -> Self {
        Self {
            vocab: 3072,
            dim: 256,
            n_layers: 4,
            n_heads: 8,
            n_kv_heads: 8,
            ffn_dim: 768,
            head_dim: 32,
            ctx: 1024, // 推理引擎按 context_length 截断生成；RoPE 为解析计算，放宽后长 prompt 可外推
            rope_base: 10000.0,
            rms_eps: 1e-5,
        }
    }
}

impl TinyConfig {
    pub fn num_parameters(&self) -> usize {
        let c = self;
        let emb = c.vocab * c.dim; // weight tying：输入嵌入与输出头共享
        let per_layer = c.dim * c.dim * 4 // q,k,v,o
            + c.dim * c.ffn_dim * 3 // gate,up,down
            + c.dim * 2; // attn_norm, ffn_norm
        emb + per_layer * c.n_layers + c.dim
    }
}

/// 可训练 RMSNorm（手写以保证梯度贯通，candle_nn::ops::rms_norm 会切断反向）。
fn rms_norm(x: &Tensor, alpha: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    let hidden = x.dim(D::Minus1)?;
    let sq = x.sqr()?;
    let mean = (sq.sum_keepdim(D::Minus1)? / hidden as f64)?;
    let rms = (mean + eps as f64)?.sqrt()?;
    x.broadcast_div(&rms)?.broadcast_mul(alpha)
}

struct TinyLayer {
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

impl TinyLayer {
    fn new(vb: VarBuilder, c: &TinyConfig) -> Result<Self> {
        let lin = candle_nn::init::DEFAULT_KAIMING_NORMAL;
        // 残差分支的输出投影用缩放初始化：避免残差流方差逐层放大导致长跑发散。
        let res = candle_nn::init::Init::Randn {
            mean: 0.0,
            stdev: 0.02 / (2.0 * c.n_layers as f64).sqrt(),
        };
        let d = c.dim;
        Ok(Self {
            attn_norm: get_var(&vb, (d,), "attn_norm", candle_nn::init::ONE)?,
            ffn_norm: get_var(&vb, (d,), "ffn_norm", candle_nn::init::ONE)?,
            wq: get_var(&vb, (d, d), "wq", lin)?,
            wk: get_var(&vb, (d, d), "wk", lin)?,
            wv: get_var(&vb, (d, d), "wv", lin)?,
            wo: get_var(&vb, (d, d), "wo", res)?,
            w_gate: get_var(&vb, (d, c.ffn_dim), "w_gate", lin)?,
            w_up: get_var(&vb, (d, c.ffn_dim), "w_up", lin)?,
            w_down: get_var(&vb, (c.ffn_dim, d), "w_down", res)?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
        c: &TinyConfig,
    ) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let hd = c.head_dim;
        let xn = rms_norm(x, self.attn_norm.as_tensor(), c.rms_eps)?;

        let proj = |w: &Var, heads: usize| -> candle_core::Result<Tensor> {
            let p = linear(&xn, w.as_tensor())?; // [b,t,d]
            p.reshape((b, t, heads, hd))?.transpose(1, 2) // [b,heads,t,hd]
        };
        let q = rope(&proj(&self.wq, nh)?, cos, sin)?.contiguous()?;
        let k = rope(&proj(&self.wk, nkv)?, cos, sin)?;
        let v = proj(&self.wv, nkv)?;

        // GQA: 广播 kv 头到 q 头；candle CPU matmul 要求 rhs 连续。
        let k = repeat_kv(&k, nh / nkv)?;
        let v = repeat_kv(&v, nh / nkv)?.contiguous()?;
        let scale = (hd as f64).sqrt();
        let att = q.matmul(&k.transpose(D::Minus1, D::Minus2)?.contiguous()?)?;
        let att = (att / scale)?.broadcast_add(mask)?;
        let att = candle_nn::ops::softmax(&att, D::Minus1)?;
        let ctx = att.matmul(&v)?; // [b,nh,t,hd]
        let ctx = ctx.transpose(1, 2)?.contiguous()?.reshape((b, t, c.dim))?;
        let x = x.add(&linear(&ctx, self.wo.as_tensor())?)?;

        let xf = rms_norm(&x, self.ffn_norm.as_tensor(), c.rms_eps)?;
        let gate = candle_nn::ops::silu(&linear(&xf, self.w_gate.as_tensor())?)?;
        let up = linear(&xf, self.w_up.as_tensor())?;
        let ffn = linear(&gate.mul(&up)?, self.w_down.as_tensor())?;
        x.add(&ffn)
    }
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let (_b, _h, t, hd) = x.dims4()?;
    let half = hd / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    let c = Tensor::cat(&[cos, cos], D::Minus1)?
        .unsqueeze(0)?
        .unsqueeze(0)?;
    let s = Tensor::cat(&[sin, sin], D::Minus1)?
        .unsqueeze(0)?
        .unsqueeze(0)?;
    let _ = t;
    x.broadcast_mul(&c)?.add(&rot.broadcast_mul(&s)?)
}

fn repeat_kv(x: &Tensor, rep: usize) -> candle_core::Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let mut parts = Vec::with_capacity(rep);
    for i in 0..x.dim(1)? {
        for _ in 0..rep {
            parts.push(x.narrow(1, i, 1)?);
        }
    }
    Tensor::cat(&parts, 1)
}

fn rope_tables(c: &TinyConfig, seq: usize, dev: &Device) -> candle_core::Result<(Tensor, Tensor)> {
    let half = c.head_dim / 2;
    let mut cv = Vec::with_capacity(seq * half);
    let mut sv = Vec::with_capacity(seq * half);
    for pos in 0..seq {
        for i in 0..half {
            let freq = 1.0 / c.rope_base.powf(2.0 * i as f64 / c.head_dim as f64);
            let a = pos as f64 * freq;
            cv.push(a.cos() as f32);
            sv.push(a.sin() as f32);
        }
    }
    Ok((
        Tensor::from_vec(cv, (seq, half), dev)?,
        Tensor::from_vec(sv, (seq, half), dev)?,
    ))
}

fn causal_mask(seq: usize, dev: &Device) -> candle_core::Result<Tensor> {
    let mut v = Vec::with_capacity(seq * seq);
    for i in 0..seq {
        for j in 0..seq {
            v.push(if j > i { f32::NEG_INFINITY } else { 0.0 });
        }
    }
    Tensor::from_vec(v, (seq, seq), dev)
}

/// 3D 输入 [b,t,d] 与 2D 权重 [d,o] 的线性投影（candle 要求显式 broadcast 到 batched matmul）。
fn linear(x: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    match x.rank() {
        2 => x.matmul(w),
        3 => x.matmul(&w.broadcast_left(x.dim(0)?)?),
        r => candle_core::bail!("linear 不支持 rank {r}"),
    }
}

/// 从 VarBuilder 取可训练 Var（candle 0.11 的 get_with_hints 返回 Tensor，需显式转 Var）。
fn get_var<S: Into<candle_core::Shape>>(
    vb: &VarBuilder,
    shape: S,
    name: &str,
    init: candle_nn::init::Init,
) -> Result<Var> {
    let t = vb.get_with_hints(shape, name, init)?;
    Ok(Var::from_tensor(&t)?)
}

/// 从权重快照构造 Var（供超网络生成权重后直接复用 GGUF 导出）。
fn var_from_snap(
    snap: &HashMap<String, Vec<f32>>,
    name: &str,
    shape: &[usize],
    dev: &Device,
) -> Result<Var> {
    let data = snap
        .get(name)
        .ok_or_else(|| anyhow!("权重快照缺少 {name}"))?;
    let expect: usize = shape.iter().product();
    if data.len() != expect {
        return Err(anyhow!("权重 {name} 元素数 {} != {expect}", data.len()));
    }
    let t = Tensor::from_vec(data.clone(), shape, dev)?;
    Ok(Var::from_tensor(&t)?)
}

/// 自研 TinyLM 主体（输入嵌入与输出头 weight tying，避免稀疏/稠密更新失衡）。
pub struct TinyLM {
    pub cfg: TinyConfig,
    pub device: Device,
    tok_emb: Var,
    layers: Vec<TinyLayer>,
    final_norm: Var,
}

impl TinyLM {
    /// 输出头 = 输入嵌入的转置（weight tying）。
    fn head(&self) -> candle_core::Result<Tensor> {
        self.tok_emb.as_tensor().t()
    }

    pub fn new(vb: VarBuilder, cfg: TinyConfig) -> Result<Self> {
        let small = candle_nn::init::Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        };
        let tok_emb = get_var(&vb, (cfg.vocab, cfg.dim), "tok_emb", small)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(TinyLayer::new(vb.pp(format!("layer.{i}")), &cfg)?);
        }
        let final_norm = get_var(&vb, (cfg.dim,), "final_norm", candle_nn::init::ONE)?;
        Ok(Self {
            cfg,
            device: vb.device().clone(),
            tok_emb,
            layers,
            final_norm,
        })
    }

    /// 由超网络生成的完整权重快照直接构造 TinyLM（不经过 VarBuilder 随机初始化）。
    pub fn from_snapshot(
        cfg: TinyConfig,
        snap: &HashMap<String, Vec<f32>>,
        dev: &Device,
    ) -> Result<Self> {
        let d = cfg.dim;
        // weight tying：output.weight 是 token_embd.weight 的转置，属冗余信息，
        // 直接用 token_embd.weight 构造即可（线性融合与转置可交换）。
        let tok_emb = var_from_snap(snap, "token_embd.weight", &[cfg.vocab, d], dev)?;
        let final_norm = var_from_snap(snap, "final_norm.weight", &[d], dev)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(TinyLayer {
                attn_norm: var_from_snap(snap, &p("attn_norm.weight"), &[d], dev)?,
                ffn_norm: var_from_snap(snap, &p("ffn_norm.weight"), &[d], dev)?,
                wq: var_from_snap(snap, &p("attn_q.weight"), &[d, d], dev)?,
                wk: var_from_snap(snap, &p("attn_k.weight"), &[d, d], dev)?,
                wv: var_from_snap(snap, &p("attn_v.weight"), &[d, d], dev)?,
                wo: var_from_snap(snap, &p("attn_output.weight"), &[d, d], dev)?,
                w_gate: var_from_snap(snap, &p("ffn_gate.weight"), &[d, cfg.ffn_dim], dev)?,
                w_up: var_from_snap(snap, &p("ffn_up.weight"), &[d, cfg.ffn_dim], dev)?,
                w_down: var_from_snap(snap, &p("ffn_down.weight"), &[cfg.ffn_dim, d], dev)?,
            });
        }
        Ok(Self {
            cfg,
            device: dev.clone(),
            tok_emb,
            layers,
            final_norm,
        })
    }

    pub fn vars(&self) -> Vec<Var> {
        let mut v = vec![self.tok_emb.clone(), self.final_norm.clone()];
        for l in &self.layers {
            v.extend([
                l.attn_norm.clone(),
                l.ffn_norm.clone(),
                l.wq.clone(),
                l.wk.clone(),
                l.wv.clone(),
                l.wo.clone(),
                l.w_gate.clone(),
                l.w_up.clone(),
                l.w_down.clone(),
            ]);
        }
        v
    }

    /// 前向：tokens [b, t] -> logits [b, t, vocab]。
    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        Ok(self.forward_candle(tokens)?)
    }

    fn forward_hidden(&self, tokens: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t) = tokens.dims2()?;
        let cos_sin = rope_tables(&self.cfg, t, &self.device)?;
        let mask = causal_mask(t, &self.device)?;
        let ids = tokens.flatten_all()?;
        let mut x =
            self.tok_emb
                .as_tensor()
                .index_select(&ids, 0)?
                .reshape((b, t, self.cfg.dim))?; // [b,t,d]
        for l in &self.layers {
            x = l.forward(&x, &cos_sin.0, &cos_sin.1, &mask, &self.cfg)?;
        }
        Ok(x)
    }

    fn forward_candle(&self, tokens: &Tensor) -> candle_core::Result<Tensor> {
        let xf = rms_norm(
            &self.forward_hidden(tokens)?,
            self.final_norm.as_tensor(),
            self.cfg.rms_eps,
        )?;
        linear(&xf, &self.head()?) // [b,t,vocab]
    }

    /// 取全部权重为「名字 -> f32 向量」的快照（供超网络以权重为语料/监督）。
    pub fn weight_snapshot(&self) -> Result<HashMap<String, Vec<f32>>> {
        let mut m = HashMap::new();
        let mut put = |name: &str, v: &Var| -> Result<()> {
            m.insert(
                name.to_string(),
                v.as_tensor().flatten_all()?.to_vec1::<f32>()?,
            );
            Ok(())
        };
        put("token_embd.weight", &self.tok_emb)?;
        put("final_norm.weight", &self.final_norm)?;
        for (i, l) in self.layers.iter().enumerate() {
            for (s, v) in [
                ("attn_norm.weight", &l.attn_norm),
                ("ffn_norm.weight", &l.ffn_norm),
                ("attn_q.weight", &l.wq),
                ("attn_k.weight", &l.wk),
                ("attn_v.weight", &l.wv),
                ("attn_output.weight", &l.wo),
                ("ffn_gate.weight", &l.w_gate),
                ("ffn_up.weight", &l.w_up),
                ("ffn_down.weight", &l.w_down),
            ] {
                put(&format!("blk.{i}.{s}"), v)?;
            }
        }
        drop(put);
        m.insert(
            "output.weight".into(),
            self.head()?.flatten_all()?.to_vec1::<f32>()?,
        );
        Ok(m)
    }

    /// 自研张量集合 -> GGUF（标准 llama 架构 + gpt2 BPE tokenizer 元数据）。
    /// 可被本仓库 `llama.rs` / `chat.rs` 直接加载。
    pub fn export_gguf(&self, path: &Path, vocab_meta_path: &Path) -> Result<()> {
        let meta = json_to_gguf_meta(vocab_meta_path)?;
        let mut tensors: Vec<OutputTensor> = Vec::new();
        // 关键布局约定（由 gguf_inference_matches_training_forward 数值锁死）：
        // candle 读 GGUF 时把维度 reverse，但数据字节顺序不动；线性层 QMatMul 按 GGUF
        // 标准 [out, in] 解释并计算 x @ w^T。而自研 TinyLM 内部权重是 [in, out] 且
        // 计算 x @ w，因此导出线性层时必须写入 flat(w^T)、维度仍填 [in, out]：
        //   candle 读到 shape [out, in]、数据 flat(w^T) => 矩阵即 w^T => x @ (w^T)^T = x @ w。
        // token_embd / norm 不走 QMatMul，直接写原始展平即可（embedding 需要 [vocab, dim]）。
        let push = |name: &str,
                    dims: &[u64],
                    t: &Tensor,
                    transpose: bool,
                    tensors: &mut Vec<OutputTensor>|
         -> Result<()> {
            let src = if transpose {
                t.t()?.contiguous()?
            } else {
                t.clone()
            };
            let f: Vec<f32> = src.flatten_all()?.to_vec1()?;
            let mut data = Vec::with_capacity(f.len() * 4);
            for x in f {
                data.extend_from_slice(&x.to_le_bytes());
            }
            tensors.push(OutputTensor {
                name: name.into(),
                dimensions: dims.to_vec(),
                dtype: GGMLType::F32,
                data,
            });
            Ok(())
        };
        let c = &self.cfg;
        push(
            "token_embd.weight",
            &[c.dim as u64, c.vocab as u64],
            self.tok_emb.as_tensor(),
            false,
            &mut tensors,
        )?;
        for (i, l) in self.layers.iter().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}");
            push(
                &p("attn_norm.weight"),
                &[c.dim as u64],
                l.attn_norm.as_tensor(),
                false,
                &mut tensors,
            )?;
            push(
                &p("ffn_norm.weight"),
                &[c.dim as u64],
                l.ffn_norm.as_tensor(),
                false,
                &mut tensors,
            )?;
            push(
                &p("attn_q.weight"),
                &[c.dim as u64, c.dim as u64],
                l.wq.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("attn_k.weight"),
                &[c.dim as u64, c.dim as u64],
                l.wk.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("attn_v.weight"),
                &[c.dim as u64, c.dim as u64],
                l.wv.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("attn_output.weight"),
                &[c.dim as u64, c.dim as u64],
                l.wo.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("ffn_gate.weight"),
                &[c.dim as u64, c.ffn_dim as u64],
                l.w_gate.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("ffn_up.weight"),
                &[c.dim as u64, c.ffn_dim as u64],
                l.w_up.as_tensor(),
                true,
                &mut tensors,
            )?;
            push(
                &p("ffn_down.weight"),
                &[c.ffn_dim as u64, c.dim as u64],
                l.w_down.as_tensor(),
                true,
                &mut tensors,
            )?;
        }
        push(
            "output_norm.weight",
            &[c.dim as u64],
            self.final_norm.as_tensor(),
            false,
            &mut tensors,
        )?;
        push(
            "output.weight",
            &[c.dim as u64, c.vocab as u64],
            &self.head()?,
            true,
            &mut tensors,
        )?;

        let mut llama_meta = vec![
            (
                "general.architecture".into(),
                MetaValue::String("llama".into()),
            ),
            (
                "general.name".into(),
                MetaValue::String("tiny-self-built".into()),
            ),
            ("llama.vocab_size".into(), MetaValue::Uint32(c.vocab as u32)),
            (
                "llama.context_length".into(),
                MetaValue::Uint32(c.ctx as u32),
            ),
            (
                "llama.embedding_length".into(),
                MetaValue::Uint32(c.dim as u32),
            ),
            (
                "llama.block_count".into(),
                MetaValue::Uint32(c.n_layers as u32),
            ),
            (
                "llama.feed_forward_length".into(),
                MetaValue::Uint32(c.ffn_dim as u32),
            ),
            (
                "llama.attention.head_count".into(),
                MetaValue::Uint32(c.n_heads as u32),
            ),
            (
                "llama.attention.head_count_kv".into(),
                MetaValue::Uint32(c.n_kv_heads as u32),
            ),
            (
                "llama.rope.dimension_count".into(),
                MetaValue::Uint32(c.head_dim as u32),
            ),
            (
                "llama.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(c.rms_eps),
            ),
            (
                "llama.rope.freq_base".into(),
                MetaValue::Float32(c.rope_base as f32),
            ),
        ];
        llama_meta.extend(meta);
        write_gguf(path, &tensors, &llama_meta)
    }
}

/// 读取 self-built tokenizer 元数据 JSON，转成 GGUF 条目。
pub fn json_to_gguf_meta(path: &Path) -> Result<Vec<(String, MetaValue)>> {
    let raw = std::fs::read_to_string(path)?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let str_arr = |k: &str| -> Result<Vec<String>> {
        v.get(k)
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("缺少数组字段 {k}"))?
            .iter()
            .map(|x| {
                x.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| anyhow!("{k} 非字符串"))
            })
            .collect()
    };
    let u32_val = |k: &str| -> Result<u32> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .ok_or_else(|| anyhow!("缺少 u32 字段 {k}"))
    };
    let tokens = str_arr("tokens")?;
    let merges = str_arr("merges")?;
    let token_type: Vec<u32> = v
        .get("token_type")
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow!("缺少 token_type"))?
        .iter()
        .map(|x| x.as_u64().unwrap_or(1) as u32)
        .collect();
    Ok(vec![
        (
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetaValue::StringArray(tokens),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetaValue::StringArray(merges),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetaValue::Uint32Array(token_type),
        ),
        (
            "tokenizer.ggml.bos_token_id".into(),
            MetaValue::Uint32(u32_val("bos_token_id")?),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            MetaValue::Uint32(u32_val("eos_token_id")?),
        ),
        (
            "tokenizer.ggml.unk_token_id".into(),
            MetaValue::Uint32(u32_val("unk_token_id")?),
        ),
        (
            "tokenizer.ggml.pad_token_id".into(),
            MetaValue::Uint32(u32_val("pad_token_id")?),
        ),
        (
            "tokenizer.ggml.add_bos_token".into(),
            MetaValue::Bool(false),
        ),
        (
            "tokenizer.ggml.add_eos_token".into(),
            MetaValue::Bool(false),
        ),
        // 自研 tokenizer 用 ByteLevel(add_prefix_space=false) 训练；
        // candle 的 from_gguf 对 pre="gpt2" 默认 add_prefix_space=true，会多出前导 Ġ(224)，
        // 故写显式标志让 ChatModel::load 还原一致的 pre-tokenizer。
        (
            "selfbuilt.bytelevel.add_prefix_space".into(),
            MetaValue::Bool(false),
        ),
    ])
}

/// 从磁盘读入 u32 token 流。
pub fn load_tokens(path: &Path) -> Result<Vec<u32>> {
    let b = std::fs::read(path)?;
    if b.len() % 4 != 0 {
        return Err(anyhow!("token 文件长度非 4 字节对齐"));
    }
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// 全局 L2 梯度裁剪；返回裁剪前范数（非有限时返回 f64::INFINITY）。
fn clip_grad_norm(grads: &mut GradStore, vars: &[Var], max_norm: f64) -> Result<f64> {
    let mut sum_sq = 0.0f64;
    for v in vars {
        if let Some(g) = grads.get(v.as_tensor()) {
            let sq = g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            if !sq.is_finite() {
                return Ok(f64::INFINITY);
            }
            sum_sq += sq;
        }
    }
    let norm = sum_sq.sqrt();
    if norm.is_finite() && norm > max_norm {
        let scale = max_norm / norm;
        for v in vars {
            if let Some(g) = grads.get(v.as_tensor()) {
                let clipped = g.affine(scale, 0.0)?;
                grads.insert(v.as_tensor(), clipped);
            }
        }
    }
    Ok(norm)
}

/// 在留出验证集上计算平均交叉熵（固定窗口，用于监控发散与过拟合）。
fn val_loss(model: &TinyLM, data: &[u32], seq: usize, windows: usize) -> Result<f32> {
    let dev = &model.device;
    let mut total = 0.0f64;
    let mut n = 0usize;
    for i in 0..windows {
        let off = (i * (seq + 1)) % (data.len() - seq - 1);
        let x = Tensor::new(&data[off..off + seq], dev)?.unsqueeze(0)?;
        let y = Tensor::new(&data[off + 1..off + seq + 1], dev)?;
        let logits = model.forward(&x)?.squeeze(0)?;
        let l = candle_nn::loss::cross_entropy(&logits, &y)?.to_scalar::<f32>()?;
        if l.is_finite() {
            total += l as f64;
            n += 1;
        }
    }
    Ok((total / n.max(1) as f64) as f32)
}

/// 自研 TinyLM 训练配置。
pub struct TinyTrainConfig {
    pub corpus: std::path::PathBuf,
    pub val_corpus: std::path::PathBuf,
    /// 可选：与 corpus 等长的 u8 掩码，1=答案段计 loss，0=提示词段不计 loss
    pub mask_corpus: Option<std::path::PathBuf>,
    /// 样本对齐打包：token 流按 seq+1 分页，每个训练窗口严格落在样本 slot 边界
    pub packed: bool,
    pub steps: usize,
    pub seq: usize,
    pub batch: usize,
    pub lr: f64,
    pub grad_clip: f64,
    pub log_every: usize,
}

impl Default for TinyTrainConfig {
    fn default() -> Self {
        Self {
            corpus: std::path::PathBuf::from("data/tiny/corpus_mix.tokens"),
            val_corpus: std::path::PathBuf::from("data/tiny/corpus_val.tokens"),
            mask_corpus: None,
            packed: false,
            steps: 600,
            seq: 128,
            batch: 8,
            lr: 3e-4,
            grad_clip: 0.0, // 0 = 不裁剪（仅记录梯度范数）
            log_every: 50,
        }
    }
}

/// 读取 u8 掩码文件；长度必须与 token 流一致。
fn load_mask(path: &Path, expected: usize) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    if b.len() != expected {
        return Err(anyhow!(
            "掩码长度 {} 与 token 流 {} 不一致: {}",
            b.len(),
            expected,
            path.display()
        ));
    }
    Ok(b.iter()
        .map(|&x| if x != 0 { 1.0f32 } else { 0.0 })
        .collect())
}

/// 训练自研 TinyLM（语言建模目标，非权重字节）。
pub fn train_tiny(
    cfg: &TinyTrainConfig,
    vm: &mut VarMap,
    model_path: &Path,
    vocab_meta: &Path,
    out_gguf: &Path,
) -> Result<()> {
    let dev = Device::Cpu;
    let tcfg = TinyConfig::default();
    // 必须先用 VarBuilder 构造模型把变量注册进 VarMap，再 vm.load：
    // candle 的 VarMap::load 只写回「已存在」的变量，空 Map 上的 load 是空操作。
    let vb = VarBuilder::from_varmap(vm, DType::F32, &dev);
    let model = TinyLM::new(vb, tcfg.clone())?;
    if model_path.exists() {
        vm.load(model_path)
            .map_err(|e| anyhow!("加载已有 TinyLM {}: {e}", model_path.display()))?;
        println!("[tiny] 从 {} 继续训练", model_path.display());
    }
    let vars = model.vars();
    println!(
        "[tiny] 参数量 {} | 语料 {:?} | lr {} | grad_clip {} | batch {}×seq {}",
        tcfg.num_parameters(),
        cfg.corpus,
        cfg.lr,
        cfg.grad_clip,
        cfg.batch,
        cfg.seq
    );

    let data = load_tokens(&cfg.corpus)?;
    if data.len() < cfg.seq + 2 {
        return Err(anyhow!("语料太短: {} tokens", data.len()));
    }
    let mask_data = match &cfg.mask_corpus {
        Some(p) => Some(load_mask(p, data.len())?),
        None => None,
    };
    let val_data = load_tokens(&cfg.val_corpus).ok();
    // 稳定配置（经实测）：默认 AdamW + 恒定 lr + 大批次并行前向 + weight tying。
    // 注意：warmup/cosine 动态学习率在本自研小模型上会触发 Adam 动量失配并导致
    // 约 300 步后的灾难性发散，故采用恒定 lr；需降 lr 时直接重启并指定更小的 --lr。
    let slot = cfg.seq + 1;
    if cfg.packed {
        if data.len() % slot != 0 {
            return Err(anyhow!(
                "--packed 要求 token 流长度 {} 为 seq+1={slot} 的整数倍",
                data.len()
            ));
        }
        if mask_data.is_none() {
            return Err(anyhow!("--packed 必须配合 --mask-corpus 使用"));
        }
        println!(
            "[tiny] 样本对齐打包：{} 个 slot × {slot} tokens（窗口严格落在 slot 边界）",
            data.len() / slot
        );
    }
    let n_slots = data.len() / slot;
    let mut opt = AdamW::new_lr(vars.clone(), cfg.lr)?;
    let mut init_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    let mut skipped = 0usize;
    for step in 0..cfg.steps {
        let span = cfg.batch * slot;
        let base = if cfg.packed {
            0
        } else {
            (step * span) % (data.len() - span - 1)
        };
        let mut toks = Vec::with_capacity(cfg.batch * cfg.seq);
        let mut targ = Vec::with_capacity(cfg.batch * cfg.seq);
        let mut wvec = Vec::with_capacity(cfg.batch * cfg.seq);
        for b in 0..cfg.batch {
            let off = if cfg.packed {
                // 按互质步长遍历 slot，保证每条完整样本落在同一 seq 窗口内
                ((step * cfg.batch * 7919 + b * 104729) % n_slots.max(1)) * slot
            } else {
                base + b * slot
            };
            toks.extend_from_slice(&data[off..off + cfg.seq]);
            targ.extend_from_slice(&data[off + 1..off + cfg.seq + 1]);
            if let Some(m) = &mask_data {
                wvec.extend_from_slice(&m[off + 1..off + cfg.seq + 1]);
            }
        }
        let x = Tensor::new(toks.as_slice(), &dev)?.reshape((cfg.batch, cfg.seq))?;
        let y = Tensor::new(targ.as_slice(), &dev)?;
        let logits = model
            .forward(&x)?
            .reshape((cfg.batch * cfg.seq, tcfg.vocab))?;
        let loss = if mask_data.is_some() {
            // masked SFT：只在答案段计算 NLL，梯度聚焦「中文指令 → Rust 答案」
            let logp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
            let nll = logp.gather(&y.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?;
            let w = Tensor::new(wvec.as_slice(), &dev)?;
            let denom = (w.sum_all()? + 1e-6)?;
            (nll.mul(&w)?.sum_all()? / denom)?
        } else {
            candle_nn::loss::cross_entropy(&logits, &y)?
        };
        let l = loss.to_scalar::<f32>()?;
        if !l.is_finite() || l > 1e4 {
            skipped += 1;
            println!("[tiny] step {:>5} 跳过异常 loss {:.4}", step, l);
            continue;
        }
        let mut grads = loss.backward()?;
        let gnorm = clip_grad_norm(
            &mut grads,
            &vars,
            if cfg.grad_clip > 0.0 {
                cfg.grad_clip
            } else {
                1e9
            },
        )?;
        if !gnorm.is_finite() {
            skipped += 1;
            println!("[tiny] step {:>5} 跳过非有限梯度", step);
            continue;
        }
        opt.step(&grads)?;
        if step == 0 {
            init_loss = l;
        }
        last_loss = l;
        if step % cfg.log_every == 0 || step + 1 == cfg.steps {
            let vl = match &val_data {
                Some(v) => val_loss(&model, v, cfg.seq, 8)?,
                None => f32::NAN,
            };
            let emb_rms = model
                .tok_emb
                .as_tensor()
                .sqr()?
                .mean_all()?
                .sqrt()?
                .to_scalar::<f32>()?;
            let norm_max = model
                .layers
                .iter()
                .flat_map(|l| [l.attn_norm.as_tensor(), l.ffn_norm.as_tensor()])
                .chain(std::iter::once(model.final_norm.as_tensor()))
                .map(|t| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>())
                .collect::<candle_core::Result<Vec<f32>>>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            let xf = rms_norm(
                &model.forward_hidden(&x)?,
                model.final_norm.as_tensor(),
                tcfg.rms_eps,
            )?;
            let hid_rms = xf.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
            let logit_max = logits.abs()?.max_all()?.to_scalar::<f32>()?;
            println!("[tiny] step {:>5}/{}  loss {:.4}  val {:.4}  gnorm {:.3}  emb {:.4}  norm {:.3}  hid {:.3}  logit {:.2}",
                step, cfg.steps, l, vl, gnorm, emb_rms, norm_max, hid_rms, logit_max);
        }
    }
    vm.save(model_path)
        .map_err(|e| anyhow!("保存 TinyLM: {e}"))?;
    model.export_gguf(out_gguf, vocab_meta)?;
    println!(
        "[tiny] 已导出自研 GGUF: {}  (loss {:.4} -> {:.4}, 跳过 {})",
        out_gguf.display(),
        init_loss,
        last_loss,
        skipped
    );
    Ok(())
}

/// 用自研引擎加载自研 GGUF 并续写（验证生成的权重真能讲话）。
pub fn generate_from_gguf(
    gguf_path: &Path,
    prompt: &str,
    max_new: usize,
    opts: &crate::llama::SampleOpts,
    seed: u64,
) -> Result<String> {
    let cm = crate::chat::ChatModel::load(gguf_path)?;
    // 自研语料每段以 BOS 开头，推理时前置 BOS 以对齐训练分布。
    let mut ids = vec![cm.tokenizer.token_to_id("<|im_start|>").unwrap_or(0)];
    ids.extend(cm.encode(prompt)?);
    let generated = cm
        .model
        .generate_with_opts(&ids, max_new, opts, seed, 0, cm.eos)?;
    let end = generated
        .iter()
        .position(|&t| t == cm.eos)
        .unwrap_or(generated.len());
    cm.decode(&generated[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    #[test]
    fn tiny_config_is_around_5m() {
        let n = TinyConfig::default().num_parameters();
        assert!(n > 4_000_000 && n < 6_000_000, "参数量 {n}");
    }

    /// 回归锁：自研 GGUF 导出必须让「Llama 推理前向」与「TinyLM 训练前向」逐 logit 一致。
    /// 曾因线性层按 [in,out] 原序写出、被 QMatMul 当作转置矩阵使用而差 14.39，
    /// 导致所有 v1~v4 导出的 GGUF 都是乱码。此测试确保该 bug 不再复发。
    #[test]
    fn gguf_inference_matches_training_forward() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let safet = root.join("data/tiny/tiny_base_v3.safetensors");
        let vocab_meta = root.join("data/tiny/vocab_meta.json");
        if !safet.exists() || !vocab_meta.exists() {
            println!("[diag] 跳过：缺少 v3 基座或词表元数据");
            return;
        }
        let dev = Device::Cpu;
        let tcfg = TinyConfig::default();
        let mut vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let m = TinyLM::new(vb, tcfg.clone()).unwrap();
        vm.load(&safet).unwrap();
        let tmp = std::env::temp_dir().join("tiny_forward_roundtrip.gguf");
        m.export_gguf(&tmp, &vocab_meta).unwrap();
        let seq = [1u32, 850, 265, 1323, 1142, 2333, 268, 42, 7, 100, 512, 9];
        let x = Tensor::new(&seq[..], &dev).unwrap().unsqueeze(0).unwrap();
        let a = m.forward(&x).unwrap().squeeze(0).unwrap();
        let llama = crate::llama::Llama::load(&tmp).unwrap();
        let b = llama.forward(&x).unwrap().squeeze(0).unwrap();
        let diff = a
            .sub(&b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        println!("[diag] 训练前向 vs GGUF 全序列前向 max logit diff = {diff:.6}");
        println!(
            "[diag] 训练 argmax = {:?}",
            a.argmax(1).unwrap().to_vec1::<u32>().unwrap()
        );
        println!(
            "[diag] GGUF   argmax = {:?}",
            b.argmax(1).unwrap().to_vec1::<u32>().unwrap()
        );
        let _ = std::fs::remove_file(&tmp);
        assert!(diff < 1e-2, "训练前向与 GGUF 前向不一致: {diff}");
    }

    #[test]
    fn forward_shape_and_finite() {
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let c = TinyConfig::default();
        let m = TinyLM::new(vb, c.clone()).unwrap();
        let x = Tensor::zeros((1, 8), DType::I64, &Device::Cpu).unwrap();
        let out = m.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 8, c.vocab]);
        let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn diagnose_grad_and_update() {
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let m = TinyLM::new(vb, TinyConfig::default()).unwrap();
        let vars = m.vars();
        let x = Tensor::new(&[0u32, 1, 2, 3, 4, 5, 6, 7][..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let y = Tensor::new(&[1u32, 2, 3, 4, 5, 6, 7, 8][..], &Device::Cpu).unwrap();
        let mut opt = AdamW::new_lr(vars.clone(), 1e-3).unwrap();
        let rms = |v: &Var| {
            v.as_tensor()
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap()
                .sqrt()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        let e0 = rms(&m.tok_emb);
        let h0 = m
            .head()
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap()
            .sqrt()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let logits = m.forward(&x).unwrap().squeeze(0).unwrap();
        let loss = candle_nn::loss::cross_entropy(&logits, &y).unwrap();
        let mut grads = loss.backward().unwrap();
        println!("[diag] grads count = {}", grads.get_ids().count());
        for (i, v) in vars.iter().enumerate() {
            let gnorm = grads
                .get(v.as_tensor())
                .map(|g| {
                    g.sqr()
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .sqrt()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap()
                })
                .unwrap_or(-1.0);
            println!("[diag] var[{i}] {:?} grad_norm {gnorm:.4}", v.shape());
        }
        let before = clip_grad_norm(&mut grads, &vars, 1.0).unwrap();
        println!("[diag] clip before {before:.4}");
        opt.step(&grads).unwrap();
        let h1 = m
            .head()
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap()
            .sqrt()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        println!(
            "[diag] emb {e0:.6} -> {:.6}, head {h0:.6} -> {h1:.6}",
            rms(&m.tok_emb)
        );
        assert!(rms(&m.tok_emb) != e0, "tok_emb 未更新");
        assert!(h1 != h0, "head 未更新");
    }

    #[test]
    fn overfit_single_batch() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/tiny/corpus_mix.tokens");
        let data = load_tokens(&p).unwrap();
        let seq = 16usize;
        let batch = 8usize;
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let m = TinyLM::new(vb, TinyConfig::default()).unwrap();
        let vars = m.vars();
        let mut opt = AdamW::new_lr(vars, 3e-3).unwrap();
        let mut toks = Vec::new();
        let mut targ = Vec::new();
        for b in 0..batch {
            let off = b * (seq + 1);
            toks.extend_from_slice(&data[off..off + seq]);
            targ.extend_from_slice(&data[off + 1..off + seq + 1]);
        }
        let x = Tensor::new(toks.as_slice(), &dev)
            .unwrap()
            .reshape((batch, seq))
            .unwrap();
        let y = Tensor::new(targ.as_slice(), &dev).unwrap();
        for step in 0..200 {
            let logits = m
                .forward(&x)
                .unwrap()
                .reshape((batch * seq, TinyConfig::default().vocab))
                .unwrap();
            let loss = candle_nn::loss::cross_entropy(&logits, &y).unwrap();
            let grads = loss.backward().unwrap();
            opt.step(&grads).unwrap();
            if step % 50 == 0 || step == 199 {
                let l = loss.to_scalar::<f32>().unwrap();
                println!("[overfit] step {step:>3} loss {:.4}", l);
                if step == 199 {
                    assert!(l < 0.05, "单批次未收敛: {l}");
                }
            }
        }
    }

    /// 锁定自研 GGUF 还原的 tokenizer 与训练用 tokenizer.json 逐 id 一致。
    /// 若 candle::from_gguf 的 BPE 还原与 ByteLevel 预训练不一致，此处会直接失败，
    /// 从而把「推理编码错位」与「模型未收敛」两类乱码根因彻底分开。
    #[test]
    fn gguf_tokenizer_matches_training_tokenizer() {
        use tokenizers::Tokenizer;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let gguf = root.join("data/tiny/tiny_base_stable.gguf");
        let cm = crate::chat::ChatModel::load(&gguf).unwrap();
        let train_tok = Tokenizer::from_file(root.join("data/tiny/tokenizer.json")).unwrap();
        for s in [
            "中国的首都是北京。",
            "fn add(a: i32, b: i32) -> i32 { a + b }",
            "用 Rust 实现下面的功能：",
            "请用 Rust 实现一个快速排序算法，并解释每一步。",
        ] {
            let a = cm.encode(s).unwrap();
            let b = train_tok.encode(s, false).unwrap().get_ids().to_vec();
            assert_eq!(a, b, "GGUF 与训练 tokenizer 编码不一致: {s}\n{a:?}\n{b:?}");
        }
    }
}
