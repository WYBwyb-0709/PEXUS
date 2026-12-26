//! 监督微调（SFT）：把 GGUF 的 Q8_0 官模反量化成可训练 f32 参数，
//! 在精选指令数据上做 next-token 语言建模，再把权重量化回 Q8_0 写成 GGUF。
//!
//! 设计要点：
//! - 全量微调（非 LoRA）：本机实测 forward+backward(seq=64)≈0.7s，完全可行。
//! - 只对 completion 部分计算 loss（prompt 用 ignore_index=-100 掩码），
//!   这样模型学的是"看到指令→给出回答"，而不是背诵指令。
//! - 输出仍是标准 SmolLM2 llama GGUF，能被现有 llama.rs 直接加载说话。

use std::collections::HashMap;
use std::io::BufReader;

use anyhow::{anyhow, Result};
use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{CpuStorage, CustomOp1, Device, Layout, Module, Storage, Tensor, Var, D};
use candle_nn::ops::{silu, softmax};

/// 可微 RMSNorm：candle_nn::ops::rms_norm 内部用 apply_op2_no_bwd 会切断梯度，
/// 训练必须用基础算子手写（rms_norm_slow 的等价实现）。
fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden = xs
        .dim(candle_core::D::Minus1)
        .map_err(|e| anyhow!("rms_norm dim: {e}"))?;
    let sq = xs.sqr().map_err(|e| anyhow!("rms_norm sqr: {e}"))?;
    let sum = sq
        .sum_keepdim(candle_core::D::Minus1)
        .map_err(|e| anyhow!("rms_norm sum: {e}"))?;
    let mean = (sum / hidden as f64).map_err(|e| anyhow!("rms_norm div: {e}"))?;
    let rms = (mean + eps as f64)
        .and_then(|v| v.sqrt())
        .map_err(|e| anyhow!("rms_norm sqrt: {e}"))?;
    let x = xs
        .broadcast_div(&rms)
        .map_err(|e| anyhow!("rms_norm bdiv: {e}"))?;
    x.broadcast_mul(alpha)
        .map_err(|e| anyhow!("rms_norm bmul: {e}"))
}
use half::f16;

/// 可训练的 Llama（与 llama.rs 同架构，但权重是 Var）。
pub struct TrainableLlama {
    pub cfg: crate::llama::Config,
    pub device: Device,
    emb: Var,
    /// 独立输出头（Qwen2 有 output.weight 且与 embedding 不 tied）；tied 时指向 emb 的同一 Var。
    head: Var,
    /// head 是否与 emb 共用同一 Var（避免 AdamW 对同一参数重复更新）。
    tied_head: bool,
    layers: Vec<TrainableLayer>,
    final_norm: Var,
    /// 记录每个 GGUF 张量名 → 对应的 Var（用于导出）。
    named: HashMap<String, Var>,
    /// 从第几层开始可训练（前面的层冻结，用 detached tensor 不进梯度图）。
    /// 0 = 全量微调；设为 n 则只训练最后 n 层（大幅省内存，适配小内存机器）。
    trainable_from: usize,
}

struct TrainableLayer {
    attn_norm: Var,
    ffn_norm: Var,
    wq: Var,
    wk: Var,
    wv: Var,
    wo: Var,
    w_gate: Var,
    w_up: Var,
    w_down: Var,
    /// Qwen2 的 QKV bias；llama 为 None。
    q_bias: Option<Var>,
    k_bias: Option<Var>,
    v_bias: Option<Var>,
}

fn take_var(
    ct: &gguf_file::Content,
    f: &mut BufReader<std::fs::File>,
    device: &Device,
    name: &str,
) -> Result<Var> {
    let dq = ct
        .tensor(f, name, device)
        .map_err(|e| anyhow!("取张量 {name}: {e}"))?
        .dequantize(device)
        .map_err(|e| anyhow!("反量化 {name}: {e}"))?;
    Var::from_tensor(&dq).map_err(|e| anyhow!("建 Var {name}: {e}"))
}

/// 可选张量：不存在返回 None（llama 无 QKV bias）。
fn take_var_opt(
    ct: &gguf_file::Content,
    f: &mut BufReader<std::fs::File>,
    device: &Device,
    name: &str,
) -> Result<Option<Var>> {
    if !ct.tensor_infos.contains_key(name) {
        return Ok(None);
    }
    Ok(Some(take_var(ct, f, device, name)?))
}

/// w:[out,in], x:[...,in] -> [...,out]（Var 版，参与梯度）
/// （被 train_bench example 使用；lib 内已改用 lin_t，故允许死代码告警）
#[allow(dead_code)]
fn lin(w: &Var, x: &Tensor) -> Result<Tensor> {
    lin_t(w.as_tensor(), x)
}

/// w:[out,in], x:[...,in] -> [...,out]（Tensor 版，可传 detached 冻结张量）
fn lin_t(w: &Tensor, x: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?)?)
}

impl TrainableLlama {
    /// 从 GGUF 加载全部权重为可训练 Var。
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let device = Device::Cpu;
        let mut f = BufReader::new(std::fs::File::open(path)?);
        let ct = gguf_file::Content::read(&mut f).map_err(|e| anyhow!("读 GGUF: {e}"))?;
        let cfg = crate::llama::Config::from_metadata(&ct.metadata)?;
        let mut named = HashMap::new();

        let emb = take_var(&ct, &mut f, &device, "token_embd.weight")?;
        named.insert("token_embd.weight".into(), emb.clone());

        // 输出头：Qwen2 有独立 output.weight，且与 embedding 数据不同（实测 SHA256 不一致），
        // 必须单独加载并训练；SmolLM2 无此张量，复用 embedding（tied）。
        let (head, tied_head) = if ct.tensor_infos.contains_key("output.weight") {
            let h = take_var(&ct, &mut f, &device, "output.weight")?;
            named.insert("output.weight".into(), h.clone());
            (h, false)
        } else {
            (emb.clone(), true)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            // 用 Vec 顺序收集，避免闭包同时可变借用 f
            let names = [
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ];
            let mut vs = Vec::with_capacity(names.len());
            for s in names {
                let n = p(s);
                let v = take_var(&ct, &mut f, &device, &n)?;
                named.insert(n, v.clone());
                vs.push(v);
            }
            // Qwen2 QKV bias：可选，且必须纳入 named 以便导出写回。
            let mut biases: Vec<Option<Var>> = Vec::with_capacity(3);
            for s in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                let n = p(s);
                let b = take_var_opt(&ct, &mut f, &device, &n)?;
                if let Some(ref bv) = b {
                    named.insert(n, bv.clone());
                }
                biases.push(b);
            }
            layers.push(TrainableLayer {
                attn_norm: vs[0].clone(),
                ffn_norm: vs[1].clone(),
                wq: vs[2].clone(),
                wk: vs[3].clone(),
                wv: vs[4].clone(),
                wo: vs[5].clone(),
                w_gate: vs[6].clone(),
                w_up: vs[7].clone(),
                w_down: vs[8].clone(),
                q_bias: biases[0].clone(),
                k_bias: biases[1].clone(),
                v_bias: biases[2].clone(),
            });
        }
        let final_norm = take_var(&ct, &mut f, &device, "output_norm.weight")?;
        named.insert("output_norm.weight".into(), final_norm.clone());

        Ok(Self {
            cfg,
            device,
            emb,
            head,
            tied_head,
            layers,
            final_norm,
            named,
            trainable_from: 0,
        })
    }

    /// 只训练最后 n 层（n=0 表示全量）。返回实际设置值。
    /// 冻结的层在 forward 中用 detached tensor，不进入梯度图，
    /// 因此不分配梯度张量，配合仅含这些层参数的优化器可大幅降低峰值内存。
    pub fn set_trainable_tail(&mut self, n: usize) -> usize {
        if n == 0 {
            // 0 = 全量微调（与默认一致）
            self.trainable_from = 0;
            return self.layers.len();
        }
        let n = n.min(self.layers.len());
        self.trainable_from = self.layers.len().saturating_sub(n);
        n
    }

    /// 返回参与训练的 Var：仅最后 (n_layers - trainable_from) 层的权重/bias。
    /// embedding / head / norm 默认冻结（面积最大，省内存）。
    pub fn vars_for_train(&self) -> Vec<Var> {
        let mut v = Vec::new();
        for l in self.layers.iter().skip(self.trainable_from) {
            v.extend(
                [
                    &l.attn_norm,
                    &l.ffn_norm,
                    &l.wq,
                    &l.wk,
                    &l.wv,
                    &l.wo,
                    &l.w_gate,
                    &l.w_up,
                    &l.w_down,
                ]
                .iter()
                .map(|x| (*x).clone()),
            );
            for b in [&l.q_bias, &l.k_bias, &l.v_bias].into_iter().flatten() {
                v.push(b.clone());
            }
        }
        v
    }

    /// 全部可训练参数（交给 AdamW）。
    pub fn vars(&self) -> Vec<Var> {
        // tied 时 head 与 emb 是同一 Var，只加入一次，避免 AdamW 重复更新。
        let mut v = if self.tied_head {
            vec![self.emb.clone(), self.final_norm.clone()]
        } else {
            vec![self.emb.clone(), self.head.clone(), self.final_norm.clone()]
        };
        for l in &self.layers {
            v.extend(
                [
                    &l.attn_norm,
                    &l.ffn_norm,
                    &l.wq,
                    &l.wk,
                    &l.wv,
                    &l.wo,
                    &l.w_gate,
                    &l.w_up,
                    &l.w_down,
                ]
                .iter()
                .map(|x| (*x).clone()),
            );
            for b in [&l.q_bias, &l.k_bias, &l.v_bias].into_iter().flatten() {
                v.push(b.clone());
            }
        }
        v
    }

    fn rope(&self, seq: usize) -> Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let mut cv = Vec::with_capacity(seq * half);
        let mut sv = Vec::with_capacity(seq * half);
        for pos in 0..seq {
            for i in 0..half {
                let freq = 1.0
                    / self
                        .cfg
                        .rope_base
                        .powf(2.0 * i as f64 / self.cfg.head_dim as f64);
                let a = pos as f64 * freq;
                cv.push(a.cos() as f32);
                sv.push(a.sin() as f32);
            }
        }
        Ok((
            Tensor::from_vec(cv, (seq, half), &self.device)?,
            Tensor::from_vec(sv, (seq, half), &self.device)?,
        ))
    }

    fn apply_rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        // x: [heads, seq, hd]；cos/sin: [seq, half] -> [1, seq, hd]
        let hd = x.dim(D::Minus1)?;
        let half = hd / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let c = Tensor::cat(&[cos, cos], D::Minus1)?.unsqueeze(0)?; // [1,seq,hd]
        let s = Tensor::cat(&[sin, sin], D::Minus1)?.unsqueeze(0)?;
        Ok(x.broadcast_mul(&c)?.add(&rot.broadcast_mul(&s)?)?)
    }

    /// 前向：token ids [seq] -> logits [seq, vocab]。
    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let seq = tokens.dims1()?;
        let (cos, sin) = self.rope(seq)?;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        // embedding 冻结（面积最大，省内存）：用 detached tensor 不进梯度图。
        let emb_t = self.emb.as_detached_tensor();
        let mut x = emb_t.embedding(tokens)?; // [seq,dim]
        let rep = nh / nkv;
        for (li, l) in self.layers.iter().enumerate() {
            let trainable = li >= self.trainable_from;
            // 冻结层用 detached tensor（不分配梯度）；可训练层 clone variable tensor（参与梯度）。
            // 统一用 owned Tensor，避免临时值借用；variable tensor clone 仍共享 is_variable，梯度可回传。
            let pick = |v: &Var| -> Tensor {
                if trainable {
                    v.as_tensor().clone()
                } else {
                    v.as_detached_tensor()
                }
            };
            let an = pick(&l.attn_norm);
            let wq = pick(&l.wq);
            let wk = pick(&l.wk);
            let wv = pick(&l.wv);
            let wo = pick(&l.wo);
            let wg = pick(&l.w_gate);
            let wu = pick(&l.w_up);
            let wd = pick(&l.w_down);
            let xn = rms_norm(&x, &an, eps)?;
            // 布局统一为 [heads, seq, hd]，matmul 在末两维得到 [heads,seq,seq]
            // Qwen2 的 QKV 有 bias [heads*hd]/[nkv*hd]，reshape 前加到 [seq, heads*hd] 上。
            let mut q = lin_t(&wq, &xn)?;
            if let Some(b) = &l.q_bias {
                q = q.broadcast_add(&pick(b))?;
            }
            let q = q.reshape((seq, nh, hd))?.transpose(0, 1)?;
            let mut k = lin_t(&wk, &xn)?;
            if let Some(b) = &l.k_bias {
                k = k.broadcast_add(&pick(b))?;
            }
            let k = k.reshape((seq, nkv, hd))?.transpose(0, 1)?;
            let mut v = lin_t(&wv, &xn)?;
            if let Some(b) = &l.v_bias {
                v = v.broadcast_add(&pick(b))?;
            }
            let v = v.reshape((seq, nkv, hd))?.transpose(0, 1)?;
            let q = self.apply_rope(&q, &cos, &sin)?;
            let k = self.apply_rope(&k, &cos, &sin)?;
            // GQA: 每 nkv 头重复 rep 次（沿 dim0 的头轴）
            let mut kp = Vec::with_capacity(nh);
            let mut vp = Vec::with_capacity(nh);
            for i in 0..nh {
                kp.push(k.narrow(0, i / rep, 1)?);
                vp.push(v.narrow(0, i / rep, 1)?);
            }
            let k = Tensor::cat(&kp, 0)?;
            let v = Tensor::cat(&vp, 0)?;
            let sc = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
            let sc = (sc / (hd as f64).sqrt())?;
            let mask: Vec<f32> = (0..seq)
                .flat_map(|i| (0..seq).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            let sc = sc.broadcast_add(&Tensor::from_vec(mask, (seq, seq), &self.device)?)?;
            let ctx = softmax(&sc, D::Minus1)?
                .matmul(&v)?
                .transpose(0, 1)?
                .reshape((seq, nh * hd))?;
            x = (x + lin_t(&wo, &ctx)?)?;
            let fnorm = pick(&l.ffn_norm);
            let xn2 = rms_norm(&x, &fnorm, eps)?;
            let g = silu(&lin_t(&wg, &xn2)?)?;
            let u = lin_t(&wu, &xn2)?;
            x = (x + lin_t(&wd, &g.mul(&u)?)?)?;
        }
        // final_norm 与 head 冻结（面积大，省内存）
        let xf = rms_norm(&x, &self.final_norm.as_detached_tensor(), eps)?;
        // logits = head @ xf^T = [vocab,seq]，转置成 [seq,vocab]。
        // Qwen2 用独立 output.weight；tied 模型 head==emb，行为与原来一致。
        Ok(self.head.as_detached_tensor().matmul(&xf.t()?)?.t()?)
    }

    /// 把训练后的 f32 权重量化回 Q8_0，写为标准 GGUF（保留原 metadata/tensor 结构）。
    pub fn export_gguf(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        let bytes = std::fs::read(src)?;
        let file = crate::gguf_io::parse_gguf(src)?;
        // 直接以源文件为基底，仅替换张量数据区，确保 tokenizer/chat 模板的 array metadata 一字不改。
        let data_start = crate::exporter::data_start_offset(src)? as usize;
        let mut new_data = bytes[data_start..].to_vec();

        // 逐张量写回对应 offset。关键点：Q8_0 官模里并非全是 Q8_0，
        // norm / rope 等 61 个小张量本身是 F32，必须原样写回 f32 字节；
        // 只有 211 个大权重张量才量化成 Q8_0。若全部量化会缩短数据区，
        // 使后续张量错位，导出模型直接"哑掉"（续写为空）。
        for info in &file.tensors {
            let var = self
                .named
                .get(&info.name)
                .ok_or_else(|| anyhow!("导出时找不到张量 {}", info.name))?;
            let w = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            let qbytes = match info.tensor_type {
                gguf::GGMLType::F32 => {
                    let mut raw = Vec::with_capacity(w.len() * 4);
                    for &v in &w {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    raw
                }
                gguf::GGMLType::Q8_0 => quantize_q8_0(&w)?,
                other => return Err(anyhow!("张量 {} 不支持的 dtype {:?}", info.name, other)),
            };
            let off = info.offset as usize;
            let want = qbytes.len();
            if off + want > new_data.len() {
                return Err(anyhow!("张量 {} 数据越界", info.name));
            }
            new_data[off..off + want].copy_from_slice(&qbytes);
        }

        let mut out = bytes[..data_start].to_vec();
        out.extend_from_slice(&new_data);
        std::fs::write(dst, &out)?;

        // 回读校验
        let check = crate::gguf_io::validate_gguf(dst)?;
        if check.tensors.len() != file.tensors.len() {
            return Err(anyhow!("导出 GGUF 张量数不符"));
        }
        Ok(())
    }
}

/// 统一的可训练模型接口，供训练循环分派（全 f32 / 混合精度）。
pub trait TrainableModel {
    fn forward(&self, tokens: &Tensor) -> Result<Tensor>;
    fn vars_for_train(&self) -> Vec<Var>;
    fn export_gguf(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()>;
    /// 把可训练尾部层以 F16 导出（避免 Q8_0 量化步长抹平小学习率更新）。
    fn export_tail_f16(&self, _src: &std::path::Path, _dst: &std::path::Path) -> Result<()> {
        Err(anyhow!("当前模型不支持 F16 尾部导出"))
    }
    fn trainable_layers(&self) -> usize;
}

impl TrainableModel for TrainableLlama {
    fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        TrainableLlama::forward(self, tokens)
    }
    fn vars_for_train(&self) -> Vec<Var> {
        TrainableLlama::vars_for_train(self)
    }
    fn export_gguf(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        TrainableLlama::export_gguf(self, src, dst)
    }
    fn trainable_layers(&self) -> usize {
        self.layers.len().saturating_sub(self.trainable_from)
    }
}

// ---------- 混合精度后端：冻结层保持 Q8_0，仅尾部 N 层反量化为 f32 Var ----------

/// 冻结层权重：8 个大矩阵保持 Q8_0 QMatMul（前向用量化算子，不反量化、不进梯度图），
/// norm / QKV bias 为 F32 常量 Tensor（小，几 MB）。
struct FrozenLayer {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    w_gate: QMatMul,
    w_up: QMatMul,
    w_down: QMatMul,
    q_bias: Option<Tensor>,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
}

enum HybridLayer {
    Frozen(FrozenLayer),
    Trainable(TrainableLayer),
}

fn take_q<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<QMatMul> {
    let qt = ct
        .tensor(f, name, device)
        .map_err(|e| anyhow!("取张量 {name}: {e}"))?;
    QMatMul::from_qtensor(qt).map_err(|e| anyhow!("QMatMul {name}: {e}"))
}

fn take_f32<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<Tensor> {
    ct.tensor(f, name, device)
        .map_err(|e| anyhow!("取张量 {name}: {e}"))?
        .dequantize(device)
        .map_err(|e| anyhow!("反量化 {name}: {e}"))
}

fn take_f32_opt<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    f: &mut R,
    device: &Device,
    name: &str,
) -> Result<Option<Tensor>> {
    if !ct.tensor_infos.contains_key(name) {
        return Ok(None);
    }
    Ok(Some(take_f32(ct, f, device, name)?))
}

/// 冻结输出头的自定义可微算子。
/// - 前向：`xf @ W^T`（W 为 Q8_0 一次性反quantize 得到的 F16 权重，常驻约 466MB）。
/// - 反向：只回传 `grad @ W` 给输入 xf，完全不计算/不保存 `[dim, vocab]` 的 W 梯度。
///   否则 candle 的 `Op::Matmul` 反向会无条件分配约 933MB 的 rhs_grad 导致 OOM。
struct FrozenHeadOp {
    w: Tensor, // [vocab, dim] F16
}

impl FrozenHeadOp {
    fn linear(&self, xf: &Tensor) -> Result<Tensor> {
        let vocab = self.w.dim(0)?;
        const CHUNK: usize = 4096;
        let mut parts = Vec::with_capacity(vocab.div_ceil(CHUNK));
        for start in (0..vocab).step_by(CHUNK) {
            let len = CHUNK.min(vocab - start);
            let wc = self
                .w
                .narrow(0, start, len)?
                .to_dtype(candle_core::DType::F32)?;
            parts.push(xf.matmul(&wc.t()?)?.detach());
        }
        Ok(Tensor::cat(&parts, D::Minus1)?)
    }

    fn input_grad(&self, grad: &Tensor) -> Result<Tensor> {
        let vocab = self.w.dim(0)?;
        const CHUNK: usize = 4096;
        let mut acc: Option<Tensor> = None;
        for start in (0..vocab).step_by(CHUNK) {
            let len = CHUNK.min(vocab - start);
            let wc = self
                .w
                .narrow(0, start, len)?
                .to_dtype(candle_core::DType::F32)?;
            let part = grad.narrow(D::Minus1, start, len)?.matmul(&wc)?;
            acc = Some(match acc {
                None => part,
                Some(a) => a.add(&part)?,
            });
        }
        acc.ok_or_else(|| anyhow!("FrozenHeadOp 空梯度"))
    }
}

impl CustomOp1 for FrozenHeadOp {
    fn name(&self) -> &'static str {
        "frozen-head-linear"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
    ) -> candle_core::Result<(CpuStorage, candle_core::Shape)> {
        let full = s1.as_slice::<f32>()?;
        let off = l1.start_offset();
        let len = l1.shape().elem_count();
        let slice = full
            .get(off..off + len)
            .ok_or_else(|| candle_core::Error::Msg("FrozenHeadOp 输入切片越界".into()))?;
        let xf = Tensor::from_vec(slice.to_vec(), l1.shape().clone(), &Device::Cpu)?;
        let out = self
            .linear(&xf)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let (st, _) = out.storage_and_layout();
        match &*st {
            Storage::Cpu(cs) => Ok((cs.clone(), out.shape().clone())),
            _ => Err(candle_core::Error::Msg("FrozenHeadOp 仅支持 CPU".into())),
        }
    }

    fn bwd(
        &self,
        _arg: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        Ok(Some(
            self.input_grad(grad_res)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
        ))
    }
}

/// 混合精度可训练 Llama：冻结层保持 Q8_0，仅最后 `tail` 层反量化成 f32 Var 参与 AdamW。
/// 这样 1.5B（1.8GB Q8_0）无需 6GB 全 f32 常驻，可在 8GB 内存下做真实 SFT。
/// 导出时冻结层字节原样保留，只把训练后的尾部 f32 权重按原 dtype 写回。
pub struct HybridTrainableLlama {
    pub cfg: crate::llama::Config,
    pub device: Device,
    /// 冻结 token_embd [vocab, dim]，直接 Q8_0 查表，避免全词表 f32 驻留。
    emb_q: QTensor,
    /// 冻结 output head 的 F16 权重（Qwen2 独立 output.weight；tied 时复用 token_embd）。
    /// 不能直接用 QMatMul（量化前向是 BackpropOp::none()，会切断 loss → 尾部可训练层的梯度）。
    /// 存 F16 而非 F32 以省一半内存；前向按 vocab 分块 matmul，避免 candle 的
    /// Op::Matmul 反向一次性分配 [dim, vocab] ≈ 933MB 的 rhs_grad 触发 OOM。
    head: Tensor,
    final_norm: Tensor,
    layers: Vec<HybridLayer>,
    /// 仅记录可训练尾部层的张量名 → Var（导出写回用；冻结层保留源字节）。
    named: HashMap<String, Var>,
    trainable_from: usize,
}

impl HybridTrainableLlama {
    /// 从 GGUF 加载，`tail` 为可训练尾部层数（至少 1）。
    pub fn load(path: &std::path::Path, tail: usize) -> Result<Self> {
        let device = Device::Cpu;
        let mut f = BufReader::new(std::fs::File::open(path)?);
        let ct = gguf_file::Content::read(&mut f).map_err(|e| anyhow!("读 GGUF: {e}"))?;
        let cfg = crate::llama::Config::from_metadata(&ct.metadata)?;
        let tail = tail.max(1).min(cfg.n_layers);
        let trainable_from = cfg.n_layers - tail;

        let emb_q = ct
            .tensor(&mut f, "token_embd.weight", &device)
            .map_err(|e| anyhow!("取 token_embd: {e}"))?;
        let head_name = if ct.tensor_infos.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let head = ct
            .tensor(&mut f, head_name, &device)
            .map_err(|e| anyhow!("取 {head_name}: {e}"))?
            .dequantize_f16(&device)
            .map_err(|e| anyhow!("反量化 F16 {head_name}: {e}"))?;
        let final_norm = take_f32(&ct, &mut f, &device, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut named = HashMap::new();
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            if i < trainable_from {
                layers.push(HybridLayer::Frozen(FrozenLayer {
                    attn_norm: take_f32(&ct, &mut f, &device, &p("attn_norm.weight"))?,
                    ffn_norm: take_f32(&ct, &mut f, &device, &p("ffn_norm.weight"))?,
                    wq: take_q(&ct, &mut f, &device, &p("attn_q.weight"))?,
                    wk: take_q(&ct, &mut f, &device, &p("attn_k.weight"))?,
                    wv: take_q(&ct, &mut f, &device, &p("attn_v.weight"))?,
                    wo: take_q(&ct, &mut f, &device, &p("attn_output.weight"))?,
                    w_gate: take_q(&ct, &mut f, &device, &p("ffn_gate.weight"))?,
                    w_up: take_q(&ct, &mut f, &device, &p("ffn_up.weight"))?,
                    w_down: take_q(&ct, &mut f, &device, &p("ffn_down.weight"))?,
                    q_bias: take_f32_opt(&ct, &mut f, &device, &p("attn_q.bias"))?,
                    k_bias: take_f32_opt(&ct, &mut f, &device, &p("attn_k.bias"))?,
                    v_bias: take_f32_opt(&ct, &mut f, &device, &p("attn_v.bias"))?,
                }));
            } else {
                let names = [
                    "attn_norm.weight",
                    "ffn_norm.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ];
                let mut vs = Vec::with_capacity(names.len());
                for s in names {
                    let n = p(s);
                    let v = take_var(&ct, &mut f, &device, &n)?;
                    named.insert(n, v.clone());
                    vs.push(v);
                }
                let mut biases: Vec<Option<Var>> = Vec::with_capacity(3);
                for s in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    let n = p(s);
                    let b = take_var_opt(&ct, &mut f, &device, &n)?;
                    if let Some(ref bv) = b {
                        named.insert(n, bv.clone());
                    }
                    biases.push(b);
                }
                layers.push(HybridLayer::Trainable(TrainableLayer {
                    attn_norm: vs[0].clone(),
                    ffn_norm: vs[1].clone(),
                    wq: vs[2].clone(),
                    wk: vs[3].clone(),
                    wv: vs[4].clone(),
                    wo: vs[5].clone(),
                    w_gate: vs[6].clone(),
                    w_up: vs[7].clone(),
                    w_down: vs[8].clone(),
                    q_bias: biases[0].clone(),
                    k_bias: biases[1].clone(),
                    v_bias: biases[2].clone(),
                }));
            }
        }

        Ok(Self {
            cfg,
            device,
            emb_q,
            head,
            final_norm,
            layers,
            named,
            trainable_from,
        })
    }

    fn rope(&self, seq: usize) -> Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let mut cv = Vec::with_capacity(seq * half);
        let mut sv = Vec::with_capacity(seq * half);
        for pos in 0..seq {
            for i in 0..half {
                let freq = 1.0
                    / self
                        .cfg
                        .rope_base
                        .powf(2.0 * i as f64 / self.cfg.head_dim as f64);
                let a = pos as f64 * freq;
                cv.push(a.cos() as f32);
                sv.push(a.sin() as f32);
            }
        }
        Ok((
            Tensor::from_vec(cv, (seq, half), &self.device)?,
            Tensor::from_vec(sv, (seq, half), &self.device)?,
        ))
    }

    fn apply_rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let hd = x.dim(D::Minus1)?;
        let half = hd / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let c = Tensor::cat(&[cos, cos], D::Minus1)?.unsqueeze(0)?;
        let s = Tensor::cat(&[sin, sin], D::Minus1)?.unsqueeze(0)?;
        Ok(x.broadcast_mul(&c)?.add(&rot.broadcast_mul(&s)?)?)
    }

    /// QKV 投影结果 [seq, nh*hd] / [seq, nkv*hd] → 因果注意力输出 [seq, nh*hd]。
    #[allow(clippy::too_many_arguments)]
    fn attn_core(
        &self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal: &Tensor,
        seq: usize,
    ) -> Result<Tensor> {
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let rep = nh / nkv;
        let q = self.apply_rope(&q.reshape((seq, nh, hd))?.transpose(0, 1)?, cos, sin)?;
        let k = self.apply_rope(&k.reshape((seq, nkv, hd))?.transpose(0, 1)?, cos, sin)?;
        let v = v.reshape((seq, nkv, hd))?.transpose(0, 1)?;
        let mut kp = Vec::with_capacity(nh);
        let mut vp = Vec::with_capacity(nh);
        for i in 0..nh {
            kp.push(k.narrow(0, i / rep, 1)?);
            vp.push(v.narrow(0, i / rep, 1)?);
        }
        let k = Tensor::cat(&kp, 0)?;
        let v = Tensor::cat(&vp, 0)?;
        let sc = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
        let sc = (sc / (hd as f64).sqrt())?.broadcast_add(causal)?;
        Ok(softmax(&sc, D::Minus1)?
            .matmul(&v)?
            .transpose(0, 1)?
            .reshape((seq, nh * hd))?)
    }

    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let seq = tokens.dims1()?;
        let (cos, sin) = self.rope(seq)?;
        let eps = self.cfg.rms_eps;
        let mask: Vec<f32> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let causal = Tensor::from_vec(mask, (seq, seq), &self.device)?;
        // Q8_0 直接查表，结果不进入梯度图。
        let mut x = self.emb_q.embedding(tokens)?;
        for l in &self.layers {
            match l {
                HybridLayer::Frozen(fl) => {
                    let xn = rms_norm(&x, &fl.attn_norm, eps)?;
                    let mut q = fl.wq.forward(&xn)?;
                    if let Some(b) = &fl.q_bias {
                        q = q.broadcast_add(b)?;
                    }
                    let mut k = fl.wk.forward(&xn)?;
                    if let Some(b) = &fl.k_bias {
                        k = k.broadcast_add(b)?;
                    }
                    let mut v = fl.wv.forward(&xn)?;
                    if let Some(b) = &fl.v_bias {
                        v = v.broadcast_add(b)?;
                    }
                    let ctx = self.attn_core(q, k, v, &cos, &sin, &causal, seq)?;
                    x = x.add(&fl.wo.forward(&ctx)?)?;
                    let xn2 = rms_norm(&x, &fl.ffn_norm, eps)?;
                    let g = silu(&fl.w_gate.forward(&xn2)?)?;
                    let u = fl.w_up.forward(&xn2)?;
                    x = x.add(&fl.w_down.forward(&g.mul(&u)?)?)?;
                }
                HybridLayer::Trainable(tl) => {
                    let xn = rms_norm(&x, tl.attn_norm.as_tensor(), eps)?;
                    let mut q = lin_t(tl.wq.as_tensor(), &xn)?;
                    if let Some(b) = &tl.q_bias {
                        q = q.broadcast_add(b.as_tensor())?;
                    }
                    let mut k = lin_t(tl.wk.as_tensor(), &xn)?;
                    if let Some(b) = &tl.k_bias {
                        k = k.broadcast_add(b.as_tensor())?;
                    }
                    let mut v = lin_t(tl.wv.as_tensor(), &xn)?;
                    if let Some(b) = &tl.v_bias {
                        v = v.broadcast_add(b.as_tensor())?;
                    }
                    let ctx = self.attn_core(q, k, v, &cos, &sin, &causal, seq)?;
                    x = x.add(&lin_t(tl.wo.as_tensor(), &ctx)?)?;
                    let xn2 = rms_norm(&x, tl.ffn_norm.as_tensor(), eps)?;
                    let g = silu(&lin_t(tl.w_gate.as_tensor(), &xn2)?)?;
                    let u = lin_t(tl.w_up.as_tensor(), &xn2)?;
                    x = x.add(&lin_t(tl.w_down.as_tensor(), &g.mul(&u)?)?)?;
                }
            }
        }
        let xf = rms_norm(&x, &self.final_norm, eps)?;
        // 自定义可微算子：梯度只回传输入，不产生 933MB 的输出头权重梯度。
        Ok(xf.apply_op1(FrozenHeadOp {
            w: self.head.clone(),
        })?)
    }

    /// 只写回可训练尾部层，冻结层字节完全保留。
    /// 流式复制：不在内存里同时驻留多份 1.8GB 文件，避免 8GB 机器导出时 OOM。
    pub fn export_gguf(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom, Write};
        let file = crate::gguf_io::parse_gguf(src)?;
        let data_start = crate::exporter::data_start_offset(src)? as usize;
        let file_len = std::fs::metadata(src)?.len() as usize;
        let mut fin = std::io::BufReader::new(std::fs::File::open(src)?);
        let mut fout = std::io::BufWriter::new(std::fs::File::create(dst)?);
        // 1) 复制 header/metadata/tensor-info（通常几十 KB）
        std::io::copy(&mut fin.by_ref().take(data_start as u64), &mut fout)?;
        // 2) 流式复制数据区，遇到可训练张量 offset 时原地替换为新权重字节。
        //    file.tensors 按 offset 升序排列，因此单趟顺序扫描即可。
        let mut cur = data_start;
        for info in &file.tensors {
            let Some(var) = self.named.get(&info.name) else {
                continue; // 冻结层：保留源字节
            };
            let abs = data_start + info.offset as usize;
            if abs < cur {
                return Err(anyhow!("张量 {} 区间重叠", info.name));
            }
            std::io::copy(&mut fin.by_ref().take((abs - cur) as u64), &mut fout)?;
            let w = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            let qbytes = match info.tensor_type {
                gguf::GGMLType::F32 => {
                    let mut raw = Vec::with_capacity(w.len() * 4);
                    for &v in &w {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    raw
                }
                gguf::GGMLType::Q8_0 => quantize_q8_0(&w)?,
                other => return Err(anyhow!("张量 {} 不支持的 dtype {:?}", info.name, other)),
            };
            let n: usize = info.dimensions.iter().map(|&d| d as usize).product();
            let expect = match info.tensor_type {
                gguf::GGMLType::F32 => n * 4,
                gguf::GGMLType::Q8_0 => (n / 32) * 34,
                _ => unreachable!(),
            };
            if qbytes.len() != expect {
                return Err(anyhow!(
                    "张量 {} 写回长度不符: {} vs {}",
                    info.name,
                    qbytes.len(),
                    expect
                ));
            }
            fout.write_all(&qbytes)?;
            cur = abs + qbytes.len();
        }
        // 3) 复制尾部剩余字节
        fin.seek(SeekFrom::Start(cur as u64))?;
        std::io::copy(&mut fin, &mut fout)?;
        fout.flush()?;
        drop(fout);
        let check = crate::gguf_io::validate_gguf(dst)?;
        if check.tensors.len() != file.tensors.len()
            || std::fs::metadata(dst)?.len() as usize != file_len
        {
            return Err(anyhow!("导出 GGUF 结构或长度不符"));
        }
        Ok(())
    }

    /// 把可训练尾部层以 F16 导出：原地 patch tensor-info 的 dtype/offset，
    /// 把训练后的 F16 权重追加到文件末尾，冻结层字节完全保留。
    /// 解决 Q8_0 量化步长抹平小学习率微调更新的问题。
    pub fn export_tail_f16(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        use std::io::{Read, Write};
        let (data_start, slots) = crate::exporter::layout_info(src)?;
        let orig_len = std::fs::metadata(src)?.len();
        let append_base = orig_len.div_ceil(32) * 32;
        let mut new_off = append_base - data_start;
        let mut patches: Vec<(usize, u64, Vec<u8>)> = Vec::new();
        for (i, slot) in slots.iter().enumerate() {
            let Some(var) = self.named.get(&slot.name) else {
                continue;
            };
            let w = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            let mut f16 = Vec::with_capacity(w.len() * 2);
            for &v in &w {
                f16.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            patches.push((i, new_off, f16));
            new_off += (patches.last().unwrap().2.len() as u64).div_ceil(32) * 32;
        }
        let mut fin = std::io::BufReader::new(std::fs::File::open(src)?);
        let mut head = vec![0u8; data_start as usize];
        fin.read_exact(&mut head)?;
        for &(i, off, _) in &patches {
            let slot = &slots[i];
            let dp = slot.dtype_pos as usize;
            let op = slot.offset_pos as usize;
            head[dp..dp + 4].copy_from_slice(&1u32.to_le_bytes()); // GGMLType::F16
            head[op..op + 8].copy_from_slice(&off.to_le_bytes());
        }
        let mut fout = std::io::BufWriter::new(std::fs::File::create(dst)?);
        fout.write_all(&head)?;
        std::io::copy(&mut fin.by_ref().take(orig_len - data_start), &mut fout)?;
        let pad = (append_base - orig_len) as usize;
        if pad > 0 {
            fout.write_all(&vec![0u8; pad])?;
        }
        for (_, _, f16) in &patches {
            fout.write_all(f16)?;
            let p = (32 - f16.len() % 32) % 32;
            if p > 0 {
                fout.write_all(&vec![0u8; p])?;
            }
        }
        fout.flush()?;
        drop(fout);
        let check = crate::gguf_io::validate_gguf(dst)?;
        if check.tensors.len() != slots.len() {
            return Err(anyhow!("F16 导出 GGUF 张量数不符"));
        }
        Ok(())
    }
}

impl TrainableModel for HybridTrainableLlama {
    fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        HybridTrainableLlama::forward(self, tokens)
    }
    fn export_tail_f16(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        HybridTrainableLlama::export_tail_f16(self, src, dst)
    }
    fn vars_for_train(&self) -> Vec<Var> {
        let mut v = Vec::new();
        for l in self.layers.iter().skip(self.trainable_from) {
            if let HybridLayer::Trainable(tl) = l {
                v.extend(
                    [
                        &tl.attn_norm,
                        &tl.ffn_norm,
                        &tl.wq,
                        &tl.wk,
                        &tl.wv,
                        &tl.wo,
                        &tl.w_gate,
                        &tl.w_up,
                        &tl.w_down,
                    ]
                    .iter()
                    .map(|x| (*x).clone()),
                );
                for b in [&tl.q_bias, &tl.k_bias, &tl.v_bias].into_iter().flatten() {
                    v.push(b.clone());
                }
            }
        }
        v
    }
    fn export_gguf(&self, src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
        HybridTrainableLlama::export_gguf(self, src, dst)
    }
    fn trainable_layers(&self) -> usize {
        self.layers.len().saturating_sub(self.trainable_from)
    }
}

/// Q8_0 量化：每 32 个 f32 一个 block -> [f16 scale][32×i8]。
pub fn quantize_q8_0(w: &[f32]) -> Result<Vec<u8>> {
    const QK: usize = 32;
    if !w.len().is_multiple_of(QK) {
        return Err(anyhow!("Q8_0 量化要求元素数是 32 的倍数，实际 {}", w.len()));
    }
    let mut out = Vec::with_capacity(w.len() / QK * 34);
    for chunk in w.chunks(QK) {
        let amax = chunk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let dh = f16::from_f32(d);
        out.extend_from_slice(&dh.to_le_bytes());
        let d_inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        for &v in chunk {
            let q = (v * d_inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Q8_0 反量化（用于自测量化误差）。
pub fn dequantize_q8_0(bytes: &[u8]) -> Result<Vec<f32>> {
    const QK: usize = 32;
    if !bytes.len().is_multiple_of(34) {
        return Err(anyhow!("Q8_0 数据长度非 34 倍数"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 34 * QK);
    for blk in bytes.chunks(34) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for &q in &blk[2..] {
            out.push((q as i8 as f32) * d);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_roundtrip_error_small() {
        let w: Vec<f32> = (0..256)
            .map(|i| ((i as f32 * 0.7).sin()) * (i % 7) as f32 / 7.0)
            .collect();
        let q = quantize_q8_0(&w).unwrap();
        assert_eq!(q.len(), 256 / 32 * 34);
        let back = dequantize_q8_0(&q).unwrap();
        let max_err = w
            .iter()
            .zip(&back)
            .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(max_err < 0.01, "Q8_0 量化误差过大: {max_err}");
    }
}
