//! 基准：把 GGUF 全权重反量化为可训练 Var，跑 1 步 Llama forward+backward，测耗时。
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor, Var, D};
use candle_nn::ops::{rms_norm, silu, softmax};
use std::io::BufReader;
use std::time::Instant;

fn tv(ct: &gguf_file::Content, f: &mut BufReader<std::fs::File>, d: &Device, n: &str) -> Var {
    let q = ct.tensor(f, n, d).unwrap().dequantize(d).unwrap();
    Var::from_tensor(&q).unwrap()
}
/// w:[out,in], x:[...,in] -> [...,out]
fn lin(w: &Var, x: &Tensor) -> Tensor {
    x.matmul(&w.as_tensor().t().unwrap()).unwrap()
}

fn main() {
    let dev = Device::Cpu;
    let p = std::path::Path::new("data/smollm2-135m-q8.gguf");
    let t0 = Instant::now();
    let mut f = BufReader::new(std::fs::File::open(p).unwrap());
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let (_dim, nl, nh, nkv, hd, _ffn, eps) = (576usize, 30, 9, 3, 64, 1536, 1e-5f32);
    let emb = tv(&ct, &mut f, &dev, "token_embd.weight");
    #[allow(non_snake_case)]
    let mut L = Vec::new();
    for i in 0..nl {
        let p = format!("blk.{i}");
        L.push((
            tv(&ct, &mut f, &dev, &format!("{p}.attn_norm.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.ffn_norm.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.attn_q.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.attn_k.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.attn_v.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.attn_output.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.ffn_gate.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.ffn_up.weight")),
            tv(&ct, &mut f, &dev, &format!("{p}.ffn_down.weight")),
        ));
    }
    let fin = tv(&ct, &mut f, &dev, "output_norm.weight");
    println!(
        "反量化+建Var {:?}  参数~{:.1}M",
        t0.elapsed(),
        (49152f64 * 576.
            + nl as f64 * (576. * 576. * 3. + 192. * 576. * 2. + 1536. * 576. * 3. + 576. * 2.))
            / 1e6
    );

    let seq = 64usize;
    let toks = Tensor::new(
        (0..seq)
            .map(|i| (i % 1000) as u32)
            .collect::<Vec<_>>()
            .as_slice(),
        &dev,
    )
    .unwrap();
    let t1 = Instant::now();
    let mut x = emb.as_tensor().embedding(&toks).unwrap(); // [seq,dim]
    for (an, fnn, wq, wk, wv, wo, wg, wu, wd) in &L {
        let xn = rms_norm(&x, an.as_tensor(), eps).unwrap();
        let q = lin(wq, &xn)
            .reshape((seq, nh, hd))
            .unwrap()
            .transpose(0, 1)
            .unwrap(); // [nh,seq,hd]
        let k = lin(wk, &xn)
            .reshape((seq, nkv, hd))
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let v = lin(wv, &xn)
            .reshape((seq, nkv, hd))
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let rep = nh / nkv;
        let k = Tensor::cat(
            &(0..nh)
                .map(|i| k.narrow(0, i / rep, 1).unwrap())
                .collect::<Vec<_>>(),
            0,
        )
        .unwrap();
        let v = Tensor::cat(
            &(0..nh)
                .map(|i| v.narrow(0, i / rep, 1).unwrap())
                .collect::<Vec<_>>(),
            0,
        )
        .unwrap();
        let sc = q
            .matmul(&k.transpose(D::Minus2, D::Minus1).unwrap())
            .unwrap();
        let sc = (sc / (hd as f64).sqrt()).unwrap();
        let mask_v: Vec<f32> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| if j > i { f32::NEG_INFINITY } else { 0. }))
            .collect();
        let sc = sc
            .broadcast_add(&Tensor::from_vec(mask_v, (seq, seq), &dev).unwrap())
            .unwrap();
        let ctx = softmax(&sc, D::Minus1)
            .unwrap()
            .matmul(&v)
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .reshape((seq, nh * hd))
            .unwrap();
        x = (x + lin(wo, &ctx)).unwrap();
        let xn2 = rms_norm(&x, fnn.as_tensor(), eps).unwrap();
        let g = silu(&lin(wg, &xn2)).unwrap();
        let u = lin(wu, &xn2);
        x = (x + lin(wd, &g.mul(&u).unwrap())).unwrap();
    }
    let xf = rms_norm(&x, fin.as_tensor(), eps).unwrap();
    let logits = emb.as_tensor().matmul(&xf.t().unwrap()).unwrap(); // [seq,vocab]
    println!(
        "forward(seq={seq}) {:?} shape={:?}",
        t1.elapsed(),
        logits.dims()
    );

    let t2 = Instant::now();
    let target = Tensor::new(
        (100..100 + seq)
            .map(|i| i as u32)
            .collect::<Vec<_>>()
            .as_slice(),
        &dev,
    )
    .unwrap();
    let loss = candle_nn::loss::cross_entropy(&logits.t().unwrap(), &target).unwrap();
    let _grads = loss.backward().unwrap();
    println!(
        "backward {:?} loss={:.4} grads=ok",
        t2.elapsed(),
        loss.to_scalar::<f32>().unwrap(),
    );
}
