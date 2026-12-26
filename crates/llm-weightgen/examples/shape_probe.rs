use candle_core::quantized::gguf_file;
use std::io::BufReader;
fn main() {
    let p = std::path::Path::new("data/smollm2-135m-q8.gguf");
    let mut f = BufReader::new(std::fs::File::open(p).unwrap());
    let ct = gguf_file::Content::read(&mut f).unwrap();
    for name in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.0.attn_norm.weight",
        "output_norm.weight",
    ] {
        let info = &ct.tensor_infos[name];
        let qt = ct.tensor(&mut f, name, &candle_core::Device::Cpu).unwrap();
        let dq = qt.dequantize(&candle_core::Device::Cpu).unwrap();
        println!(
            "{name:28} gguf_shape={:?} dequant_shape={:?}",
            info.shape,
            dq.dims()
        );
    }
}
