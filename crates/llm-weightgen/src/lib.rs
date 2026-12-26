//! `llm-weightgen` —— 以 Rust 为核心的 LLM 工具链。
//!
//! 两条路线：
//!
//! 1. **能讲话的推理**（`llama` + `chat`）：直接加载精挑细选的官模 GGUF
//!    （SmolLM2-135M-Instruct Q8_0），用 candle 的量化矩阵乘做纯 CPU
//!    自回归生成，配 KV cache 增量解码。这是"起码能正常讲话"的核心。
//!
//! 2. **权重生成器**（`generator` + `train` + `gguf_io`）：5M 参数条件生成器，
//!    输入能力描述文本，输出结构合法的 GGUF。注意能力边界：该生成器产出的是
//!    可被解析的 GGUF 演示权重，不承诺下游模型真的获得描述中的能力。

pub mod chat;
pub mod exporter;
pub mod generator;
pub mod gguf_io;
pub mod hyper;
pub mod llama;
pub mod sft;
pub mod sft_train;
pub mod tiny;
pub mod train;
