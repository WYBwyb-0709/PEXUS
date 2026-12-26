//! `llm-core` —— Rust LLM 核心库骨架。
//!
//! 这个 crate 有双重身份：
//! 1. **工程骨架**：把 LLM 推理真正要用的计算能力固化成一组可编译、可测试的类型，
//!    后续加 Transformer 层、KV-Cache、采样循环时直接在对应模块上扩展。
//! 2. **编译链冒烟载体**：整套依赖（ndarray / half / tokenizers / rand / rayon）
//!    在这里被真实编译、链接并执行一遍，作为 Rust 编译链是否健康的判定依据。

pub mod precision;
pub mod sampling;
pub mod tensor;
pub mod tokenizer;

pub use precision::{dequantize_i8, quantize_i8, QuantizedI8};
pub use sampling::{sample, SamplingParams};
pub use tensor::{rms_norm, softmax, Tensor2};
pub use tokenizer::{encode_ids, toy_tokenizer};
