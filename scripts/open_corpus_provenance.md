# 开源语料来源查证记录（v4）

按「多方查证、高 star、口碑好、许可明确」原则，经 GitHub API / HF datasets-server 一手核实后选用：

| 来源 | stars | 许可 | 用途 |
|---|---|---|---|
| `sunface/rust-course` | 31,277 | 社区教程 | 中文 Rust 教程（中文讲解 + Rust 代码，最契合「中文提示词 + Rust」） |
| `rust-lang-cn/book-cn` | 1,041 | Apache-2.0 | 官方 Rust 书中文翻译 |
| `rust-lang/book` | 18,784 | CC/NOASSERTION | 官方 Rust 书 |
| `rust-lang/rust-by-example` | 8,193 | Apache-2.0 | 官方 Rust 示例 |
| `tokio-rs/tokio` | 34,178 | MIT | 真实高质量 Rust 异步源码 |
| `BurntSushi/ripgrep` | 71,282 | Unlicense | 真实高质量 Rust 系统源码 |
| `clap-rs/clap` | 17,079 | Apache-2.0 | 真实 Rust CLI 源码 |
| `serde-rs/serde` | 11,252 | Apache-2.0 | 真实 Rust 序列化源码 |
| `wikimedia/wikipedia` (20231101.zh) | — | CC BY-SA | 通用中文通顺度与知识（取 1 分片 23 万条，抽样 1.2 万条） |

清洗与配比脚本：`scripts/build_open_corpus.py`、`scripts/make_open_corpus.py`。
详细结果与评测见 `reports/selfbuilt_report.md` §5。
