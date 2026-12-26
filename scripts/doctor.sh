#!/usr/bin/env bash
# ======================================================================
# Rust 编译链体检脚本 —— 一键确认「装好了、配对了、跑得通」
# 用法：bash scripts/doctor.sh
# ======================================================================
set -uo pipefail

PASS=0
FAIL=0
ok()   { printf '  \033[32m✔\033[0m %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31m✘\033[0m %s\n' "$1"; FAIL=$((FAIL+1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$1"; }

export PATH="$HOME/.cargo/bin:$PATH"
export SCCACHE_ALLOW_INCREMENTAL=cache
cd "$(dirname "$0")/.." || exit 1

head_ "1. 工具链版本"
if command -v rustc >/dev/null 2>&1; then
  ok "rustc $(rustc --version)"
  ok "cargo $(cargo --version)"
  ok "rustup $(rustup --version | head -1)"
else
  bad "rustc 未找到（~/.cargo/bin 是否在 PATH 中？）"
fi

head_ "2. 组件与工具链完整性"
for c in rustfmt clippy rust-src; do
  if rustup component list --installed 2>/dev/null | grep -q "$c"; then
    ok "组件 $c 已安装"
  else
    bad "组件 $c 缺失（rustup component add $c）"
  fi
done

head_ "3. 原生工具（Rust 之外的系统依赖）"
for t in gcc cc g++ make cmake ld.lld git; do
  if command -v "$t" >/dev/null 2>&1; then
    ok "$t -> $(command -v "$t")"
  else
    bad "$t 缺失"
  fi
done

head_ "4. SIMD 能力（决定 LLM 推理性能）"
FEATS=$(rustc --print cfg -C target-cpu=native 2>/dev/null | grep target_feature | tr -d '"' | tr '\n' ' ')
for f in avx2 fma f16c avx512f avx512bw avx512vl avx512bf16 avx512vnni; do
  if echo "$FEATS" | grep -qw "$f"; then ok "$f"; else bad "$f 未启用"; fi
done

head_ "5. 编译加速与开发工具"
if grep -q "fuse-ld=lld" "$HOME/.cargo/config.toml" 2>/dev/null; then
  ok "链接器已切到 LLVM lld"
else
  bad "cargo config 未启用 lld"
fi
if grep -q "target-cpu=native" "$HOME/.cargo/config.toml" 2>/dev/null; then
  ok "已启用 target-cpu=native（AVX-512/BF16）"
else
  bad "cargo config 未启用 target-cpu=native"
fi
if command -v sccache >/dev/null 2>&1; then
  ok "sccache $(sccache --version | head -1)"
  if [ "${SCCACHE_ALLOW_INCREMENTAL:-}" = "cache" ]; then
    ok "SCCACHE_ALLOW_INCREMENTAL=cache 已生效"
  else
    bad "SCCACHE_ALLOW_INCREMENTAL 未设为 cache，增量构建无法进缓存"
  fi
else
  bad "sccache 未安装"
fi
for t in maturin cargo-watch cargo-add; do
  if command -v "$t" >/dev/null 2>&1; then ok "$t"; else bad "$t 未安装"; fi
done

head_ "6. 依赖网络（crates.io）"
if curl -sS --max-time 15 -o /dev/null -w '%{http_code}' https://index.crates.io/config.json 2>/dev/null | grep -q '^200$'; then
  ok "crates.io 稀疏索引可达"
else
  bad "crates.io 不可达（可切换 rsproxy 镜像，见 ~/.cargo/config.toml）"
fi

head_ "7. 编译 / 静态检查 / 运行"
if cargo build --release >/tmp/doctor-build.log 2>&1; then
  ok "cargo build --release 成功"
else
  bad "cargo build --release 失败（详见 /tmp/doctor-build.log）"
  tail -20 /tmp/doctor-build.log
fi

if cargo clippy --all-targets -- -D warnings >/tmp/doctor-clippy.log 2>&1; then
  ok "cargo clippy 无告警"
else
  bad "clippy 存在告警（详见 /tmp/doctor-clippy.log）"
fi

if cargo fmt --all --check >/tmp/doctor-fmt.log 2>&1; then
  ok "cargo fmt --check 通过"
else
  bad "格式不符合 rustfmt（cargo fmt --all 可修复）"
fi

if cargo test --release -p llm-weightgen --lib >/tmp/doctor-test.log 2>&1; then
  ok "cargo test 全部通过"
else
  bad "测试失败（详见 /tmp/doctor-test.log）"
  tail -20 /tmp/doctor-test.log
fi

if [ -x target/release/llm-cli ] && ./target/release/llm-cli; then
  ok "冒烟程序运行通过"
else
  bad "冒烟程序运行失败"
fi

head_ "8. LLM 能力："能正常讲话" + 导出闭环"
if [ -f data/smollm2-135m-q8.gguf ] && [ -x target/release/llm-weightgen ]; then
  SAMPLE=$(./target/release/llm-weightgen complete -p "The capital of France is" --max-new 16 2>/dev/null)
  if echo "$SAMPLE" | grep -qi "paris"; then
    ok "官模续写正常：$SAMPLE"
  else
    bad "续写未产出可读内容：$SAMPLE"
  fi
  if ./target/release/llm-weightgen export >/tmp/doctor-export.log 2>&1 \
     && grep -q "导出模型回读生成" /tmp/doctor-export.log; then
    ok "导出→回读→能说话闭环通过"
  else
    bad "导出闭环失败（详见 /tmp/doctor-export.log）"
  fi
  if grep -q "88c3d57e" WEIGHT_PROVENANCE.md 2>/dev/null; then
    ok "权重信任链文档已固化（含字节级哈希对账）"
  else
    bad "缺少权重信任链文档"
  fi
else
  bad "缺少官模 GGUF 或 release 二进制"
fi

head_ "9. Pexus Socius：LLM 逐 token 输出权重字节协议"
if [ -x target/release/pexus-socius ]; then
  if ./target/release/pexus-socius core --out /tmp/doctor-pexus-core.gguf >/tmp/doctor-pexus.log 2>&1 \
     && grep -q "前向验证: logits shape=" /tmp/doctor-pexus.log; then
    ok "Core 权重加载并前向推理通过"
  else
    bad "Core 权重构建/前向失败"
  fi
  if [ -f data/pexus/pexus_generator.safetensors ]; then
    ./target/release/pexus-socius generate \
      --model data/pexus/pexus_generator.safetensors \
      --out /tmp/doctor-pexus-out.b64 >/tmp/doctor-pexus-gen.log 2>&1
    if [ "$(wc -c < /tmp/doctor-pexus-out.b64)" -eq 4140 ] \
       && ./target/release/pexus-socius verify \
            --input /tmp/doctor-pexus-out.b64 \
            --out /tmp/doctor-pexus-from-llm.gguf >/tmp/doctor-pexus-verify.log 2>&1 \
       && grep -q "协议验收通过" /tmp/doctor-pexus-verify.log; then
      ok "LLM 输出 -> 解码 -> SHA256 -> 加载 -> 前向 协议验收通过"
    else
      bad "LLM 权重字节协议验收未通过（详见 /tmp/doctor-pexus-verify.log）"
    fi
  else
    bad "缺少生成器权重 data/pexus/pexus_generator.safetensors"
  fi
else
  bad "缺少 pexus-socius release 二进制"
fi

printf '\n────────────────────────────\n'
printf '结果：\033[32m通过 %d\033[0m / \033[31m失败 %d\033[0m\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ] || exit 1
