#!/usr/bin/env bash
# PEXUS 发布脚本：推送代码并创建 MIT release
# 用法：PEXUS_TOKEN=<github_token> bash scripts/publish_pexus.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PEXUS_TOKEN:?请设置 PEXUS_TOKEN}"
TAG="${1:-v0.1.0}"
REPO="WYBwyb-0709/PEXUS"

echo "=== [1/3] 推送 main ==="
git push "https://${PEXUS_TOKEN}@github.com/${REPO}.git" HEAD:main --force

echo "=== [2/3] 创建 tag ${TAG} ==="
curl -sf -X POST "https://api.github.com/repos/${REPO}/git/refs" \
  -H "Authorization: Bearer ${PEXUS_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  -d "{\"ref\":\"refs/tags/${TAG}\",\"sha\":\"$(git rev-parse HEAD)\"}" \
  >/dev/null || echo "tag 已存在或创建失败，继续"

echo "=== [3/3] 创建 release ${TAG} ==="
curl -sf -X POST "https://api.github.com/repos/${REPO}/releases" \
  -H "Authorization: Bearer ${PEXUS_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  -d "{
    \"tag_name\": \"${TAG}\",
    \"name\": \"PEXUS ${TAG} (MIT)\",
    \"body\": \"## PEXUS / Pexus Socius\\n\\n自研 LLM 在推理时逐 token 输出 GGUF 权重字节（base64 编码），解码后经 SHA256 校验、Llama::load 加载并前向推理。\\n\\n- 协议与 schema: PROTOCOL.md\\n- 一键复现: bash scripts/run_pexus.sh\\n- 许可: MIT License\\n\",
    \"draft\": false,
    \"prerelease\": false
  }" | python3 -c "import sys,json; d=json.load(sys.stdin); print('release:', d.get('html_url'), 'err:', d.get('message'))"
