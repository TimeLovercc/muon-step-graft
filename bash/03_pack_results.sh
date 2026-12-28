#!/usr/bin/env bash
# Pack all experiment readouts, per-item eval records, training logs, and manifests (no model weights or raw datasets)
# into a single tarball under outputs/ to send back.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p "$ROOT/outputs"
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
ARCHIVE="$ROOT/outputs/mgs_results_${STAMP}.tar.gz"

TARGETS=()
for base in olmo2-1b smollm3-3b qwen2.5-1.5b; do
  [ -d "work/$base" ] && TARGETS+=("work/$base")
done
if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "No work/<base> directories found under $ROOT/work/" >&2
  exit 1
fi

tar -czf "$ARCHIVE" \
  --exclude='*/model' \
  --exclude='*/model/*' \
  --exclude='*/guard_selftest_work' \
  --exclude='*/guard_selftest_work/*' \
  --exclude='*.safetensors' \
  --exclude='*.bin' \
  --exclude='*.pt' \
  --exclude='*/MetaMathQA-395K.json' \
  --exclude='*/train.jsonl' \
  --exclude='*/eval.jsonl' \
  --exclude='*/llama2_tokenizer.json' \
  --exclude='*/base_tokenizer.json' \
  "${TARGETS[@]}"

ls -lh "$ARCHIVE"
sha256sum "$ARCHIVE"
