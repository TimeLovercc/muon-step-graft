#!/usr/bin/env bash
# One-off CPU precheck of the frozen fallback base smollm3-3b (no GPU; same steps as run_stage1.sh --precheck, BASE swapped).
set -euo pipefail
cd /home/zzg5107/orca/workspaces/muon_step_graft/personal
BASE=smollm3-3b
DATA=/home/zzg5107/muon_step_graft_work/$BASE/data
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export UV_PROJECT_ENVIRONMENT=/home/zzg5107/muon_step_graft_work/venv UV_CACHE_DIR=/home/zzg5107/muon_step_graft_work/uv_cache
cp /home/zzg5107/muon_step_graft_work/olmo2-1b/data/MetaMathQA-395K.json /home/zzg5107/muon_step_graft_work/olmo2-1b/data/llama2_tokenizer.json $DATA/
uv run --locked python -I -c "
from huggingface_hub import hf_hub_download, snapshot_download
import shutil, sys
sys.path.insert(0, 'scripts')
from bases import BASES
repo, rev = BASES['$BASE']
shutil.copy(hf_hub_download(repo, 'tokenizer.json', revision=rev), '$DATA/base_tokenizer.json')
print(snapshot_download(repo, revision=rev))
" | tail -n 1 > $DATA/base_model_dir.txt
uv run --locked python -I scripts/build_subset.py $DATA/MetaMathQA-395K.json $DATA/llama2_tokenizer.json $DATA/base_tokenizer.json $DATA
grep -q db17be9148342ed4969ea9f94700f19a2ece2be39192958e4d648fc5a6c7106f $DATA/manifest.json
uv run --locked python -I scripts/precheck.py $BASE $DATA/train.jsonl $DATA/MetaMathQA-395K.json
sha256sum $DATA/train.jsonl
echo PRECHECK_DONE
