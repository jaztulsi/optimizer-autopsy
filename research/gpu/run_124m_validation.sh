#!/bin/bash
# Runner B: the 124M validation block on the AMD MI300X (ROCm). From the repo root, inside the ROCm container:
#   OA_CKPT=/a/folder/outside/the/repo bash research/gpu/run_124m_validation.sh
# Spends GPU-hours: run only on Jasraj's go-ahead. Holds no host, token or password.
# Order: preflight, data (100M tokens of fineweb-edu, once), the noop gate (stops everything unless max|d| = 0),
# then tiers 1-4 over the seeds, a summary after each tier. Resumable: done arms are skipped; OA_HOURS caps the
# GPU time over all sessions (default 5). Results: results/mi300x_124m_validation/ (seed*.json, summary.json).
set -u
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=disabled
PY=${PY:-python}
export OA_OUT=${OA_OUT:-results/mi300x_124m_validation}
export OA_CKPT=${OA_CKPT:?set OA_CKPT to a folder outside the repo (about 1.5 GB a seed)}
SEEDS=${OA_SEEDS:-1 2 3 4 5}
mkdir -p "$OA_OUT" "$OA_CKPT"
exec > >(tee -a "$OA_OUT/run.log") 2>&1
echo "=== start $(date -u +%FT%TZ) code $(git rev-parse --short HEAD)"
$PY -c "from research.harness.preflight import check_env; check_env()" || exit 1
[ -e "$OA_CKPT/data/llm124m_100m/val.bin" ] || $PY -c "
import dataclasses, sys
from research.data.prepare import PRESETS, prepare
prepare(dataclasses.replace(PRESETS['llm124m'], name='llm124m_100m', target_tokens=100_000_000), sys.argv[1])
" "$OA_CKPT/data" || exit 1
$PY -m research.gpu.run_124m_validation --gate || { echo "gate failed: nothing else runs"; exit 1; }
for tier in 1 2 3 4; do
  for s in $SEEDS; do
    $PY -m research.gpu.run_124m_validation --seed "$s" --tier "$tier"
    rc=$?
    [ $rc -eq 3 ] && { echo "GPU-hour cap reached"; $PY -m research.gpu.run_124m_validation --summarize; exit 0; }
    [ $rc -ne 0 ] && echo "seed $s tier $tier failed (rc $rc); going on"
  done
  $PY -m research.gpu.run_124m_validation --summarize
done
echo "=== done $(date -u +%FT%TZ)"
