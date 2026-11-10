#!/bin/bash
# Durable launch queue for one GPU worker (seed-major; paired cells interleaved).
# Usage: scripts/iclr2027_queue.sh <worker> <snapshot Source dir> "<job>;<job>..."  job = "FAMILY[,FAMILY]:SEED[,SEED]"
# Each worker has its own runner root (one runner lock per root). Re-running the same
# command resumes: completed runs are skipped (--resume).
set -u
worker=$1; code=$2; jobs=$3
cd /workspace/FCL-cross-classifier/Source
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=outputs/iclr2027_runs/$worker
mkdir -p "$root"
IFS=';' read -ra list <<< "$jobs"
for job in "${list[@]}"; do
  fams=${job%%:*}; seeds=${job##*:}
  only=(); for f in ${fams//,/ }; do only+=(--only "$f"); done
  echo "$(date -u +%FT%TZ) worker=$worker start job=$job" >> "$root/queue.log"
  /venv/main/bin/python -B scripts/run_rebuttal_experiments.py --matrix "${MATRIX:?set MATRIX to the frozen matrix}" \
      --output-root "$root" --code-root "$code" --allow-out-of-order --keep-going --resume \
      "${only[@]}" --seeds ${seeds//,/ } >> "$root/driver.log" 2>&1
  echo "$(date -u +%FT%TZ) worker=$worker end job=$job rc=$?" >> "$root/queue.log"
done
