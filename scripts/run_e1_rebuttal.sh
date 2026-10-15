#!/usr/bin/env bash
# Run the E1 (exact ablation controls) rebuttal experiment matrix: 6 variants
# x 5 seeds = 30 sequential CIFAR-100 FEDRUA runs on a single GPU.
#
# This wraps scripts/run_rebuttal_experiments.py -- see that script for the
# full completion/retry/resume contract. This wrapper just pins the FCL conda
# env and forwards any extra arguments you pass.
#
# Usage:
#   bash scripts/run_e1_rebuttal.sh                    # run everything, resume-safe
#   bash scripts/run_e1_rebuttal.sh --dry-run          # preview the 30 planned runs
#   bash scripts/run_e1_rebuttal.sh --seeds 0 1 2      # preliminary (3-seed) pass
#   bash scripts/run_e1_rebuttal.sh --resume           # continue after interruption
#
# Safe to Ctrl-C and re-run later with --resume: completed runs are skipped,
# only unfinished ones re-run (there is no mid-run checkpoint/resume in the
# training code itself, so an interrupted run restarts from scratch, but
# already-completed runs are never repeated).
#
# GPU note: this is a single shared GPU. Do not run this alongside another
# training job -- check `nvidia-smi` first.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

conda run --no-capture-output -n FCL python scripts/run_rebuttal_experiments.py \
    --matrix configs/rebuttal_experiments.yaml \
    --only E1 \
    --resume \
    --max-retries 1 \
    --device cuda:0 \
    "$@"
