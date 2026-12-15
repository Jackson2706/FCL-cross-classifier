#!/usr/bin/env bash
# FedDMS manual experiment launcher. Without arguments it prints help and starts nothing.
# Guide: docs/RUN_EXPERIMENTS.md. Implementation: scripts/feddms_launch.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ "$#" -eq 0 ]; then set -- --help; fi
if [ "${CONDA_DEFAULT_ENV:-}" != "feddms" ] && [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate feddms
fi
export WANDB_ENTITY="${WANDB_ENTITY:-jackson2706}" WANDB_PROJECT="${WANDB_PROJECT:-FedDMS}"
# FedDMS v2 (scripts/feddms_v2_launch.py): --v2, a feddms_v2_* suite, a v2 method or a v2-only option
for arg in "$@"; do
  case "$arg" in
    --v2|--memory-budget*|--concentration*|feddms_v2_*|--suite=feddms_v2_*|*G0[01]*|*G1[01]*|*V2-*|*FedDMS-v2*)
      exec python -B scripts/feddms_v2_launch.py "$@" ;;
  esac
done
exec python -B scripts/feddms_launch.py "$@"
