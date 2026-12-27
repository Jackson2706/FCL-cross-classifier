#!/usr/bin/env bash
# FedDMS manual experiment launcher. Without arguments it prints help and starts nothing.
# Paper campaign (default): scripts/feddms_paper.py, e.g. ./run.sh --all --seed 0,1,2 --dry-run
# IJCAI queue: --priority, --remaining, --stage 1..5, or --extra GROUP (use --dry-run to inspect).
# v2 cells: scripts/feddms_v2_launch.py (--v2 ...); legacy v1: scripts/feddms_launch.py (--v1 ...).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ "$#" -eq 0 ]; then set -- --help; fi
if [ -x "$PWD/envs/feddms/bin/python" ]; then
  export CONDA_ENVS_PATH="$PWD/envs${CONDA_ENVS_PATH:+:$CONDA_ENVS_PATH}"
fi
if [ "${CONDA_DEFAULT_ENV:-}" != "feddms" ] && [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate feddms
fi
export WANDB_ENTITY="${WANDB_ENTITY:-jackson2706}" WANDB_PROJECT="${WANDB_PROJECT:-FedDMS}"
if [ "${1:-}" = "--v1" ]; then shift; exec python -B scripts/feddms_launch.py "$@"; fi
for arg in "$@"; do
  case "$arg" in
    --priority|--remaining|--stage|--stage=*|--extra|--extra=*)
      exec python -B scripts/feddms_remaining.py "$@" ;;
  esac
done
for arg in "$@"; do  # FedDMS v2 cells (scripts/feddms_v2_launch.py): --v2, a feddms_v2_* suite, a v2 method/option
  case "$arg" in
    --v2|--memory-budget*|--concentration*|feddms_v2_*|--suite=feddms_v2_*|*G0[01]*|*G1[01]*|*V2-*|*FedDMS-v2*)
      exec python -B scripts/feddms_v2_launch.py "$@" ;;
  esac
done
exec python -B scripts/feddms_paper.py "$@"  # the paper campaign (default)
