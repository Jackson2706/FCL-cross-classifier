#!/usr/bin/env bash
#
# run_all_rebuttal_experiments.sh
# ---------------------------------------------------------------------------
# One-shot driver for the FEDRUA rebuttal experiment suite. It runs unit tests
# and smoke checks, generates the shared participation schedules and the
# alternate class order, trains the frozen oracle classifier, runs every
# experiment family (E1..E9) through the resumable runner, runs the standalone
# server-scaling microbenchmark, then aggregates results and regenerates the
# Markdown report.
#
# It uses the real repository entry points:
#   - scripts/run_rebuttal_experiments.py   (families E1..E9, main.py subprocess)
#   - scripts/generate_participation_schedule.py  (E2 shared schedules)
#   - dataset/class_order_gen.py             (E8 alternate class order)
#   - scripts/train_oracle_classifier.py     (E4 frozen oracle)
#   - scripts/benchmark_server_scaling.py    (E7 microbenchmark, standalone)
#   - scripts/aggregate_rebuttal_results.py  (validity-checked aggregation)
#   - scripts/fill_rebuttal_tables.py        (Markdown table fill)
#
# NOTHING here runs in the background; the caller decides how to launch it.
#
# Environment variables (all optional):
#   DEVICE=cuda:0            CUDA device (or "cpu") passed to the runner/oracle/benchmark
#   SEEDS="0 1 2"            Space-separated training seeds (subset of the matrix's [0..4])
#   OUTPUT_ROOT=outputs/rebuttal   Root for runner artifacts + aggregation outputs
#   ONLY=""                  Space/comma-separated phase names to run (default: all). See PHASES below.
#   DRY_RUN=1                Resolve/print commands without executing training/benchmarks
#   MAX_RETRIES=1            Per-run transient-failure retries in the runner
#   SKIP_TESTS=1             Skip the unit-test + smoke phases
#   SKIP_ORACLE=1            Skip oracle preparation (E4 will then no-op its diagnostics)
#
# Phase names for ONLY:
#   tests smoke schedules oracle controls partial_participation expert_cache
#   generator_diagnostics backbones singleton_reliability scaling replay_ratio
#   boundary_robustness aggregate markdown
#
# Examples:
#   DRY_RUN=1 bash scripts/run_all_rebuttal_experiments.sh
#   ONLY=controls bash scripts/run_all_rebuttal_experiments.sh
#   ONLY=partial_participation SEEDS="0 1 2" bash scripts/run_all_rebuttal_experiments.sh
#   DEVICE=cuda:1 bash scripts/run_all_rebuttal_experiments.sh
# ---------------------------------------------------------------------------

set -euo pipefail

# --------------------------------------------------------------------------- config
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-0 1 2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/rebuttal}"
ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-}"
MAX_RETRIES="${MAX_RETRIES:-1}"
SKIP_TESTS="${SKIP_TESTS:-}"
SKIP_ORACLE="${SKIP_ORACLE:-}"

MATRIX="configs/rebuttal_experiments.yaml"
DATASET="CIFAR100"
# Task structure the shared schedules / oracle are sized for (must match the
# E2 families' parity overrides and the paper config's num_tasks x global_rounds).
SCHED_NUM_TASKS=5
SCHED_ROUNDS_PER_TASK=50
SCHED_NUM_CLIENTS=100
SCHED_SEED=0
SCHED_DIR="${OUTPUT_ROOT}/e2/schedules"
ORACLE_DIR="${OUTPUT_ROOT}/oracle/${DATASET}"
ORACLE_PATH="${ORACLE_DIR}/oracle_classifier.pt"
SCALING_CSV="${OUTPUT_ROOT}/e7/scaling_results.csv"
# Alternate class order used by the E8 "order_alt" variant. Must match the path
# referenced in configs/rebuttal_experiments.yaml.
ALT_ORDER_PATH="/media/jackson/Data/FedGCC/dataset/class_order/class_order_cifar100_seed1.npy"

LOG_DIR="${OUTPUT_ROOT}/_driver_logs"

# Run python inside the project's conda env.
PY=(conda run --no-capture-output -n FCL python)

# --------------------------------------------------------------------------- helpers
log()  { printf '\n\033[1;34m[%s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '\033[1;33m[%s] WARN: %s\033[0m\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '\033[1;31m[%s] ERROR: %s\033[0m\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

is_dry() { [[ -n "$DRY_RUN" ]]; }

# Should a phase run given the ONLY filter? (empty ONLY => run everything)
want_phase() {
  local phase="$1"
  [[ -z "$ONLY" ]] && return 0
  # ONLY may be space- or comma-separated.
  local normalized="${ONLY//,/ }"
  local p
  for p in $normalized; do
    [[ "$p" == "$phase" ]] && return 0
  done
  return 1
}

# Convert the SEEDS string into an argv array: --seeds 0 1 2
seed_args() {
  local -a out=()
  local s
  for s in $SEEDS; do out+=("$s"); done
  printf '%s\n' "${out[@]}"
}

# Run one experiment family through the resumable runner.
run_family() {
  local family="$1"
  local -a seeds=()
  mapfile -t seeds < <(seed_args)
  local -a cmd=(
    "${PY[@]}" scripts/run_rebuttal_experiments.py
    --matrix "$MATRIX"
    --only "$family"
    --seeds "${seeds[@]}"
    --device "$DEVICE"
    --resume
    --max-retries "$MAX_RETRIES"
    --allow-out-of-order
  )
  if is_dry; then
    cmd+=(--dry-run)
  fi
  log "Family ${family}: ${cmd[*]}"
  mkdir -p "$LOG_DIR"
  "${cmd[@]}" 2>&1 | tee "${LOG_DIR}/family_${family}.log"
}

# --------------------------------------------------------------------------- phases
print_environment() {
  log "Environment"
  echo "repo_root      : $REPO_ROOT"
  echo "device         : $DEVICE"
  echo "seeds          : $SEEDS"
  echo "output_root    : $OUTPUT_ROOT"
  echo "only           : ${ONLY:-<all>}"
  echo "dry_run        : ${DRY_RUN:-<off>}"
  echo "max_retries    : $MAX_RETRIES"
  echo "skip_tests     : ${SKIP_TESTS:-<off>}"
  echo "skip_oracle    : ${SKIP_ORACLE:-<off>}"
  echo "git_commit     : $(git rev-parse HEAD 2>/dev/null || echo '<no-git>')"
  echo "git_branch     : $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '<no-git>')"
  if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
    warn "working tree has uncommitted changes (results record the current commit)"
  fi
  "${PY[@]}" -c 'import torch; print("torch          :", torch.__version__, "| cuda:", torch.cuda.is_available())' \
    2>/dev/null || warn "could not query torch"
}

run_tests() {
  want_phase tests || return 0
  [[ -n "$SKIP_TESTS" ]] && { log "run_tests: skipped (SKIP_TESTS)"; return 0; }
  log "Unit tests"
  mkdir -p "$LOG_DIR"
  local failed=0 t
  for t in tests/test_*.py; do
    if "${PY[@]}" "$t" >"${LOG_DIR}/$(basename "$t").log" 2>&1; then
      echo "  PASS $t"
    else
      echo "  FAIL $t (see ${LOG_DIR}/$(basename "$t").log)"
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]] || die "unit tests failed"
}

run_smoke_tests() {
  want_phase smoke || return 0
  [[ -n "$SKIP_TESTS" ]] && { log "run_smoke_tests: skipped (SKIP_TESTS)"; return 0; }
  log "Smoke: matrix dry-run (validates every family/variant/seed resolves)"
  "${PY[@]}" scripts/run_rebuttal_experiments.py \
    --matrix "$MATRIX" --dry-run --allow-out-of-order --device "$DEVICE" \
    >"${LOG_DIR}/smoke_matrix_dryrun.log" 2>&1 \
    || die "matrix dry-run failed (see ${LOG_DIR}/smoke_matrix_dryrun.log)"
  echo "  matrix dry-run OK ($(grep -c '^PLAN ' "${LOG_DIR}/smoke_matrix_dryrun.log") planned runs)"
}

prepare_schedules() {
  want_phase schedules || return 0
  log "Generating shared participation schedules (rates 1.0/0.5/0.25/0.1)"
  mkdir -p "$SCHED_DIR"
  local -a cmd=(
    "${PY[@]}" scripts/generate_participation_schedule.py
    --num_clients "$SCHED_NUM_CLIENTS"
    --num_tasks "$SCHED_NUM_TASKS"
    --rounds_per_task "$SCHED_ROUNDS_PER_TASK"
    --all_rates
    --seed "$SCHED_SEED"
    --out_dir "$SCHED_DIR"
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  "${cmd[@]}"
  echo "  schedules written under ${SCHED_DIR}"
}

prepare_alt_class_order() {
  want_phase schedules || return 0
  log "Generating E8 alternate class order (seed 1)"
  local -a cmd=(
    "${PY[@]}" dataset/class_order_gen.py
    --client_num 100 --classes 100 --duplicate 1 --seed 1
    --out "$ALT_ORDER_PATH"
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  if [[ -f "$ALT_ORDER_PATH" ]]; then
    echo "  alternate order already present: $ALT_ORDER_PATH"
  else
    "${cmd[@]}" || warn "alternate class-order generation failed (E8 order_alt will be unavailable)"
  fi
}

prepare_oracle() {
  want_phase oracle || return 0
  [[ -n "$SKIP_ORACLE" ]] && { log "prepare_oracle: skipped (SKIP_ORACLE)"; return 0; }
  log "Preparing frozen oracle classifier for ${DATASET}"
  mkdir -p "$ORACLE_DIR"
  if [[ -f "$ORACLE_PATH" ]]; then
    echo "  oracle already present: $ORACLE_PATH"
    return 0
  fi
  local -a cmd=(
    "${PY[@]}" scripts/train_oracle_classifier.py
    --dataset "$DATASET" --arch resnet18
    --out "$ORACLE_PATH" --device "$DEVICE"
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  "${cmd[@]}" || warn "oracle training failed; E4 generator diagnostics will no-op"
}

run_controls()             { want_phase controls              || return 0; run_family E1; }
run_partial_participation() {
  want_phase partial_participation || return 0
  run_family E2_fedrua
  run_family E2_target
  run_family E2_dgr
}
run_expert_cache()          { want_phase expert_cache          || return 0; run_family E3; }
run_generator_diagnostics() { want_phase generator_diagnostics || return 0; run_family E4; }
run_backbones()             { want_phase backbones             || return 0; run_family E5; }
run_singleton_reliability() { want_phase singleton_reliability || return 0; run_family E6; }
run_replay_ratio()          { want_phase replay_ratio          || return 0; run_family E8; }
run_boundary_robustness()   { want_phase boundary_robustness   || return 0; run_family E9; }

run_scaling() {
  want_phase scaling || return 0
  log "Server-scaling microbenchmark (standalone, not a training run)"
  mkdir -p "$(dirname "$SCALING_CSV")"
  local -a cmd=(
    "${PY[@]}" scripts/benchmark_server_scaling.py
    --client_counts 20,100,200,500,1000
    --experts_per_class all,20,10,5
    --num_classes 100
    --device "$DEVICE"
    --out "$SCALING_CSV"
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  "${cmd[@]}" || warn "server-scaling benchmark failed"
}

aggregate_results() {
  want_phase aggregate || return 0
  log "Aggregating results (validity-checked)"
  local -a cmd=(
    "${PY[@]}" scripts/aggregate_rebuttal_results.py
    --output-root "$OUTPUT_ROOT"
    --matrix "$MATRIX"
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  "${cmd[@]}" || warn "aggregation reported issues (see conflict/missing CSVs)"
}

fill_markdown() {
  want_phase markdown || return 0
  log "Filling Markdown report from aggregate_results.csv"
  local -a cmd=(
    "${PY[@]}" scripts/fill_rebuttal_tables.py
    --aggregate "${OUTPUT_ROOT}/aggregate_results.csv"
    --template rebuttal/Rebuttal-Results-Template.md
    --out rebuttal/Rebuttal-Results.md
  )
  if is_dry; then echo "DRY: ${cmd[*]}"; return 0; fi
  "${cmd[@]}" || warn "markdown fill failed"
}

report_missing_and_failed() {
  local f
  for f in failed_runs.csv missing_results.csv aggregation_conflicts.csv; do
    if [[ -f "${OUTPUT_ROOT}/${f}" ]]; then
      local n
      n=$(($(wc -l < "${OUTPUT_ROOT}/${f}") - 1))
      [[ "$n" -lt 0 ]] && n=0
      log "${f}: ${n} row(s) -> ${OUTPUT_ROOT}/${f}"
    fi
  done
}

# --------------------------------------------------------------------------- main
main() {
  mkdir -p "$LOG_DIR"
  print_environment

  run_tests
  run_smoke_tests
  prepare_schedules
  prepare_alt_class_order
  prepare_oracle

  run_controls
  run_partial_participation
  run_expert_cache
  run_generator_diagnostics
  run_backbones
  run_singleton_reliability
  run_scaling
  run_replay_ratio
  run_boundary_robustness

  aggregate_results
  fill_markdown
  report_missing_and_failed

  log "Done."
  if is_dry; then
    log "DRY_RUN was set: no training, benchmarks, schedules, oracle, or Markdown writes were performed."
  fi
}

main "$@"
