#!/usr/bin/env bash
# ============================================================================
# journal_run.sh — FEDRUA journal-extension experiment campaign
#
# Runs the 7 experiment families from EXPERIMENT_PLAN.md / JOURNAL_REPORT.md
# Section 7 (baseline, paper, async, reliability, boundary, robustness,
# heterogeneity — plus an optional async_stress follow-on), each over seeds
# {0,1,2}, via the existing resumable runner infrastructure
# (scripts/run_journal_experiments.py + configs/journal_experiments.yaml — a
# journal-scoped sibling of the working rebuttal-experiment runner, same
# guarantees: locking, retries, artifact validation, git provenance,
# resumability). Output lands in outputs/journal/, fully separate from
# outputs/rebuttal/.
#
# THIS SCRIPT DOES NOT AUTO-RUN ANYTHING BY ITSELF WHEN SOURCED OR INSPECTED —
# you run it deliberately, on a GPU machine, when ready. It is multi-GPU-hour
# work (69 runs at the matrix's default scope; see "Cost" below).
#
# All results are aggregated into one markdown file: JOURNAL_RESULTS.md
# (repo root), regenerated from outputs/journal/ after every batch — never
# hand-edited. A combination that hasn't been run yet is shown as `NOT_RUN`,
# never filled in with a guessed number.
#
# ---------------------------------------------------------------------------
# USAGE
#   ./journal_run.sh                 # run everything (resumable), then report
#   ./journal_run.sh --dry-run       # preview the full run plan, no execution
#   ./journal_run.sh --only baseline,paper   # run just these families
#   ./journal_run.sh --report-only   # skip running, just (re)generate the md
#   ./journal_run.sh --keep-going    # don't halt the whole campaign on one
#                                     # non-retryable failure; skip and continue
#
# Environment overrides:
#   DEVICE=cuda:0        # GPU device (default cuda:0)
#   MAX_RETRIES=1         # retries for transient failures (default 0)
#   CONDA_ENV=FCL          # conda environment name (default FCL)
#
# Examples:
#   DEVICE=cuda:1 ./journal_run.sh
#   MAX_RETRIES=2 ./journal_run.sh --keep-going
#
# ---------------------------------------------------------------------------
# COST (default matrix, configs/journal_experiments.yaml)
#   baseline(3) + paper(3) + async(12) + reliability(21) + boundary(15) +
#   robustness(9) + heterogeneity(6) = 69 runs. async_stress (18 more runs) is
#   disabled by default — enable it in the YAML or pass
#   `--only async_stress` once the core 69 are reviewed.
#   Full CIFAR-100 FEDRUA is ~5 tasks x 50 rounds x 5 local epochs + 2000
#   generator steps/task per run (EXPERIMENT_PLAN.md) — budget GPU time
#   accordingly; stage the campaign (e.g. --only per family) if needed rather
#   than firing all 69 at once.
#
# RESUMABILITY: safe to Ctrl-C and rerun — completed runs are skipped
# automatically (each run's status.json is checked). A stale lock from a
# killed process is detected and reported; remove
# outputs/journal/.runner.lock manually only after confirming no runner
# process is actually still alive.
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEVICE="${DEVICE:-cuda:0}"
MAX_RETRIES="${MAX_RETRIES:-0}"
CONDA_ENV="${CONDA_ENV:-FCL}"
MATRIX="configs/journal_experiments.yaml"
REPORT_OUT="JOURNAL_RESULTS.md"

RUN_ARGS=()
DRY_RUN=0
REPORT_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      RUN_ARGS+=(--dry-run)
      shift
      ;;
    --report-only)
      REPORT_ONLY=1
      shift
      ;;
    --only)
      RUN_ARGS+=(--only "$2")
      shift 2
      ;;
    --seeds)
      shift
      RUN_ARGS+=(--seeds)
      while [[ $# -gt 0 && "$1" != --* ]]; do
        RUN_ARGS+=("$1")
        shift
      done
      ;;
    --keep-going)
      RUN_ARGS+=(--keep-going)
      shift
      ;;
    --allow-out-of-order)
      RUN_ARGS+=(--allow-out-of-order)
      shift
      ;;
    -h|--help)
      sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Run with --help for usage." >&2
      exit 2
      ;;
  esac
done

run_python() {
  if command -v conda >/dev/null 2>&1; then
    conda run --no-capture-output -n "$CONDA_ENV" python "$@"
  else
    echo "WARNING: conda not found on PATH; falling back to plain 'python' " \
         "(expected env: $CONDA_ENV)" >&2
    python "$@"
  fi
}

if [[ "$REPORT_ONLY" -eq 0 ]]; then
  echo "=== journal_run.sh: launching scripts/run_journal_experiments.py ==="
  echo "    matrix=${MATRIX} device=${DEVICE} max_retries=${MAX_RETRIES}"
  echo "    (journal families are mutually independent; running with"
  echo "    --allow-out-of-order and --resume so any subset/order is safe)"
  echo ""

  # --allow-out-of-order: every family in configs/journal_experiments.yaml is
  # independent (documented in that file); the runner's family-ordering guard
  # exists for the rebuttal matrix's genuine dependencies, not this one.
  # --resume: safe to rerun after Ctrl-C / a crash; completed runs are skipped.
  # `|| RUN_EXIT=$?` (not a bare trailing command) is deliberate: `set -e` would
  # otherwise abort the whole script on a non-zero exit here, skipping the
  # report-regeneration step below even though partial results exist.
  RUN_EXIT=0
  run_python scripts/run_journal_experiments.py \
    --matrix "$MATRIX" \
    --device "$DEVICE" \
    --max-retries "$MAX_RETRIES" \
    --resume \
    --allow-out-of-order \
    "${RUN_ARGS[@]}" || RUN_EXIT=$?
else
  RUN_EXIT=0
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "(dry run — no report generated, nothing was executed)"
  exit "$RUN_EXIT"
fi

echo ""
echo "=== journal_run.sh: regenerating ${REPORT_OUT} from outputs/journal/ ==="
run_python scripts/generate_journal_report.py \
  --matrix "$MATRIX" \
  --runs-root outputs/journal \
  --out "$REPORT_OUT"

echo ""
echo "Done. See ${REPORT_OUT} for the current results ledger."
if [[ "$RUN_EXIT" -ne 0 ]]; then
  echo "NOTE: the run step exited non-zero (see above) — the report still"
  echo "      reflects whatever completed successfully before that."
fi
exit "$RUN_EXIT"
