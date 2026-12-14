#!/usr/bin/env bash
# Upload offline W&B runs of COMPLETED experiments to jackson2706/FedDMS (run ids and histories kept).
#
#   bash scripts/sync_wandb.sh             # dry run (default): what would be synced, nothing uploaded
#   bash scripts/sync_wandb.sh --status    # per run: synced / pending / failed
#   bash scripts/sync_wandb.sh --sync      # upload pending runs (needs a W&B login)
#   bash scripts/sync_wandb.sh --retry     # also retry runs whose previous upload failed
#   options: --include-unfinished (also runs that are not COMPLETED, e.g. smoke/failed; off by default)
#
# Credentials come only from WANDB_API_KEY or ~/.netrc (run `wandb login` once); never printed or stored here.
# Duplicates: a run already synced (ledger outputs/feddms_runs/wandb_sync_ledger.tsv, or wandb's own
# .synced marker) is skipped. Local results never depend on W&B.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODE=dry; INCLUDE=0
for arg in "$@"; do
  case "$arg" in
    --sync) MODE=sync ;; --retry) MODE=retry ;; --status) MODE=status ;; --dry-run) MODE=dry ;;
    --include-unfinished) INCLUDE=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option $arg" >&2; exit 2 ;;
  esac
done
if [ "${CONDA_DEFAULT_ENV:-}" != "feddms" ] && [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate feddms
fi
ENTITY="${WANDB_ENTITY:-jackson2706}"; PROJECT="${WANDB_PROJECT:-FedDMS}"
LEDGER=outputs/feddms_runs/wandb_sync_ledger.tsv
mkdir -p outputs/feddms_runs; touch "$LEDGER"

have_login() { [ -n "${WANDB_API_KEY:-}" ] || { [ -f "$HOME/.netrc" ] && grep -qE "api\.wandb\.ai|coreweave\.com" "$HOME/.netrc"; }; }

# candidates: "<offline run dir>\t<run id>\t<experiment>\t<state>" from the run records
CANDIDATES=$(INCLUDE=$INCLUDE python -B - <<'EOF'
import glob, json, os, sys
sys.path.insert(0, "scripts")
import feddms_results as R
recs = []
for wr in glob.glob("outputs/feddms_runs/*/*/*/seed_*/*/**/wandb_run.json", recursive=True) + \
          glob.glob("outputs/feddms_v1/matrices/*/runs/*/wandb_run.json"):
    meta = R.read_json(wr, {}) or {}
    rid = meta.get("run_id")
    if not rid:
        continue
    rdir = os.path.dirname(wr)
    ok = not R.validate_results(rdir, 5)
    if "feddms_v1/matrices" in wr:
        ok = ok and (R.read_json(os.path.join(rdir, "DONE"), {}) or {}).get("status") == 0
    else:
        adir = rdir
        while not os.path.isfile(os.path.join(adir, "status.json")) and adir != "/":
            adir = os.path.dirname(adir)
        ok = ok and (R.read_json(os.path.join(adir, "status.json"), {}) or {}).get("status") == "COMPLETED"
    if not ok and os.environ["INCLUDE"] != "1":
        continue
    dirs = glob.glob(f"wandb/offline-run-*-{rid}")
    state = "COMPLETED" if ok else "UNFINISHED"
    print("\t".join([dirs[0] if dirs else "-", rid, meta.get("name") or os.path.basename(rdir), state]))
EOF
)

synced() { grep -q -P "^$1\tsynced\t" "$LEDGER" || ls "$2"/*.wandb.synced >/dev/null 2>&1; }
failed() { grep -q -P "^$1\tfailed\t" "$LEDGER"; }

n=0; todo=()
while IFS=$'\t' read -r dir rid name state; do
  [ -z "${rid:-}" ] && continue
  n=$((n + 1))
  if [ "$dir" = "-" ]; then st="no-local-offline-run (online run or wandb dir removed)"
  elif synced "$rid" "$dir"; then st="synced"
  elif failed "$rid" && [ "$MODE" != retry ]; then st="failed (use --retry)"
  else st="pending"; todo+=("$dir|$rid|$name"); fi
  [ "$MODE" = status ] || [ "$MODE" = dry ] && printf '  %-12s %-10s %s  %s\n' "$st" "$rid" "$name" "$state"
done <<< "$CANDIDATES"
echo "runs with W&B records: $n | to upload: ${#todo[@]} | target: $ENTITY/$PROJECT"
[ "$MODE" = status ] || [ "$MODE" = dry ] && { [ "$MODE" = dry ] && echo "dry run: nothing uploaded"; exit 0; }

if ! have_login; then
  echo "no W&B credential (WANDB_API_KEY or ~/.netrc). Run:  wandb login   then:  bash scripts/sync_wandb.sh --sync" >&2
  exit 3
fi
fails=0
for item in "${todo[@]}"; do
  IFS='|' read -r dir rid name <<< "$item"
  if wandb sync --entity "$ENTITY" --project "$PROJECT" --id "$rid" "$dir" > "$dir/sync.log" 2>&1; then
    printf '%s\tsynced\t%s\t%s\n' "$rid" "$(date -Is)" "$name" >> "$LEDGER"; echo "synced  $rid  $name"
  else
    printf '%s\tfailed\t%s\t%s\n' "$rid" "$(date -Is)" "$name" >> "$LEDGER"; echo "FAILED  $rid  $name (see $dir/sync.log)"
    fails=$((fails + 1))
  fi
done
[ "$fails" -eq 0 ] || { echo "$fails upload(s) failed; rerun with --retry"; exit 1; }
