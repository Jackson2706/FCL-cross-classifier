# FedDMS v2 strict: manual run guide

You run every experiment by hand. Nothing in this repository starts training on import, in a test or in a dry run.
Branch `feddms/v2-strict`. Implementation: `scripts/feddms_v2_launch.py`; configs: `configs/feddms_v2/`.

## 0. Before the first run

```bash
cd /home/jackson/FCL-cross-classifier/.claude/worktrees/v2s     # or merge the branch into your checkout
conda activate feddms                                             # run.sh also activates it
CUDA_VISIBLE_DEVICES="" python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2.py   # 78 CPU tests, ~45 s
```

- **Protocols.** `outputs/feddms_v1_protocols/` is git-ignored. The three CIFAR-10 seed-0 protocols were regenerated
  and match the pinned hashes. A missing protocol makes validation fail instead of training on something else.
- **Disk.** The launcher needs 20 GiB free. At the last dry run only 21 GiB was free.
- **W&B.** The launcher reads no key. Mode is online when a credential exists (`WANDB_API_KEY` or `~/.netrc`), else
  offline. Force offline with `WANDB_MODE=offline bash run.sh ...`.

## 1. Routing

`run.sh` sends a command to the v2 launcher when an argument is `--v2`, `--memory-budget…`, `--concentration…`, a
`feddms_v2_*` suite, or a v2 method (`G00`, `G01`, `G10`, `G11`, `V2-*`, `FedDMS-v2-*`). Everything else goes to the v1
launcher, unchanged.

```bash
bash run.sh --v2 --list       # methods, switches, suites
bash run.sh --v2 --help
bash run.sh --v2 --status     # all v2 runs under outputs/feddms_v2_runs
```

`bash run.sh --list` without `--v2` goes to v1, where argparse rejects it as ambiguous.

## 2. Dry run first (resolves and validates; launches nothing)

```bash
bash run.sh --suite feddms_v2_replay_gate --seed 0 --memory-budget 50 --dry-run
```

A dry run resolves each config from the verified A01 config plus the v2 overrides. It then runs `main.py`'s protocol
and switch checks and `check_v2`, and checks that no inherited optimization setting changed. Finally it prints the
plan, GPU and disk. All six suites validated at commit `eabe315`.

## 3. Screening order (CIFAR-10, IID, seed 0, M = 50)

Run in this order and review each step before going on. One GPU job at a time by default.

```bash
# Step 1: replay sanity gate (4 runs). Does real replay fix the ineffective synthetic retention?
bash run.sh --suite feddms_v2_replay_gate --seed 0 --memory-budget 50
# Step 2: memory x aggregation factorial (7 runs, incl. the true-FedAvg control V2-F00)
bash run.sh --suite feddms_v2_memory_factorial --seed 0 --memory-budget 50
# Step 3: reconstruction factorial (4 new runs; V2-R00/R10/R20 reuse V2-A01/A11/A21)
bash run.sh --suite feddms_v2_reconstruction_factorial --seed 0 --memory-budget 50
```

`feddms_v2_cifar10_screen` is steps 1–3 in one call (15 runs).

**Gate.** If G01 and G11 (real replay) also fail to retain old classes, stop. Debug the local objective and the replay
pipeline before running any stewardship or reconstruction comparison.

## 4. After the screening review (prepared, not part of the screen)

```bash
bash run.sh --suite feddms_v2_projection_ablation --seed 0 --memory-budget 50    # Reconstruct vs dual-QP cost
bash run.sh --suite feddms_v2_ablations --seed 0 --memory-budget 50              # single-switch ablations (17.4)
bash run.sh --method V2-A11,V2-A21 --memory-budget 20,50,100,200                 # memory sensitivity
bash run.sh --method V2-A11,V2-A21 --concentration 0.25,0.75,1.0                 # concentration sensitivity
bash run.sh --suite feddms_v2_memory_factorial --seeds 1,2 --memory-budget 50
bash run.sh --suite feddms_v2_memory_factorial --protocol dir05,dir01 --memory-budget 50
```

## 5. Run identity

- **Run key** `method[__M<budget>][__B<fraction>]`, e.g. `V2-A21__M50`. Cells without real memory (G00, G10) have no
  `__M`. The fraction appears only when it differs from 0.5.
- **Aliases.** V2-R00 = V2-A01, V2-R10 = V2-A11, V2-R20 = V2-A21, FedDMS-v2-Core = V2-A11, FedDMS-v2-Conflict =
  V2-A21, FedDMS-v2-Reconstruct = V2-R21, FedDMS-v2-Full = V2-R31. An alias resolves to its target's run key, so it is
  never trained twice. The launcher asserts that the switch sets are identical.
- **W&B name / id:** `FedDMSv2_<method>_<dataset>_<protocol>[_M<budget>]_seed<s>_<config_version>_<commit8>`; the id
  appends the run id.
- **Results:** `outputs/feddms_v2_runs/<dataset>/<protocol>/<key>/seed_<s>/<run_id>/`. `--resume` relaunches only
  FAILED or INTERRUPTED keys. `--rerun` adds a new attempt folder. A completed attempt is never overwritten.
- **Validity.** Planning and `--status` re-check every COMPLETED attempt against the current config and protocol
  hashes (else STALE, needs `--rerun`) and against its v2 logs: one post-boundary evaluation per task, one memory
  record per non-final boundary, and every scheduled reconstruction successful (else FAILED). A run whose scheduled reconstruction failed
  also exits non-zero, so the process-level status is FAILED too. Bump `config_version` in
  `base.yaml` when code semantics change, so older attempts become STALE.

## 6. What each run writes

| File (in the attempt folder) | Content |
|---|---|
| `resolved_config.yaml`, `run_manifest.json` | full config, `mechanisms` record, git commit, protocol and config hashes |
| `v2_global_eval.jsonl` | per round and boundary (`round`, `pre_rec`, `pre`, `post`): all-output and seen-restricted task accuracy, A_old, A_new, H, old→new confusion, per-class |
| `v2_rounds.jsonl` | per round: accepted uploads, per-row aggregation log (contributors, weights, fallback), per-client local logs: loss terms, replay processed/draws/repeats, support, frozen rows |
| `v2_memory.jsonl` | per boundary: assignment, allocation, solver report (ζ, D, J, moves, runtime), geometry summary, federation per class, evictions |
| `v2_memory_manifest.jsonl` | per-sample provenance (class, global row id, acquired, retained through, evicted at). Row ids only, no pixels |
| `v2_reconstruction.jsonl` | F per iteration, gradient norm, η, L̂, κ bound, descent violations, row change |
| `run_summary.json` | final AA and forgetting (all and seen), memory bytes, teacher bytes, generator bytes, extra upload bytes, solver and reconstruction seconds |

W&B receives scalars and the small summary files only (`resolved_config.json`, which holds local paths, is not
uploaded; v2 launches force `WANDB_CONSOLE=off`, `WANDB__DISABLE_META=true`, `WANDB_DISABLE_GIT=true` and
`WANDB_DISABLE_CODE=true`, so console lines, host and argv metadata, git and code stay local). Raw images, embeddings, gradients and the manifest stay on disk.

## 7. Smoke run (optional; your call, uses the GPU)

```bash
bash run.sh --method V2-R21 --memory-budget 50 --smoke     # 2 rounds, 1 epoch, under outputs/feddms_v2_smoke
```

After the runs, send me `bash run.sh --v2 --status` and the attempt folders.
