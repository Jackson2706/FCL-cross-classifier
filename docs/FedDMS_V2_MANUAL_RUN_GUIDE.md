# FedDMS v2: manual run guide

Nothing starts automatically. Commands launch only when run without `--dry-run`. They ask for confirmation in an interactive terminal (skip it with `--yes`) and run one GPU job at a time by default.

The commands below run from the worktree root on branch `feddms/v2`:

```bash
cd /home/jackson/FCL-cross-classifier/.claude/worktrees/v2
```

`run.sh` activates the `feddms` conda environment.

## Routing

`run.sh` sends a command to `scripts/feddms_v2_launch.py` when it contains any of:
- `--v2`, `--list`, `--suite`, `--memory-budget` or `--concentration`;
- a v2 method name (`E00`, `E01`, `E10`, `E11`, `V2-*`).

Everything else goes to the unchanged v1 launcher.

## Inspect

```bash
bash run.sh --list                  # v2 methods, switches, suites, budgets
bash run.sh --v2 --help
bash run.sh --v2 --status           # all v2 runs (outputs/feddms_v2_runs)
bash run.sh --status                # v1 runs (unchanged)
```

## Dry runs

A dry run resolves every config, runs main.py's protocol and switch checks, and verifies that no verified optimization setting changed. It starts nothing.

```bash
bash run.sh --method V2-A00 --dataset cifar10 --protocol iid --seed 0 --memory-budget 50 --dry-run
bash run.sh --suite feddms_v2_cifar10_screen --seed 0 --memory-budget 50 --dry-run
```

## Screening order (CIFAR-10 IID, seed 0, M = 50)

```bash
# Step 1: replay sanity gate (4 runs)
bash run.sh --suite feddms_v2_replay_gate --seed 0 --memory-budget 50
# Step 2: memory factorial (6 runs; V2-A00 is expected to equal E11 numerically, see the protocol)
bash run.sh --suite feddms_v2_memory_factorial --seed 0 --memory-budget 50
# or both at once (10 runs, sequential)
bash run.sh --suite feddms_v2_cifar10_screen --seed 0 --memory-budget 50
```

### After the Stage 1 review

1. Set `stage2_base` in `configs/feddms_v2/methods.yaml`, choosing it on calibration metrics.
2. Commit.
3. Run:

```bash
bash run.sh --suite feddms_v2_projection_ablation --seed 0 --memory-budget 50
bash run.sh --suite feddms_v2_anti_suppression_ablation --seed 0 --memory-budget 50
bash run.sh --suite feddms_v2_memory_sensitivity --memory-budget 20,50,100,200
bash run.sh --suite feddms_v2_memory_sensitivity --concentration 0.25,0.75,1.0
bash run.sh --suite feddms_v2_memory_factorial --seeds 1,2 --memory-budget 50
bash run.sh --suite feddms_v2_memory_factorial --protocol dir05,dir01 --memory-budget 50
```

## Behaviour

**Results location.** Results go to `outputs/feddms_v2_runs/<dataset>/<protocol>/<key>/seed_<s>/<run_id>/`. Each attempt folder holds:
- `resolved_config.yaml`, `manifest.json`, `status.json`, `train.log`;
- the result folder with `run_summary.json`, `global_*`, `v2_*.jsonl`.

**Run keys.** The run key is `method[__M<budget>][__B<fraction>]`, for example `V2-A21__M50`.

**Skipping and reruns:**
- COMPLETED keys are skipped.
- `--resume` relaunches FAILED / INTERRUPTED keys from the start.
- `--rerun` starts a new attempt and never deletes the old one.
- `V2-B00` maps to the base run key, so it is never run twice.

**Locks and interruption.** A per-key `LOCK` prevents two launchers from running the same key. Ctrl-C marks running attempts INTERRUPTED.

**Disk.** Launching refuses below `min_free_disk_gib` (20 GiB in `configs/hardware/single_gpu.yaml`). **Current free space is about 22 GiB.** Archive the Phase 1 snapshot sets in `~/data/feddms_snapshots` (about 21 GB) before the screen if they are no longer needed. That decision is yours; the launcher deletes nothing.

**W&B.** Entity `jackson2706`, project `FedDMS`.
- Mode is online when a credential exists (`WANDB_API_KEY` or `~/.netrc`, never read by the launcher), else offline. Force offline with `WANDB_MODE=offline bash run.sh ...`.
- Run names look like `FedDMSv2_CIFAR10_IID_M50_A21_seed0`.
- Groups: `v2_replay_gate`, `v2_memory_factorial`, `v2_projection_ablation`, `v2_memory_sensitivity`, `v2_noniid`.
- Uploaded: the resolved config, git commit, scalar metrics and the result JSON/CSV files. Never uploaded: exemplars, features, tensors, checkpoints.

**Smoke runs (optional, your call).** `--smoke` uses tiny budgets under `outputs/feddms_v2_smoke`, and its results are never paper results:

```bash
bash run.sh --method V2-A21 --memory-budget 50 --smoke
```

## Return for review

After the runs, `bash run.sh --v2 --status` and the attempt folders are what I need.
