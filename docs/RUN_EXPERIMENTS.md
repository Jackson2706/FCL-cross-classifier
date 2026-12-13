# Running FedDMS experiments (manual)

Every experiment is started by hand with `run.sh`. Nothing starts without an explicit selection; `bash run.sh`
alone prints help. `--dry-run` resolves and checks a selection and starts nothing. Results stay on this machine
under `outputs/feddms_runs/` (never committed); W&B is a copy.

## 1. Environment installation (once)
```bash
# conda-forge only (the Anaconda defaults channels need a ToS acceptance)
conda create -n feddms --override-channels -c conda-forge python=3.12 pip git
conda activate feddms
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124
# requirements.lock has one conda-local line (packaging @ file://...); conda already provides packaging
pip install -r <(grep -v '@ file' requirements.lock) --extra-index-url https://download.pytorch.org/whl/cu124
# data preparation only (ImageNet-100 from parquet):
conda env create --override-channels -c conda-forge -f envs/feddms-data.environment.yml
# LANDER label-text embeddings only (already committed under assets/lander/):
python3 -m venv ~/clip-venv && ~/clip-venv/bin/pip install -r envs/clip-features.requirements.txt
```
Pinned versions: `requirements.lock` (authoritative pip pins), `envs/ENVIRONMENT.md` (Python 3.12.16, torch
2.6.0+cu124, CUDA 12.4, driver 550.107), `environment.yml`. Do not upgrade the env while runs are active.

## 2. Activation
```bash
conda activate feddms        # run.sh activates it itself if needed
```

## 3. Dataset verification
```bash
bash scripts/check_environment.sh          # env, GPU, disk, manifests, protocols, LANDER assets (seconds)
bash scripts/check_environment.sh --full   # + sha256 of every class file (a few minutes)
```
Re-creating the data (only if lost): `python -B scripts/prepare_cifar10_classes.py`, and for ImageNet-100 the
parquet download + `conda run -n feddms-data python -I scripts/prepare_imagenet100_64.py` (see the script header).

## 4. W&B authentication
```bash
wandb login                  # stores the key in ~/.netrc; never put it in a file in this repo
export WANDB_ENTITY=jackson2706 WANDB_PROJECT=FedDMS   # run.sh sets these defaults
```
Without a credential runs log offline to `wandb/` and can be uploaded later (§17). Run names
`{dataset}__{protocol}__{method}__s{seed}`, groups `{dataset}__{protocol}__{method}`, a unique run id per attempt,
tags: dataset, protocol, category (foundational / external / external-reference / internal-control / ablation /
feddms), phase (smoke / exploratory / final).

## 5. Listing what exists
```bash
bash run.sh --list-methods
bash run.sh --list-datasets
bash run.sh --list-protocols
bash run.sh --status
```

## 6. One experiment
```bash
bash run.sh --method B03 --dataset cifar100 --protocol dir05 --seed 0
bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seed 0
```
`run.sh` prints the plan, asks for confirmation (`--yes` skips it), checks data, GPU memory and disk, then runs.

### 6a. GPU smoke before full runs (recommended for anything not yet GPU-verified)
```bash
bash run.sh --all-methods --dataset imagenet100_64 --protocol dir05 --seed 0 --smoke
bash run.sh --all-methods --dataset cifar10 --protocol dir05 --seed 0 --smoke
bash run.sh --method B09 --dataset cifar10 --protocol dir05 --seed 0 --smoke   # after the CAN fix
bash run.sh --all-methods --dataset cifar10 --protocol dir01 --seed 0 --smoke  # empty client shards
```
Smoke runs use 2 rounds/task and tiny budgets, write to `outputs/feddms_smoke/`, are tagged `smoke`, and are never
collected as results. Watch peak memory with `nvidia-smi` during the ImageNet-100 smoke to choose `--jobs`.

## 7. Three seeds
```bash
bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seeds 0,1,2
```

## 8. Selected methods
```bash
bash run.sh --methods B01,B03,FedDMS --dataset cifar100 --protocol dir05 --seeds 0,1,2
```

## 9. All methods on one dataset
```bash
bash run.sh --all-methods --dataset cifar10        --protocol dir05 --seeds 0,1,2
bash run.sh --all-methods --dataset cifar100       --protocol dir05 --seeds 0,1,2
bash run.sh --all-methods --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
```
`--all-methods` = the 22 main-matrix methods (A04 excluded; add it with `--method A04`).
Order: per dataset and protocol, a complete table for seed 0, then seed 1, then seed 2.

## 10. All protocols
```bash
bash run.sh --all-methods --dataset cifar100 --all-protocols --seeds 0,1,2
```

## 11. Complete matrix (594 runs)
```bash
bash run.sh --all-methods --all-datasets --all-protocols --seeds 0,1,2 --dry-run   # preview
bash run.sh --all-methods --all-datasets --all-protocols --seeds 0,1,2
```

## 12. GPU selection
```bash
bash run.sh ... --gpu 0            # sets CUDA_VISIBLE_DEVICES for the runs
```

## 13. Two concurrent jobs
```bash
bash run.sh --all-methods --dataset cifar100 --protocol dir05 --seeds 0,1,2 --gpu 0 --jobs 2
bash run.sh ... --hardware dual_jobs    # same via configs/hardware/dual_jobs.yaml
```
Measured on CIFAR-100: up to 3 runs fit in 24 GB (peak ~7.7 GB each during synthesis), 4 and 6 hit OOM. Concurrent
runs are slower each; total throughput gain is below 2×. Results do not depend on `--jobs` (verified bit-identical
for FedDMS). Before each launch the launcher waits until the GPU has `min_free_gpu_mib` (default 9,000 MiB) free.
ImageNet-100 memory is unmeasured: smoke first, start with `--jobs 1`.

## 14. Resuming interrupted runs
```bash
bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seed 0 --resume
bash run.sh --all-methods --dataset cifar100 --all-protocols --seeds 0,1,2 --resume   # every FAILED/INTERRUPTED one
```
The training code has no mid-run checkpoints, so `--resume` starts the run again from the beginning in a new
attempt folder; the failed attempt is kept. `--rerun` does the same for COMPLETED runs (both attempts kept;
`collect_results.py` uses the latest and lists the older one as a duplicate — never chosen by accuracy).

## 15. Status
```bash
bash run.sh --status                                          # every started run
bash run.sh --status --all-methods --dataset cifar10 --protocol dir05 --seeds 0,1,2   # incl. PENDING
```
Statuses: PENDING, RUNNING, COMPLETED (exit 0 **and** result files validated), FAILED, INTERRUPTED, BLOCKED (data
missing or checksum mismatch), NOT_APPLICABLE (none currently). Event log: `outputs/feddms_runs/registry.jsonl`.
The CIFAR-100 exploratory matrix (`outputs/feddms_v1/matrices/exploratory_3seed`) is part of the status: its
finished runs are COMPLETED, and while its runner is alive its started **and queued** runs count as RUNNING, so
`run.sh` never duplicates them. That runner keeps going on its own; let it finish (it has 66 runs, ~26 h at 2 jobs).

## 16. Recovering failed experiments
1. `bash run.sh --status` → find FAILED.
2. Read `outputs/feddms_runs/<dataset>/<protocol>/<method>/seed_<s>/<run_id>/train.log` (and `status.json`:
   exit code, validation problems).
3. Fix the cause (CUDA OOM → fewer `--jobs`; data → `check_environment.sh`).
4. Relaunch with `--resume`.
A stale lock from a killed launcher is detected (dead PID) and replaced automatically; a run whose launcher died
but whose training process still lives stays RUNNING until that process ends.

## 17. Synchronizing W&B
```bash
bash scripts/sync_wandb.sh            # dry run: what would be uploaded
bash scripts/sync_wandb.sh --status
bash scripts/sync_wandb.sh --sync     # after `wandb login`
bash scripts/sync_wandb.sh --retry    # retry failed uploads
```
Only offline runs of COMPLETED experiments are uploaded (to jackson2706/FedDMS, original run ids and histories);
already-synced runs are skipped (`outputs/feddms_runs/wandb_sync_ledger.tsv`).

## 18. Collecting local results
```bash
python -B scripts/collect_results.py                 # -> outputs/feddms_results/
python -B scripts/collect_results.py --phase final   # only runs launched with --phase final
```
Outputs: `runs.csv/json` (every seed), `groups.csv/json` (mean ± sd, ddof = 1, complete 3-seed groups only),
`paired.csv` (FedDMS − comparator per seed), `problems.csv` (missing seeds, failures, duplicates, incompatible
configs, protocol-hash mismatches), `tables.md`, `tables.tex`.

## 19. Paper tables
Fill `docs/FedDMS_PAPER_RESULTS.md` from `outputs/feddms_results/tables.md` / `groups.csv` / `paired.csv`.
Regenerate the blank template (refuses to overwrite a filled one): `python -B scripts/make_results_template.py`.
Use `--phase final` (requires a clean git tree) for runs meant for the paper.

## 20. Storage
- Free disk: `df -h ~` (launcher refuses below `min_free_disk_gib`, default 20 GiB; currently ~44 GiB free).
- Per run: result folders are small (MB); TARGET keeps synthetic images in its attempt folder; no checkpoints are
  written by these configs. `du -sh outputs/feddms_runs outputs/feddms_smoke wandb`.
- Smoke results (`outputs/feddms_smoke/`) can be deleted when no longer needed; never delete
  `outputs/feddms_v1/`, historical snapshots, `Source/outputs/iclr2027*`, `rebuttal/`, `Submissions/`.

## Recommended order (not executed)
1. `bash scripts/check_environment.sh` and `wandb login`.
2. Smoke: ImageNet-100 all methods (§6a), CIFAR-10 all methods incl. B09 and Dir(0.1); note ImageNet peak memory.
3. Let the CIFAR-100 Dir(0.5) exploratory matrix finish; `python -B scripts/collect_results.py`; review B04/B05/B08
   audit flags on their seed-0 runs.
4. CIFAR-10 Dir(0.5) all methods, seeds 0–2 (`--jobs 2`), then CIFAR-10 IID and Dir(0.1).
5. CIFAR-100 IID and Dir(0.1).
6. ImageNet-100 Dir(0.5), IID, Dir(0.1) with the `--jobs` the smoke supports.
7. Offline T-A (needs Stage 2 snapshots; `scripts/feddms_offline.py`), sensitivity rows if wanted.
8. Re-run anything needed for the paper with `--phase final` from a clean commit.

## Commands per method and dataset

**cifar10** (Dir 0.5, seeds 0–2; replace `--protocol dir05` with `iid` or `dir01`)

```bash
bash run.sh --method B01    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A01    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B03    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B02    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B04    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B05    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B06    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B07    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B08    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B09    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B10    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B11    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12a   --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12b   --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method B13    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A02    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A03    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A04    --dataset cifar10 --protocol dir05 --seeds 0,1,2   # optional (KL solver cost)
bash run.sh --method A05    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A07    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A06    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method A08    --dataset cifar10 --protocol dir05 --seeds 0,1,2
bash run.sh --method FedDMS --dataset cifar10 --protocol dir05 --seeds 0,1,2
```

**cifar100** (Dir 0.5, seeds 0–2; replace `--protocol dir05` with `iid` or `dir01`)

```bash
bash run.sh --method B01    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A01    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B03    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B02    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B04    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B05    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B06    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B07    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B08    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B09    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B10    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B11    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12a   --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12b   --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method B13    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A02    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A03    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A04    --dataset cifar100 --protocol dir05 --seeds 0,1,2   # optional (KL solver cost)
bash run.sh --method A05    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A07    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A06    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method A08    --dataset cifar100 --protocol dir05 --seeds 0,1,2
bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seeds 0,1,2
```

**imagenet100_64** (Dir 0.5, seeds 0–2; replace `--protocol dir05` with `iid` or `dir01`)

```bash
bash run.sh --method B01    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A01    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B03    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B02    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B04    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B05    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B06    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B07    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B08    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B09    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B10    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B11    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12a   --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B12b   --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method B13    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A02    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A03    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A04    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2   # optional (KL solver cost)
bash run.sh --method A05    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A07    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A06    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method A08    --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
bash run.sh --method FedDMS --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2
```

Offline T-A (global transfer, not part of `run.sh`): see `scripts/feddms_offline.py --help` and
`FEDDMS_STAGE3_PREREG_DRAFT.md` (needs eligible snapshots; not run).
