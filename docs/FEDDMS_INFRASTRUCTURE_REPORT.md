# FedDMS infrastructure report (2026-12-13)

Status: **infrastructure ready for manual execution.** No training was launched for this work. Two experiment
processes that existed before the "manual execution only" instruction were handled as follows: the CIFAR-100
exploratory matrix (66 runs) was left running untouched; the CIFAR-10 GPU smoke queue started by the assistant
was stopped at its launcher (pid 730492), so no further smoke runs started, and its sixth smoke run (B13) finished by itself.

## 1. Methods
23 ids: 22 in the main matrix + A04 (optional). Full table: `docs/EXPERIMENT_REGISTRY.md` §2.
- Foundational: B01, A01, B03 (= F00)
- External (main table): B02 FedLwF, B04 AF-FCL, B05 DGR-FCL, B06 TARGET, B07 LANDER, B08 MFCL, B09 CAN
- External (reference table): B10 FeDMRA, B11 ReSCENE, B12a PRO, B12b PRO-MAX, B13 FedCBDR
- Internal controls: A02, A03, A04 (optional), A05, A07
- Ablations: A06 (= F10), A08 (= F01)
- FedDMS (= F11; internal id `Ours`)

## 2. Datasets and protocols
CIFAR-10 (5 × 2 classes), CIFAR-100 (5 × 20), ImageNet-100 64×64 (5 × 20); IID, Dir(0.5), Dir(0.1); K = 20;
seeds 0, 1, 2 (paired class orders). Every class file of all three datasets matches its manifest sha256
(`check_environment.sh --full`, 2026-12-13); 27/27 protocol directories match `MANIFEST.json`.

## 3. Configurations
- 621 resolved configs (23 × 3 × 3 × 3) in `configs/experiments/`, all pass the protocol validator; main matrix
  594 (22 × 27). The earlier 132 = 22 × {CIFAR-10, ImageNet-100} × Dir(0.5) × 3 seeds, a subset, resolved identically.
- Sources: `configs/feddms_v1/*.yaml` (method), `configs/datasets/`, `configs/protocols/`, `configs/hardware/`
  (single_gpu, dual_jobs). No new config framework: `scripts/feddms_run_matrix.py` resolves; `run.sh --materialize`
  writes the reference copies (drift-tested).
- CIFAR-100 resolutions are unchanged by the refactor (345 configs compared with the previous resolver).
- Unsupported combinations: none structurally; unverified on GPU: all ImageNet-100, most CIFAR-10 methods,
  CIFAR-10 Dir(0.1) (29% empty client-task shards). Details: registry §5.

## 4. Software environment
`environment.yml`, `requirements.txt`, `requirements.lock` (authoritative pins; matches the installed `feddms`
env), `envs/ENVIRONMENT.md`, `envs/feddms.environment.lock.yml`; new: `envs/feddms-data.environment.yml`
(pyarrow 26.0.1, pillow 13.0.0, numpy 2.5.5), `envs/clip-features.requirements.txt` (transformers 4.57.6, torch
2.6.0+cu124), `scripts/check_environment.sh`. Key versions: Python 3.12.16, torch 2.6.0+cu124, torchvision
0.21.0+cu124, CUDA 12.4, cuDNN 9.1, NumPy 2.5.4, SciPy 1.18.1, CVXPY 1.9.4, Clarabel 0.11.1, OSQP 1.1.3,
W&B 0.31.3, pytest 9.2.0, PyYAML 6.0.4. No environment was modified.
Hardware (inspected): **RTX 3090 24 GB** (not an RTX 3070), i9-12900K 16C/24T, **125 GB RAM** (not 32), driver
550.107 (CUDA ≤ 12.4), 45 GiB free disk (95% used).

## 5. Launcher (`run.sh` → `scripts/feddms_launch.py`)
Help without arguments; argument validation; config resolution; data check (manifest sha256 + class files);
GPU free-memory wait before each launch; disk check; plan display and confirmation; git commit, dirty flag,
scientific config hash, dataset manifest hash and protocol hash recorded per attempt (`manifest.json`); unique run
ids; atomic per-key `LOCK` (O_CREAT|O_EXCL, launcher and child PID, stale-lock replacement); skip COMPLETED by
default; `--rerun`, `--resume`; stdout/stderr to `train.log`; exit codes and validation problems in `status.json`;
SIGINT/SIGTERM terminate children and mark INTERRUPTED; registry `outputs/feddms_runs/registry.jsonl`;
`--status`; `--dry-run`; `--smoke`; `--phase final` (needs a clean tree); `--gpu`, `--jobs` (default 1).
The running CIFAR-100 matrix is recognised: its finished runs are COMPLETED, its started and queued runs RUNNING.
Output layout: `outputs/feddms_runs/<dataset>/<protocol>/<method>/seed_<s>/<run_id>/` with `resolved_config.yaml`,
`manifest.json`, `status.json`, `train.log` and the server folder (`resolved_config.json`, `run_manifest.json`,
`run_summary.json`, `global_summary.json`, `global_acc_matrix_{pre,post}.csv`, `global_eval.jsonl`,
`metrics_summary.json`, `boundary_log.json`, `wandb_run.json`).

## 6. W&B
Target `jackson2706/FedDMS` (env `WANDB_ENTITY`/`WANDB_PROJECT`, defaults set by `run.sh`). Names
`{dataset}__{protocol}__{method}__s{seed}`, groups `{dataset}__{protocol}__{method}`, unique id per attempt, tags
(dataset, protocol, category, phase, smoke), lightweight result artifact (summaries, accuracy matrices, configs,
manifests; never checkpoints or data), privacy filter unchanged. Online when a credential exists, otherwise
offline (children get no terminal, so no login prompt can block a run).
**Synchronization status:** no credential on this machine (no `WANDB_API_KEY`, no `~/.netrc`), so nothing was
uploaded. 3 completed runs are pending upload (B01, A01, B03 seed 0). After `wandb login`:
`bash scripts/sync_wandb.sh --sync`.

## 7. Results
`python -B scripts/collect_results.py` → `outputs/feddms_results/` (runs, groups with mean and sd ddof = 1 for
complete seed groups only, paired differences, problems, Markdown and LaTeX tables). Template:
`docs/FedDMS_PAPER_RESULTS.md` (6,898 TBD cells, no numbers; regenerated by `scripts/make_results_template.py`).

## 8. Static validation (2026-12-13)
| Check | Result |
|---|---|
| Non-training tests (datasets, launcher incl. mock processes and collector fixtures, online imports, projection, stats, stewardship, no-secrets) | 37 passed |
| Launcher tests repeated | 3 × 8 passed (after fixing a same-second run-id ordering bug they found) |
| YAML parse | 648 files |
| JSON parse (protocols, assets) | 53 files |
| Protocol validator | 621 / 621 configs |
| Full-matrix dry run | 594 selected: 3 COMPLETED, 63 RUNNING/queued (matrix), 528 would launch; nothing started |
| Shell | `bash -n` + shellcheck (warning level) clean for run.sh, sync_wandb.sh, check_environment.sh |
| Environment | packages match requirements.lock; GPU visible; online path imports no cvxpy/clarabel/osqp |
| Data | all class files match sha256; protocols match MANIFEST; LANDER assets match provenance |
| CIFAR-100 loader | data digest unchanged (2b508ce4…) after the generic-dataset change |
| py_compile of tracked files | all but `system/utils/mem_utils.py` (unresolved merge markers since commit c5ec8ef; not imported anywhere; left untouched) |
Tests that train models (methods, variants, parity, legacy, CAN/LANDER/PRO/reference baselines, offline T-A,
diagnostics, pinning) were **not** run under the no-training rule; their last results are in earlier reports.

## 9. Intermittent CPU parity failure (`test_a01_legacy_matches_recorded_c0_trajectory`)
Diagnosis (inspection plus earlier non-training observations): the test compares bit-exact digests of a short CPU
training trajectory with a fixture recorded multi-threaded on this machine (torch 2.6.0, OpenMP backend, MKL and
oneDNN, 16 threads by default). The same commit passed and failed under different CPU load, and fails
deterministically with one thread. That points to the floating-point reduction order depending on the effective
thread partitioning: MKL's dynamic threading (`MKL_DYNAMIC` defaults to true) may use fewer threads when the CPU is
busy, which changes summation order and the last bits. It is pre-existing (independent of the dataset changes,
which leave CIFAR-100 inputs byte-identical). The assertion was not weakened.
Proposed fix (requires running the test, so left to the researcher): pin the threading the fixture was recorded
with, before torch is imported, e.g.
```bash
MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  python -B -m pytest -q -p no:cacheprovider tests/test_feddms_parity.py
```
on an otherwise idle CPU (not while the GPU matrix is using the cores). If it passes repeatedly, put these
variables in a `tests/conftest.py` (set before importing torch).

## 10. Resource estimates (from measured CIFAR-100 runs; others extrapolated)
Measured full CIFAR-100 runs (2 concurrent jobs): B01 0.30 h, A01 0.57 h, B03 0.74 h; FedDMS-family and
synthesis-heavy baselines run longer (CIFAR-100 GPU smoke, same short budget: A02 504 s, A03 626 s, A05 537 s,
A07 482 s versus the conflict-aware A06 1,634 s, A08 1,573 s, FedDMS 1,534 s). The 66-run CIFAR-100 Dir(0.5) matrix is
estimated at ~26 h with 2 jobs. CIFAR-10 has the same number of training images and image size, so expect
similar per-run time: ~26 h per dataset × distribution at 2 jobs, so CIFAR-10 + CIFAR-100 (6 tables) ≈ 6 days.
ImageNet-100 64×64 has ~1.8× the images at 4× the pixels: **unmeasured**, plausibly 5–8× the CIFAR time per run
and more GPU memory per job (fewer concurrent jobs); the smoke run will tell. Full 594-run matrix: on the order of
several weeks on one RTX 3090. Disk: result folders are MBs per run; the 20 GiB free-disk guard stops launches
first.

## 11. Remaining blockers and limitations
1. GPU smoke (researcher-run) still needed for ImageNet-100 (all), CIFAR-10 (B02, B04–B06, B08, B09 after its
   fix, B11, B12a/b, A0x) and CIFAR-10 Dir(0.1).
2. No mid-run checkpointing in the training code: `--resume` restarts a run; "checkpoint retention" is therefore
   not applicable. Adding resumable checkpoints across 22 methods (generators, pools, optimizer and RNG state)
   cannot be validated without training.
3. Some requested metrics do not exist in every run: calibration accuracy only when boundary diagnostics are on
   (off in these configs); per-client local accuracy, gradient interference, representation recoverability and
   transfer metrics come from the diagnostics / offline T-A path; generator/projection/assignment runtimes are
   in `boundary_log.json` for the FedDMS family only. Missing values are null, never 0.
4. Audit flags (registry): B04, B05, B08 near-chance in smoke; B02/B04–B06/B08 not re-audited against their
   papers; three official-code links unverified.
5. A04 KL projection: > 1 h per solve at 182 probes; optional.
6. W&B login missing; nothing synchronized.
7. ImageNet licensing: ImageNet terms of access apply to the HF repack (research, non-commercial).
8. `requirements.lock` holds one conda-local line (`packaging @ file://…`); the install command filters it.
9. Pending researcher decisions: A04 inclusion; the mandatory / supplementary split proposed in registry §5;
   sensitivity values in the template are placeholders.

## 12. Commits (local, branch feddms/main; nothing pushed)
| Commit | Content |
|---|---|
| 5c13de4 | CIFAR-10 / ImageNet-100 data path, dataset-aware normalisation and diagnostics rows, CAN latent fix, prep scripts, CLIP assets, Dir(0.5) protocols |
| 75bba04 | configs: datasets, protocols (IID/Dir 0.5/Dir 0.1), hardware, 621 resolved configs |
| 14d4e88 | environment specs and check_environment.sh |
| 3ac7d20 | run.sh launcher + tests |
| 8b188a8 | W&B naming, run ids, artifacts, sync_wandb.sh |
| 9a505dd | collect_results.py |
| (this commit) | docs: registry, run guide, results template, this report; matrix-queue duplicate guard |
