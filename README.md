# FedDMS: Federated Distributed Memory Stewardship

*Learning Together, Remembering Differently: Distributed Historical Retention for Federated Class-Incremental Learning* (working title).

A research framework for data-free federated class-incremental learning (FCIL) on a single global model, together with the baselines and controls used to evaluate FedDMS.

## Environment
A fresh conda env `feddms` (Python 3.12, torch 2.6.0+cu124). Exact steps, deviations and lock-file hashes are in `envs/ENVIRONMENT.md`; pins are in `requirements.lock`. Run everything inside `conda activate feddms`, with `python -B`. Offline diagnostic solvers (`requirements-diagnostic.txt`) are never imported by the online path.

## Data and protocols
```sh
# CIFAR-100 class files: per class, 500 train rows then 100 test rows, float32 in [0, 1]
python -B scripts/prepare_cifar100_classes.py --tar cifar-100-python.tar.gz --out ~/data/cifar100-classes
# Protocols: shared class order, n_train = 450 (rows 450-499 = calibration pool, never trained on)
python -B scripts/make_fcl_protocol.py --order shared --n-train 450 --num-clients 20 --num-tasks 5 \
    --allocation dirichlet --alpha 0.5 --seed 0 --out-dir outputs/feddms_v1_protocols/cifar100_T5_K20_shared_dir0.5_n450_seed0
python -B scripts/feddms_verify_calibration.py --data-dir ~/data/cifar100-classes \
    --protocol-dir outputs/feddms_v1_protocols/cifar100_T5_K20_shared_dir0.5_n450_seed0 --out calibration.json
```
The committed protocols (seeds 0–9; Dir 0.5, Dir 0.1 and IID; plus the K = 2, T = 4 smoke protocol) are listed with their hashes in `outputs/feddms_v1_protocols/MANIFEST.json`. Configs pin these hashes, and the startup checks (`system/flcore/common/protocol.py`) refuse any mismatch.

## Running
```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B system/main.py --cfp configs/feddms_v1/smoke.yaml            # never evidence
python -B system/main.py --cfp configs/feddms_v1/a01_dir05_diag.yaml   # Stage 2 instrumented baseline
python -B scripts/feddms_run_matrix.py plan --matrix screening_seed0   # matrices + GPU-hour estimates
python -B -m pytest -q -p no:cacheprovider tests                        # FEDDMS_SLOW=1 adds the slow pins
```
Each run writes, among other files:
- `global_eval.jsonl` and `global_acc_matrix_{pre,post}.csv`: the explicit single-global-model evaluation;
- `global_summary.json`, `run_summary.json` and `run_manifest.json` (git commit, config, requirements.lock and protocol hashes);
- optional snapshots for offline diagnosis.

Weights & Biases mirrors the local files. Without a key, it falls back to offline mode; push those runs later with `wandb sync`. Never commit a key: `scripts/check_no_secrets.sh` runs as a pre-commit hook.

## Methods
| ID | Method | Status |
|---|---|---|
| B01 | FedAvg, no replay (`GenReplay`, `generator_replay: false`) | implemented |
| A01 | Uniform generative replay, the clean common baseline | implemented |
| B03 | A01 + C1 transfer at consolidation | implemented |
| A02–A08, Ours | FedDMS controls and full method (`FedDMSServer` switches) | Phase 6 |
| B02, B04–B12 | External baselines | see `docs/FedDMS_baseline_registry.md` |

The older independent baselines in `system/flcore/servers` (FedLwF, AF-FCL, FedDGR, TARGET, LANDER, MFCL, GLFC, FedCIL, L2P, FedALA, FedAS, FedDBE, FedProx, FedNova, …) stay registered in `system/main.py`. They are pinned by `tests/test_baseline_pinning.py`.

## History
FedDMS replaces the earlier FedRUA / OursV2 method (ICLR 2027 submission and rebuttal). That code, its configs, tests and run records are no longer on this branch. They are preserved, unchanged, at tag **`fedrua-final-d852c18`** (commit d852c18). The clean A01 baseline was proven bit-exact with that code's C0 control before its removal (`FEDDMS_CHECKPOINT1a_PARITY.md`). Results from the two code bases must not be pooled: A01 is a new baseline, and clients now train on 450 images per class.
