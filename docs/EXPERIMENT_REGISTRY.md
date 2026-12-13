# FedDMS experiment registry (authoritative)

Last updated 2026-12-13. Source of truth for method ids: `scripts/feddms_launch.py` (`REGISTRY`) →
`scripts/feddms_run_matrix.py` (`METHODS`, config overrides) → `configs/feddms_v1/*.yaml` (method configs).
Per-baseline paper audit, choices and tests: `docs/FedDMS_baseline_registry.md` (not repeated here in full).
References and links marked "(unverified)" for B02/B04–B06/B08 were not part of the repository audit (the existing
implementations were never re-audited against their papers); check them before citing.

Validation status vocabulary: **CPU-verified** = unit tests + CPU end-to-end run on the synthetic world + protocol
validator; **GPU-smoke** = finished a shortened real-data GPU run (2 rounds/task, tiny budgets; checks completion
only, no result); **GPU-full** = at least one full-budget real-data run completed. No method's results have been
reviewed for the paper yet.

## 1. Common protocol (every method)
ResNet-18 (random init), K = 20 clients, T = 5 tasks, shared class order, full synchronous participation,
5 rounds per task, 5 local epochs, Adam lr 1e-3 (weight decay 0), batch 64, no LR scheduler, single-global-model
evaluation by `GlobalEvaluator` on real test rows. Calibration rows are evaluation-only; they are never served to
training, replay, stewardship assignment or selection (`tests/test_feddms_datasets.py`).
A01 family (B01, A01, B03, A02–A08, FedDMS): FedAvg of parameters and BN buffers (`bn_buffer_policy:
fedavg_buffers`); server generator `advanced`, 500 steps per boundary, latent nz = 256 on CIFAR-100 and 100 on
CIFAR-10 / ImageNet-100 (`dataset_geometry`, the repository's historical convention); 200 synthetic samples per seen
class (`replay_mode: matched`); 10 consolidation (classifier) epochs; consolidation KD T = 1, weight 1 (B03,
A02–A08, FedDMS; 0 for A01). FedDMS constants (pre-registered): 10 probes per class, ρ = 0.5, γ ∈ [0.01, 5.0],
top-m = 5, conflict search ≤ 5 passes, candidate cap 2,000. Communication and memory budgets are measured, not
capped (`run_summary.json`: `communication`, `persistent_historical_memory_bytes`).

## 2. Methods

Supported datasets: all three (cifar10, cifar100, imagenet100_64). Supported protocols: iid, dir05, dir01. No
method is structurally restricted (see Section 5 for the combinations that are configured but unverified).

### 2.1 Foundational baselines
| ID | Name | Implementation | Memory | Reproduction | Method-specific settings | Validation | Experiments |
|---|---|---|---|---|---|---|---|
| B01 | FedAvg, no replay | `servers/server_genreplay.py` (`generator_replay: false`) | none | framework control | — | CPU-verified; GPU-full (CIFAR-100 Dir0.5 s0) | CIFAR-100 Dir0.5 s0 COMPLETED (exploratory matrix) |
| A01 | Uniform generative replay (no KD) | `servers/server_genreplay.py` | data-free (server generator) | bit-exact with the historical C0 control (`tests/test_feddms_parity.py`) | KD weight 0 | CPU-verified; GPU-full | CIFAR-100 Dir0.5 s0 COMPLETED |
| B03 | Uniform generative replay + consolidation KD (= F00) | `server_genreplay.py` + `common/consolidation.py` | data-free | C1 as specified | KD weight 1, T = 1 | CPU-verified; GPU-full; GPU-smoke CIFAR-10 | CIFAR-100 Dir0.5 s0 COMPLETED |

### 2.2 External research baselines (main table: no real exemplars)
| ID | Name / reference | Official code | Implementation | Memory | Reproduction | Method-specific settings (config) | Known deviations | Validation |
|---|---|---|---|---|---|---|---|---|
| B02 | FedLwF (LwF, Li & Hoiem, TPAMI 2018, federated) | — | `servers/serverFedLwF.py` (existing repo code) + `common/legacy_protocol.py` | none | existing implementation, common-protocol hookup | historical hard-coded values | not re-audited line by line | CPU-verified |
| B04 | AF-FCL (Wuerkaixi et al., ICLR 2024, "Accurate Forgetting for Heterogeneous FCL") | github.com/zaocan666/AF-FCL (unverified) | `servers/serveraffcl.py`, `trainmodel/AFFCL_models.py` | data-free (normalizing flow over features) | existing code, adapted | k_loss_flow 0.5, k_kd_last_cls 0.2, k_kd_feature 0.5, k_kd_output 0.1, flow_lr 5e-3, flow_epoch 5 | own ResNet-18+CBAM backbone; lr 1e-3 (historical 1e-2); two repo defects fixed behind switches; **audit flag**: near-chance global model in smoke; GPU-only; ImageNet branch reused for 64×64 | CPU-n/a (GPU-only); smoke flagged |
| B05 | DGR-FCL / FedDGR (deep generative replay, federated) | — | `servers/serverdgr.py` | data-free | existing code | g_lr 0.01, g_steps 100, kd 0.5, bn 1, oh 1, nz/latent 256 (CIFAR-10/ImageNet-100: nz 100 as the protocol requires) | `dgr_round_sync` restores the per-round broadcast; **audit flag**: 0.0 task-0 global acc in smoke | CPU-verified |
| B06 | TARGET (Zhang et al., ICCV 2023) | github.com/zj-jayzhang/Federated-Class-Continual-Learning (unverified) | `servers/servertarget.py`, `utils_core/target_utils.py` | data-free | existing code | historical values | synthetic data in the run folder; 64×64 synthesis/augmentation added (adaptation) | CPU-verified |
| B07 | LANDER (Tran et al., CVPR 2024) | github.com/tmtuan1307/lander (no licence) | `servers/server_lander.py`, `clients/client_lander.py` | data-free + fixed CLIP label-text embeddings | re-implementation (paper + official code read) | r 0.015, λ_ltc 5, α_cur 0.2, α_pre 0.4, τ 2, 40+10 synthesis rounds × 40 steps, student 50 steps | masked head instead of a growing head; common protocol budgets; see baseline registry | CPU-verified; GPU-smoke CIFAR-10 |
| B08 | MFCL (Babakniya et al., NeurIPS 2023) | github.com/SaraBabakN/MFCL-NeurIPS23 (unverified) | `servers/serverMLCL.py`, `trainmodel/mfcl_utils.py` | data-free | existing code, label bug fixed | historical values | generator generalised to 64×64 (`init_size = img_size // 4`, adaptation, no paper value); **audit flag**: new-task acc 0.0 in smoke | CPU-verified |
| B09 | CAN (Rong et al., ICML 2025) | github.com/XuankunRong/CAN (README only) | `servers/server_can.py`, `clients/client_can.py` | data-free | re-implementation, CAN-adapted | λ 0.67, nz 256 (Table 4, every dataset), 30 rounds × 80 steps, buffer 1,250 | expertise from client training data (paper: test set); unspecified schedule from TARGET/LANDER | CPU-verified; GPU-smoke CIFAR-10 failed on a latent-size bug, fixed in 5c13de4, **not re-smoked** |

### 2.3 External research baselines (reference table: real exemplars or other memory)
| ID | Name / reference | Implementation | Memory | Method-specific settings | Validation |
|---|---|---|---|---|---|
| B10 | FeDMRA (Wang et al., arXiv 2603.28455) | `servers/server_exemplar.py`, `clients/client_exemplar.py` | real exemplars, M = 2,000 | m_max 400, a 0.5, δ 0.1, PIM 40 epochs | CPU-verified; GPU-smoke CIFAR-10 |
| B11 | ReSCENE (Kang et al., arXiv 2609.38833) | `servers/server_rescene.py` | real-initialised surrogates (IPC 10) | 25 DM steps, 100 server epochs, ρ 5 | CPU-verified |
| B12a | PRO (Nguyen et al., arXiv 2606.15695) | `servers/server_pro.py`, `clients/client_pro.py` | class feature statistics | λ_prox 1e-2, λ_aux 0.05, γ 0.1, 20 pseudo/class | CPU-verified |
| B12b | PRO-MAX (same paper) | same, `pro_max: true` | class feature statistics + 128-sample cache | K 5, τ_u median | CPU-verified |
| B13 | FedCBDR (Qi et al., NeurIPS 2025) | `servers/server_exemplar.py` | real exemplars, 500 per task | τ_old 0.9, τ_new 1.1, w_old 1.1, w_new 0.9 | CPU-verified; GPU-smoke CIFAR-10 |

### 2.4 Internal mechanism controls (all: B03 + the switches listed; `server_feddms.py`)
| ID | Name | assignment | projection (scope) | replay | transfer | Validation |
|---|---|---|---|---|---|---|
| A02 | Centralized frozen-probe KD | none | none | uniform | probe | CPU-verified; GPU-smoke CIFAR-100 |
| A03 | Centralized margin projection | none | margin (global) | uniform | projected_global | CPU-verified; GPU-smoke CIFAR-100 |
| A04 | Centralized KL projection (**optional**) | none | KL (global) | uniform | projected_global | CPU-verified; **one KL solve took > 1 h at 182 probes** — excluded from `--all-methods` |
| A05 | Uniform personalized projection | uniform | margin (personalized) | uniform | steward | CPU-verified; GPU-smoke CIFAR-100 |
| A07 | Random stewardship + partitioned replay | random (seeded min-cost flow) | margin (personalized) | partitioned | steward | CPU-verified; GPU-smoke CIFAR-100 (240 FEASIBLE solves) |

### 2.5 Ablation variants (factorial, conflict-aware assignment fixed)
| ID | Factorial | assignment | projection | replay | transfer | Validation |
|---|---|---|---|---|---|---|
| B03 | F00 | — | none | uniform | uploads | as above |
| A08 | F01 | conflict | margin (personalized) | uniform | steward | CPU-verified; GPU-smoke CIFAR-100 |
| A06 | F10 | conflict | none | partitioned | uploads | CPU-verified; GPU-smoke CIFAR-100 |
| FedDMS | F11 | conflict | margin (personalized) | partitioned | steward | below |

### 2.6 FedDMS
| ID | Implementation | Memory | Settings | Validation | Experiments |
|---|---|---|---|---|---|
| FedDMS (internal id `Ours`) | `servers/server_feddms.py` (on the A01 client), `flcore/feddms/{probes,projection,stewardship,consolidation}.py` | data-free generator + frozen probe targets (`feddms_probe_memory_bytes`) | Section 1 constants; online path imports no cvxpy/clarabel/osqp | CPU-verified (42 FedDMS tests); GPU-smoke CIFAR-100 (bit-identical solo vs concurrent) and CIFAR-10 | CIFAR-100 Dir0.5 s0 RUNNING (exploratory matrix) |

## 3. Datasets (`configs/datasets/*.yaml`; checksums verified by `bash scripts/check_environment.sh --full`)
| | CIFAR-10 | CIFAR-100 | ImageNet-100 (64×64) |
|---|---|---|---|
| id | `cifar10` | `cifar100` | `imagenet100_64` |
| Root | `~/data/cifar10-classes` | `~/data/cifar100-classes` | `~/data/imagenet100_64-classes` |
| Version | official python tarball, md5 c58f3010… | official python tarball, md5 eb9058c3… | HF `benjamin-paine/imagenet-1k-64x64` @ f12246fe…, 7 parquet files sha256-checked |
| Prepared by | `scripts/prepare_cifar10_classes.py` | (pre-existing) | `scripts/prepare_imagenet100_64.py` (env `feddms-data`) |
| Classes / resolution | 10 / 32×32 | 100 / 32×32 | 100 / 64×64 |
| Rows per class: train / calibration / test | 0–4499 / 4500–4999 / 5000–5999 (official test) | 0–449 / 450–499 / 500–599 (official test) | 0–816 / 817–907 / 908–957 (ILSVRC val, 50 per class) |
| Normalization (mean; std) | (0.4914, 0.4822, 0.4465); (0.2470, 0.2435, 0.2616) | (0.5071, 0.4867, 0.4408); (0.2675, 0.2565, 0.2761) | (0.485, 0.456, 0.406); (0.229, 0.224, 0.225) |
| Augmentation | crop 32 pad 4, flip | crop 32 pad 4, flip | crop 64 pad 8, flip |
| Manifest sha256 | 50d08593… | 9919c45f… | 3b7bde0e… |
| Class mapping | file c = CIFAR-10 label c | file c = fine label c | `MANIFEST.json` `classes[i]` → ILSVRC index, name |
| Tasks | 5 × 2 classes | 5 × 20 | 5 × 20 |

ImageNet-100 construction: 100 classes = `numpy.random.default_rng(0).choice(1000, 100, replace=False)`, sorted
ILSVRC indices; per class the first 908 train images in parquet order (908 = the smallest train count among the
chosen classes), then the 50 ILSVRC validation images as test. Every image decodes as a 64×64 RGB JPEG (checked).
ImageNet terms of access apply (research, non-commercial). Calibration holdout: the last 10% of the train rows on
every dataset (ceil), matching CIFAR-100's 450/50. Train, calibration and test are disjoint row ranges; protocols
only address train rows (`test_real_protocols_only_address_trainable_rows`).

Dataset-specific protocol differences: CIFAR-10 has 2 classes per task (the usual 5-task CIFAR-10 split) instead of
20; with Dir(0.1) this leaves **29 of 100 client-task shards empty** and some with a single image (CIFAR-100 and
ImageNet-100 have none). The prereg's "rows 450–499 / 500–599" are CIFAR-100's; the evaluation helpers use each
dataset's own rows (`diagnostics.set_dataset`).

## 4. Protocols (`configs/protocols/*.yaml`; files `outputs/feddms_v1_protocols/`, hashes in its `MANIFEST.json`)
| id | allocation | α | K | participation | order | seeds |
|---|---|---|---|---|---|---|
| iid | IID | — | 20 | 100% | shared | 0, 1, 2 |
| dir05 | Dirichlet | 0.5 | 20 | 100% | shared | 0, 1, 2 |
| dir01 | Dirichlet | 0.1 | 20 | 100% | shared | 0, 1, 2 |

For a given dataset and seed the class order is identical across the three distributions (paired). CIFAR-100 has
seeds 0–9 for the confirmatory matrix; the others have 0–2.

## 5. Experiment matrix
- **Configured:** 23 ids × 3 datasets × 3 protocols × 3 seeds = 621 resolved configs (`configs/experiments/`,
  regenerated by `bash run.sh --materialize`, drift-tested). **Main matrix (`--all-methods`): 22 × 27 = 594**
  (A04 optional, 27 more).
- **The 132 configs validated earlier** were 22 methods × {CIFAR-10, ImageNet-100} × Dir(0.5) × 3 seeds, a subset
  of the 594, resolved identically (`cifar10/dir05`, `imagenet100_64/dir05`).
- **Unsupported combinations:** none structurally. Configured but **not GPU-verified**: every ImageNet-100 run
  (no smoke yet; per-run GPU memory unmeasured); CIFAR-10 for B02, B04, B05, B06, B08, B09, B11, B12a, B12b and
  all A0x controls; CIFAR-10 Dir(0.1) for every method (empty client-task shards). B04 is GPU-only.
- Proposed classification (for the researcher to confirm; nothing is launched):

| Class | Runs | Count |
|---|---|---|
| Mandatory main comparison | B01, B02, B03, B04–B09, FedDMS × 3 datasets × 3 protocols × 3 seeds | 10 × 27 = 270 |
| Mandatory ablations | A01, A02, A03, A05, A06, A07, A08 × 27 | 7 × 27 = 189 |
| Reference table (supplementary, different memory) | B10, B11, B12a, B12b, B13 × 27 | 5 × 27 = 135 |
| Scientific diagnostics | offline T-A (`scripts/feddms_offline.py`, snapshots at b = 1, 3); boundary diagnostics | — |
| Optional | A04 × 27; sensitivity; robustness; CIFAR-100 confirmatory seeds 3–9 | — |

Duplicates avoided: F00/F01/F10/F11 are B03/A08/A06/FedDMS (no separate runs); the running CIFAR-100 exploratory
matrix counts toward cifar100/dir05 and `run.sh` skips its runs.

## 6. Existing experiment status (2026-12-13 15:45)
CIFAR-100 Dir(0.5) exploratory matrix (`outputs/feddms_v1/matrices/exploratory_3seed`, launched before `run.sh`,
2 concurrent jobs, 22 methods × seeds 0–2 = 66 runs, seed-major): B01, A01, B03 seed 0 COMPLETED; A02 and FedDMS
seed 0 RUNNING; the rest queued in that runner. Everything else PENDING. Earlier GPU smoke runs are not results.
Live view: `bash run.sh --status`.

## 7. Remaining blockers
1. GPU smoke (researcher-run) for ImageNet-100 and for the CIFAR-10 methods listed in Section 5, incl. B09 after
   its fix — commands in `docs/RUN_EXPERIMENTS.md` §6a.
2. A04 runtime (KL solve) — optional unless the researcher decides otherwise.
3. Audit flags B04, B05, B08 (near-chance global model in smoke) — check their first full runs before use.
4. W&B upload needs `wandb login` on this machine (no credential present).
5. Mid-run checkpoint resume does not exist in the training code; `--resume` restarts a run from the beginning.
