# FedDMS v2 strict: experiment protocol (CIFAR-10 screening)

Formula IDs refer to `FedDMS_V2_MATHEMATICAL_FORMULATION.md`. Cells are defined in `configs/feddms_v2/methods.yaml`;
switch defaults are in `configs/feddms_v2/base.yaml` (`config_version: v2s-2`).

## 1. Fixed setting (inherited, enforced)

Inherited unchanged from the materialized, verified A01 config
`configs/experiments/<dataset>/<protocol>/A01__s<seed>.yaml`. `check_inherited` refuses any v2 config that changes
optimizer, lr, batch, local epochs, rounds, model, clients, tasks, classes per task, replay ratio, loss reduction,
replay weight, BN buffer policy, lr decay, n_train, data mode or test images per class (test 74).

- **Data:** CIFAR-10, the repository's shared class order, K = 20 clients, T = 5 tasks × 2 classes, protocol
  `outputs/feddms_v1_protocols/cifar10_T5_K20_shared_iid_n4500_seed0` (regenerated; sha256 matches the pinned hashes).
  Rows per class: 4,500 train / 500 calibration / 1,000 test.
- **Model:** ResNet-18 from scratch, 512-d features, linear head Linear(512, 10). Row c = class id c.
- **Optimization:** Adam lr 1e-3, created once per client and never reset; batch 64; 5 local epochs; 5 rounds per
  task; full participation; AMP; BN buffers averaged (`fedavg_buffers`).
- **Replay:** 1:1, one replay batch per current batch, separate means, λ_r = 1 [L.3], [L.4].
- **Never in memory or replay:** calibration and test rows, past-task rows not already retained, and other clients'
  data [M1.2]. The client refuses to load any task but the current one (test 6).

## 2. v2 settings (provisional, untuned)

| Setting | Value | ID |
|---|---|---|
| Memory per client M_k | 50 (screen); prepared 20, 100, 200 | M1.1 |
| Class capacity | B = max(1, ⌈0.5·\|C_old\|⌉), effective cap min(B, ⌊M/m_min⌋); uniform uses all eligible classes | M1.4 |
| Redundancy q / m_min | 2 / 1 | M1.6 |
| Exemplar selection | seeded prefix of a fixed permutation, identical across cells | M1.3 |
| Loss mask | active set A_k (Core cells); seen set in the replay gate | L.1 |
| KD | off, except G10, G11 and the KD ablation (λ_d = 1, T = 2, over C_old, teacher = previous global model) | L.5 |
| Reconstruction | boundary, J_rec = 10, μ = 0.01, η = 1/L̂, class-balanced, missing rows frozen | R.3–R.7 |
| Interference | pairwise, λ_I = 1; dual-QP only in FedDMS-v2-QP (ρ_r = 0.1) | M1.7, Q.5 |
| Solver | seeded local search; exact enumeration is for small instances and tests only | M1.8 |

## 3. Controls (spec §17)

### 3.1 Replay sanity gate (`feddms_v2_replay_gate`)

Uniform memory, true FedAvg of the whole model, seen-class CE.

| ID | Replay | KD |
|---|---|---|
| G00 | existing synthetic generator (server consolidation off) | — |
| G01 | private real, M = 50 | — |
| G10 | synthetic | replay-only KD |
| G11 | private real | replay-only KD |

Steps, architecture and optimizer are matched: participation depends on current data only (a current batch of size < 2 is skipped in every cell), and each step adds one replay sample per current sample when replay is available. Remaining exposure differences (a real-replay client with no memory replays nothing) are part of the comparison and are logged per client (`processed_replay`). Task 0 has no
replay or KD, so all four cells train the same task-0 model from the same seed. The generator is built under an
isolated RNG so that it does not shift the task-0 stream. No checkpoint is shared between runs; compare the task-0 rows
of the accuracy matrices to confirm they match. Real replay is a privileged comparison relative to exemplar-free
methods, not an upper bound.

### 3.2 Memory × aggregation factorial (`feddms_v2_memory_factorial`)

Active mask, KD off, no reconstruction, M = 50. Backbone aggregation is identical in all cells [A.1]; new-class rows use the n_new rule [A.3] in every cell **except V2-F00**, whose whole classifier is FedAvg (n_k weights). These coincide under IID and differ under non-IID.

| ID | Allocation | Historical rows |
|---|---|---|
| V2-F00 | uniform | **true FedAvg** of the whole classifier (control required by §17.2: the common new-class rule uses n_new, not n_k) |
| V2-A00 / A01 | uniform | ordinary / eligibility-gated |
| V2-A10 / A11 | random concentrated | ordinary / steward-gated |
| V2-A20 / A21 | conflict-aware concentrated | ordinary / steward-gated |

### 3.3 Reconstruction factorial (`feddms_v2_reconstruction_factorial`)

All cells use steward aggregation before reconstruction.

| ID | Allocation | Reconstruction |
|---|---|---|
| V2-R00 / R01 | uniform | off (= V2-A01) / joint CE |
| V2-R10 / R11 | random | off (= V2-A11) / joint CE |
| V2-R20 / R21 | conflict-aware | off (= V2-A21) / joint CE |
| V2-R31 | aggregation-aware | joint CE |

### 3.4 Named methods and ablations

FedDMS-v2-Core = V2-A11, -Conflict = V2-A21, -Reconstruct = V2-R21, -Full = V2-R31, and -QP = Reconstruct with the
dual-QP assignment cost. Single-switch ablations on Reconstruct (`feddms_v2_ablations`): seen-class CE, replay KD,
reconstruction every round, J_rec = 20, μ = 0.1, sample-balanced reconstruction, q = 1, strict row freezing.
Concentration and budget go through `--concentration` and `--memory-budget`. **Not available:** the global margin-QP
ablation. The solver exists and is tested, but it is not wired into training (formulation I9); every manifest records
`global_margin_qp: false`.

## 4. Endpoints [E.1]–[E.5]

- **Primary (comparable to every baseline):** accuracy matrix with argmax over all C outputs
  (`global_acc_matrix_post.csv`, common evaluator), AA_T (zero-based, 1/(t+1)), and unclipped forgetting F_T.
- **Secondary (v2 evaluator, `v2_global_eval.jsonl`):** seen-restricted matrix, sample-weighted pooled accuracy,
  A_old, A_new, H, old→new confusion, per-class accuracy, and pre- vs post-reconstruction accuracy (Δ_rec).
- Compare like with like: all-output to all-output, seen-restricted to seen-restricted (I4).
- Seeds: mean and sample s.d. Three seeds are exploratory evidence, not significance.

## 5. Resource accounting (spec §19)

`run_summary.json` reports exemplar bytes as stored, teacher bytes (when KD is on), generator bytes, extra upload
bytes (geometry and reconstruction summaries), solver seconds and reconstruction seconds. Optimizer state is not
counted separately: it is identical across cells (same model, same Adam). Exemplar counts alone never justify a
"memory-matched" claim against generator or feature-memory methods.

## 6. Rules

- No choices driven by the test set. Select variants on calibration metrics or the pre-registered primary endpoint.
- No fabricated results; negative results are reported.
- One GPU job at a time by default. Completed runs are never overwritten.
- CIFAR-100 and ImageNet-100 only after the CIFAR-10 review.
