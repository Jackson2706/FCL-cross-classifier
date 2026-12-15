# FedDMS v2 — Pre-Training Data Pipeline Audit (IID and Non-IID)

Branch `feddms/v2-strict`. CPU only: no training, GPU job, model inference or fitting was run. Every number in this
document comes from the actual dataset files and partition manifests. It is produced by
`python -B scripts/feddms_v2_data_audit.py --write-missing`, and its outputs are in `docs/data_audit/feddms_v2/`
(`audit_stats.json`, `table_*.csv`, `matrices/`, `figures/`, `audit_summary.json`). The paper protocol is in
`docs/FedDMS_V2_DATA_PROTOCOL_SPECIFICATION.md`.

## 1. Executive summary

**The existing data pipeline is correct for the declared protocol. I preserved it. No partition changed.**

- **Manifests.** All 27 manifests (3 datasets × {IID, Dir 0.5, Dir 0.1} × seeds 0–2) regenerate to exactly the hashes
  pinned in every method config.
- **Real reader.** Every training sample of every manifest went through the real reader, checked by stable sample
  id (class, row). There were 0 duplicates, 0 missing and 0 unexpected samples, and every client received exactly
  its manifest rows.
- **Schedule.** The task schedule is global and identical across protocols for each seed.
- **Dirichlet.** Sampling is class-wise over clients, with the configured α. No minimum-size conditioning exists.
- **Moments.** Raw and effective Dirichlet moments match theory within Monte-Carlo error.

Three real problems were found and fixed. None changes sample ownership, so no manifest version changed.

| # | Problem | Effect | Fix |
|---|---|---|---|
| P1 | The shared evaluator (every method) scored argmax over **all C outputs**, so unseen future classes stayed in the prediction space (§24 violation). v2 had its own masked metric, but the baselines did not. | The primary class-incremental metric was not available on equal terms for all methods | Additive seen-masked accuracy, computed in the same forward pass: `acc_seen_masked`, `global_acc_matrix_*_seen_masked.csv`, `final_*_seen_masked`. Existing outputs are unchanged. |
| P2 | Shared training loaders built a shuffled sampler over a **0-row shard** (`ValueError`). Found by Codex. | Any comparison method on CIFAR-10 Dir 0.1 would crash (66 empty client-tasks across seeds 0–2) | `shuffle=len(data) > 0` in `clientbase` and `client_genreplay`. Non-empty shards are bit-identical. v2's duplicate guard was removed. |
| P3 | The launcher checked only the `MANIFEST.json` hash, not the class files. Found by Codex. | A replaced class file with the same name would pass preflight | `check_data` verifies every class file against its `MANIFEST.json` digest (about 8 s for all three datasets) |

Things that are not bugs and stay as they are, documented:
- IID's deterministic remainder placement: CIFAR-100 and ImageNet-100 only, quantity CV ≤ 0.022, labels unaffected.
- Exact pixel duplicates across the official splits of CIFAR-100 (14 groups) and ImageNet-100 (3 groups).

One blocker outside the v2 screening: the cross-method (v1) launcher cannot resolve configs because `configs/feddms_v1/`
was deleted in your commit `a9eda65` (§17).

## 2. Actual data flow (run.sh → data loader)

| # | Component | File:line | Input → output | Effective config | Behaviour | Status |
|---|---|---|---|---|---|---|
| 1 | Dataset preparation | `scripts/prepare_cifar10_classes.py`, `prepare_cifar100_classes.py`, `prepare_imagenet100_64.py` | source archive → `<c>.npy` (train rows, then test rows), float32 [0,1] CHW, `MANIFEST.json` | md5 check of the tarball; ImageNet: HF revision + parquet sha256 | files verified against `MANIFEST.json` (Table H) | PASS |
| 2 | Download source / version | `configs/datasets/<ds>.yaml` `record` | — | CIFAR md5 `c58f…`/`eb90…`; HF `benjamin-paine/imagenet-1k-64x64@f12246fe` | `MANIFEST.json` sha256 equals the config pin | PASS |
| 3 | Train / cal / test split | `system/utils/data_utils.py:301` (`set_protocol_dataset`), `:97`, `:106` | rows of `<c>.npy` | n_train = 4500 / 450 / 817; train_rows = 5000 / 500 / 908 | train [0, n); cal [n, train_rows); test [train_rows, +test) | PASS |
| 4 | Global class permutation | `scripts/make_fcl_protocol.py:51,54` | seed → π | `default_rng([seed, 0])` | one permutation, cut into 5 groups | PASS |
| 5 | Client task permutations | `make_fcl_protocol.py:55`; `protocol.py:61` | — | `order: shared` | all K rows identical; startup refuses other layouts | PASS |
| 6 | Global task construction | `data_utils.py:212,222` | class_order[k], t → classes [tP, (t+1)P) | cpt = 2 / 20 / 20 | zero-based t = 0..4 | PASS |
| 7 | IID partition | `make_fcl_protocol.py:65,68` | N_c rows → K shards | stream 2 | seeded permutation + `np.array_split`, per class | PASS |
| 8 | Non-IID partition | `make_fcl_protocol.py:72,36,74` | N_c rows → counts | α from `configs/protocols/dir0{5,1}.yaml` | p_c ~ Dir(α·1_K) over clients, largest remainder | PASS |
| 9 | Partition manifests | `outputs/feddms_v1_protocols/<prefix>_<tag>_n<n>_seed<s>/` | — | pinned sha256 in every config | 27/27 regenerate exactly (§16) | PASS |
| 10 | Loading | `system/main.py:67,69,82,88` | config → `data_utils` mode + protocol dataset | `cifar_data_mode: partitioned_normalized` (validated, `protocol.py:42`) | protocol reader, `PROTOCOL_DATASETS` transforms | PASS |
| 11 | Shard reader | `data_utils.py:81,102,104` | (client k, task t) → rows with `train_assign[c] == k` | — | empty class skipped; empty shard returns a (0, 3, H, W) tensor | PASS |
| 12 | Client init / next task | `clientbase.py` (`next_task`), `client_feddms_v2.py:55` | task t → `train_data` of task t | — | dataset replaced at each task | PASS |
| 13 | Current-task loader | `clientbase.py:193`, `client_feddms_v2.py:47` | `train_data` → batches | batch 64, `drop_last` | v2 refuses any task other than the current one; empty shards give 0 batches (fix P2) | PASS |
| 14 | Memory manager | `memory.py:79,101,140`; `client_feddms_v2.py:87,103` | own rows (checked against `train_assign`) + retained → B_k | M = 50, `[seed, 7919, k, c, t]` | assigned classes only, capacity, provenance, irreversible eviction | PASS |
| 15 | Replay loader | `client_feddms_v2.py:156,161`; `memory.py:156` | memory → b items per batch | 1:1, seeded by `SeedSequence([s, 7, k, round])` | without replacement within a round; train transform | PASS |
| 16 | Reconstruction data | `client_feddms_v2.py:147,111` | retained B_k,c + current D_k,c → features | test transform, frozen encoder | no other source | PASS |
| 17 | Global evaluation | `global_eval.py:27,53`; `server_feddms_v2.py:149,259`; `diagnostics.py:30` | test rows of tasks 0..t | — | union of the client test shards = every official test row once; seen-masked argmax (fix P1) | PASS |
| 18 | Checkpoint / resume | `feddms_v2_launch.py:338` | — | — | no mid-run resume; `--resume` restarts a failed run from task 0 | see §15 |
| 19 | Method overrides | `feddms_v2_launch.py:90` (`a01_config`) | materialized A01 config + v2 switches | protocol fields never overridden | v2 cells inherit the A01 protocol, data_dir and rows (test d60) | PASS |
| 20 | Legacy branches | `data_utils.py:183,212,317,378` | — | — | `legacy_full_raw` (replicates whole classes), client-specific order, modulo class-order wrap, and the direct CIFAR-10 reader with CIFAR-100 normalization are **unreachable** for v2: `protocol.validate` requires `partitioned_normalized` + shared order, and `read_client_data` routes protocol datasets to the protocol reader | PASS (dead for strict runs) |

How the effective configuration was checked without training:
- The audit reads the **materialized run config** (`configs/experiments/<ds>/<p>/A01__s<seed>.yaml`, the file `run.sh`
  resolves).
- It configures `data_utils` exactly as `main.py` does.
- It calls `read_client_data` for every client and task.
- α is traced as: `configs/protocols/*.yaml` → `make_fcl_protocol.build` → regenerated array == pinned hash ==
  on-disk array → reader.

## 3. Dataset sources

| Dataset | Source / version | Resolution | Classes | Train / class | Cal / class | Test / class | Totals (train / cal / test) | Class mapping |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | official tarball md5 `c58f30108f718f92721af3b95e74349a` | 32×32 | 10 | 4,500 | 500 | 1,000 | 45,000 / 5,000 / 10,000 | file c = label c |
| CIFAR-100 | official tarball md5 `eb9058c3a382ffc7106e4002c42a8d85` | 32×32 | 100 | 450 | 50 | 100 | 45,000 / 5,000 / 10,000 | file c = fine label c |
| ImageNet-100 | HF `benjamin-paine/imagenet-1k-64x64` rev `f12246fe…`, `default_rng(0).choice(1000, 100)` sorted | 64×64 | 100 | 817 | 91 | 50 (ILSVRC val) | 81,700 / 9,100 / 5,000 | file k = k-th selected ILSVRC id (`MANIFEST.json` `classes`) |

- **Per-class counts** are equal within each dataset; this is enforced by the reader layout and checked in
  `data_files`.
- **ImageNet-100** uses 908 training rows per class (the smallest available count; several classes have fewer than
  1,300) at 64×64. It is not the original resolution or split size.

## 4. Global task schedule

C = 10 (CIFAR-10) or 100, T = 5, P = C/T.
- **Formula.** π is `default_rng([s, 0]).permutation(C)`, and C_new^t = π[tP:(t+1)P] with t = 0..4.
- **Verified for all 27 manifests:**
  - disjoint task sets (d03);
  - complete coverage (d04);
  - every client's labels at task t ⊆ C_new^t through the real reader (d02, d05);
  - |C_seen^t| = 2, 4, 6, 8, 10 or 20, …, 100 (d06);
  - one permutation shared by all clients (d01);
  - identical across IID, Dir 0.5 and Dir 0.1 for the same seed (d07; `identity.order_same_across_protocols`).
- **Seeds.** Different seeds give different orders, so the class-order seed is the experiment seed (Table I).
- **Figures.** `figures/<ds>_task_schedule_s0.png`.

## 5. IID implementation

- **Algorithm.** Stratified, balanced IID. For each class c: a seeded permutation of its N_c row ids, then
  `np.array_split` into K shards. Client k gets shard k (`make_fcl_protocol.py:65–69`).
- **Reference allocation.** This matches §8.2 with q_c = ⌊N_c/K⌋ and R_c = the first r_c = N_c mod K clients, and
  max_k n_k,c − min_k n_k,c ≤ 1. Every sample is kept: ownership is one integer per row (d16, d17).
- **Remainder placement.** Not randomized: `array_split` gives the extra row to the lowest-index clients, for every
  class. Effect:
  - CIFAR-10 (4500/20 = 225): none.
  - CIFAR-100: clients 0–9 hold 23 rows per class and clients 10–19 hold 22 (460 vs 440 per task, size CV 0.022).
  - ImageNet-100: clients 0–16 hold 41 and 17–19 hold 40 (size CV 0.009).
  - Each client still holds the same count of every class, so its label distribution equals the task's exactly
    (TV = JS = 0, normalized entropy 1; d18).
- **Decision.** Kept. The deviation is quantity-only, small and documented. Changing it would change the pinned
  manifests and invalidate existing results.
- **No replication.** IID is not replicated: each (class, row) has one owner, and the client total is N_c/K per
  class (d15). The replicating `legacy_full_raw` mode cannot run under `protocol.validate`.
- **Reproducibility.** Identical hashes on regeneration (d19). Seeds 0, 1, 2 give distinct ownership (d20,
  `identity.assign_distinct_across_seeds`).

## 6. Non-IID (Dirichlet) implementation

- **Sampling.** For each class (`make_fcl_protocol.py:65–74`): `images = alloc_rng.permutation(N_c)`, then
  `p = alloc_rng.dirichlet(alpha * np.ones(K))`. That is a K-vector over **clients**, drawn inside the class loop
  from one generator created once: stream 2, never reseeded.
- **Integer allocation.** Largest remainder (`:36`): floor, then +1 to the largest fractional parts, ties to the lower
  client id. `assert counts.sum() == n`.
- **Ownership.** `assign[c, images] = np.repeat(arange(K), counts)`.
- **α in the code.** α is taken from `configs/protocols/dir05.yaml` (0.5) and `dir01.yaml` (0.1). The
  `default_rng` spy test (d21/d22/d26/d27) records 10 draws for CIFAR-10, each with α vector = α·1_20 of shape (20,),
  all distinct, from exactly 3 generators.
- **Conditioning.** The realised counts are exactly `largest_remainder_counts(p, N_c)` of the single draw (d33/d34).
  There is no minimum size, resampling, cap, rebalancing or duplication.
- **Allocation model.** Largest remainder, not multinomial.

The 20 common errors of §9.5, as checked:

| # | Error | Finding |
|---|---|---|
| 1 | one vector reused for every class | no: one draw per class (d27; mutation `dirichlet_reuse` caught) |
| 2 | wrong axis | no: shape (K,) over clients (d22) |
| 3 | wrong α | no: config → manifest (d21; mutation `alpha_ignored` caught) |
| 4 | seed reset in the class loop | no: 3 generators total (d27) |
| 5–7 | duplication, remainder loss, shared ids | no (d08–d11, d24/25, Table C) |
| 8 | every client forced to own every class | no: 66 empty client-tasks on CIFAR-10 Dir 0.1 |
| 9–11 | rebalancing, resampling, size caps | none in the code (d33/34) |
| 12 | test set partitioned like training | no: test shards are an even `array_split` of the official test rows, the same for every protocol |
| 13 | different task orders under non-IID | no (d07) |
| 14 | per-method partitions | no (Table I, d60) |
| 15–16 | wrong-α manifest or cache collision | no: directory names encode α, and the three protocols have distinct `train_assign` hashes (d30) |
| 17 | normalisation over the wrong axis | no: `dirichlet` returns simplex vectors over clients |
| 18 | label skew confused with quantity skew | reported separately (§8) |
| 19 | method seed changes the data | no: the partition depends only on (protocol, seed) |
| 20 | empty local class treated as unavailable globally | no: the class stays in C_new^t and in evaluation (d31) |

## 7. Statistical verification

Symmetric Dirichlet with K = 20:
- E p_k = 1/K;
- Var p_k = (K−1)/(K²(Kα+1));
- Cov(p_i, p_j) = −1/(K²(Kα+1));
- E H = (α+1)/(Kα+1). That gives 0.136364 for α = 0.5 and 0.366667 for α = 0.1. Balanced allocation gives exactly
  0.05.

**Method.**
- **Draws.** 20,000 sequential draws of the generator's own call, from a fresh stream.
- **Standard errors** come from the per-draw spread of each pooled statistic.
- **One check, not three.** Under Σp = 1 the pooled variance, the off-diagonal covariance and H are affine in one
  another (H = K·v̄ + 1/K), so their three z-scores are equal and count as **one** moment check.
- **Pooled mean.** It is identically 1/K; per-component means are checked against their marginal SE instead.
- **Effective procedure.** Largest-remainder rounding moves each share by less than 1/N_c, so |H_eff − H| < 2/N_c.
  The test is |mean H_eff − E H| ≤ 2/N_c + 4 SE.
- **E[1/H] vs 1/E[H].** Both are reported. They are never substituted for each other: E[1/H] ≥ 1/E[H] by Jensen,
  e.g. 7.82 vs 7.33 at α = 0.5.

## 8. Partition statistics and audit tables

Definitions follow §11 of the audit specification:
- **Empty clients** are excluded from local label distributions (undefined, not uniform) and kept in the size
  statistics.
- **JS** uses natural logs with 0 log 0 = 0 and no smoothing.
- **Entropy** is normalized by log|C_new^t|.
- **Size CV** is the population CV.
- **K_eff,c** = 1/H_c is computed directly from the realized partitions.

**Interpretation.**
- **Label skew** (TV, JS, entropy) ordering is IID < Dir 0.5 < Dir 0.1 on every dataset and seed.
- **Quantity skew** is much larger on CIFAR-10 (size CV 1.77 at Dir 0.1), because a task has only 2 classes. A
  client's task size is then the sum of two concentrated draws. On the 20-class tasks it is 0.55.
- **Effective clients per class:** ≈ 20 for IID, ≈ 7.8 for Dir 0.5, ≈ 3.1 for Dir 0.1. This is consistent with
  E[1/H] for unconditioned Dirichlet partitions.
- **Per-seed spread.** The CIFAR-10 Dir 0.5 seeds vary (mean K_eff,c 6.2–8.1), as expected with 10 classes. The
  100-seed sweep below characterizes the distribution.

### Table A — Global task schedule (seed 0; seeds 1, 2 in table_A_task_schedule.csv)

| Dataset | Task | Global classes | Seen classes | Training samples |
|---|---|---|---|---|
| cifar10 | 1 | 4 (deer) 6 (frog) | 2 | 9000 |
| cifar10 | 2 | 2 (bird) 7 (horse) | 4 | 9000 |
| cifar10 | 3 | 3 (cat) 5 (dog) | 6 | 9000 |
| cifar10 | 4 | 9 (truck) 0 (airplane) | 8 | 9000 |
| cifar10 | 5 | 8 (ship) 1 (automobile) | 10 | 9000 |
| cifar100 | 1 | 82 36 20 5 93 16 94 52 72 90 83 13 81 37 11 10 75 8 27 9 | 20 | 9000 |
| cifar100 | 2 | 97 23 22 19 50 98 85 44 71 4 25 70 34 39 64 57 65 42 66 15 | 40 | 9000 |
| cifar100 | 3 | 30 2 35 86 43 17 74 28 87 18 80 3 1 55 53 24 68 21 47 0 | 60 | 9000 |
| cifar100 | 4 | 60 6 62 67 45 84 26 51 49 91 92 99 40 61 12 32 96 46 58 14 | 80 | 9000 |
| cifar100 | 5 | 73 38 88 31 89 48 77 76 7 63 69 78 59 54 29 41 56 33 79 95 | 100 | 9000 |
| imagenet100_64 | 1 | 82 36 20 5 93 16 94 52 72 90 83 13 81 37 11 10 75 8 27 9 | 20 | 16340 |
| imagenet100_64 | 2 | 97 23 22 19 50 98 85 44 71 4 25 70 34 39 64 57 65 42 66 15 | 40 | 16340 |
| imagenet100_64 | 3 | 30 2 35 86 43 17 74 28 87 18 80 3 1 55 53 24 68 21 47 0 | 60 | 16340 |
| imagenet100_64 | 4 | 60 6 62 67 45 84 26 51 49 91 92 99 40 61 12 32 96 46 58 14 | 80 | 16340 |
| imagenet100_64 | 5 | 73 38 88 31 89 48 77 76 7 63 69 78 59 54 29 41 56 33 79 95 | 100 | 16340 |

### Table B — Client-class allocation, CIFAR-10, seed 0 (all 20 clients; columns grouped by task)

**iid** (task t columns = its two classes, then per-task totals)

| Client | T1:deer | T1:frog | T2:bird | T2:horse | T3:cat | T3:dog | T4:truck | T4:airplane | T5:ship | T5:automobile | Total T1 | Total T2 | Total T3 | Total T4 | Total T5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 1 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 2 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 3 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 4 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 5 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 6 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 7 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 8 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 9 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 10 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 11 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 12 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 13 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 14 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 15 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 16 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 17 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 18 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |
| 19 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 450 | 450 | 450 | 450 | 450 |

**dir05** (task t columns = its two classes, then per-task totals)

| Client | T1:deer | T1:frog | T2:bird | T2:horse | T3:cat | T3:dog | T4:truck | T4:airplane | T5:ship | T5:automobile | Total T1 | Total T2 | Total T3 | Total T4 | Total T5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 929 | 29 | 145 | 651 | 39 | 535 | 218 | 1195 | 1289 | 5 | 958 | 796 | 574 | 1413 | 1294 |
| 1 | 235 | 794 | 64 | 24 | 346 | 863 | 6 | 21 | 176 | 17 | 1029 | 88 | 1209 | 27 | 193 |
| 2 | 653 | 37 | 14 | 22 | 33 | 0 | 1 | 9 | 457 | 803 | 690 | 36 | 33 | 10 | 1260 |
| 3 | 37 | 1682 | 7 | 65 | 231 | 12 | 412 | 6 | 793 | 24 | 1719 | 72 | 243 | 418 | 817 |
| 4 | 88 | 793 | 2 | 244 | 66 | 83 | 7 | 66 | 0 | 248 | 881 | 246 | 149 | 73 | 248 |
| 5 | 107 | 241 | 86 | 82 | 951 | 25 | 405 | 886 | 1 | 57 | 348 | 168 | 976 | 1291 | 58 |
| 6 | 2 | 1 | 332 | 759 | 7 | 74 | 982 | 12 | 1 | 6 | 3 | 1091 | 81 | 994 | 7 |
| 7 | 155 | 10 | 3 | 165 | 53 | 123 | 95 | 384 | 27 | 517 | 165 | 168 | 176 | 479 | 544 |
| 8 | 22 | 124 | 262 | 125 | 134 | 1 | 31 | 63 | 56 | 7 | 146 | 387 | 135 | 94 | 63 |
| 9 | 14 | 35 | 319 | 0 | 1799 | 1466 | 259 | 4 | 1024 | 231 | 49 | 319 | 3265 | 263 | 1255 |
| 10 | 52 | 42 | 509 | 350 | 2 | 32 | 45 | 4 | 27 | 205 | 94 | 859 | 34 | 49 | 232 |
| 11 | 533 | 68 | 45 | 1 | 123 | 79 | 604 | 504 | 18 | 1009 | 601 | 46 | 202 | 1108 | 1027 |
| 12 | 243 | 11 | 95 | 1154 | 1 | 776 | 4 | 330 | 1 | 2 | 254 | 1249 | 777 | 334 | 3 |
| 13 | 5 | 119 | 40 | 34 | 418 | 123 | 115 | 5 | 73 | 5 | 124 | 74 | 541 | 120 | 78 |
| 14 | 35 | 9 | 586 | 390 | 14 | 1 | 115 | 62 | 143 | 406 | 44 | 976 | 15 | 177 | 549 |
| 15 | 44 | 134 | 1870 | 180 | 113 | 32 | 804 | 141 | 121 | 86 | 178 | 2050 | 145 | 945 | 207 |
| 16 | 11 | 36 | 1 | 146 | 5 | 3 | 40 | 124 | 191 | 68 | 47 | 147 | 8 | 164 | 259 |
| 17 | 699 | 210 | 62 | 62 | 42 | 38 | 20 | 2 | 10 | 418 | 909 | 124 | 80 | 22 | 428 |
| 18 | 179 | 115 | 0 | 28 | 123 | 36 | 137 | 14 | 73 | 313 | 294 | 28 | 159 | 151 | 386 |
| 19 | 457 | 10 | 58 | 18 | 0 | 198 | 200 | 668 | 19 | 73 | 467 | 76 | 198 | 868 | 92 |

**dir01** (task t columns = its two classes, then per-task totals)

| Client | T1:deer | T1:frog | T2:bird | T2:horse | T3:cat | T3:dog | T4:truck | T4:airplane | T5:ship | T5:automobile | Total T1 | Total T2 | Total T3 | Total T4 | Total T5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 527 | 0 | 10 | 1509 | 0 | 0 | 69 | 1885 | 2122 | 0 | 527 | 1519 | 0 | 1954 | 2122 |
| 1 | 6 | 786 | 0 | 0 | 0 | 1 | 0 | 0 | 37 | 0 | 792 | 0 | 1 | 0 | 37 |
| 2 | 782 | 0 | 0 | 0 | 15 | 0 | 0 | 0 | 883 | 1161 | 782 | 0 | 15 | 0 | 2044 |
| 3 | 38 | 2824 | 0 | 0 | 0 | 0 | 376 | 0 | 0 | 0 | 2862 | 0 | 0 | 376 | 0 |
| 4 | 0 | 785 | 0 | 83 | 3 | 0 | 0 | 0 | 0 | 90 | 785 | 83 | 3 | 0 | 90 |
| 5 | 0 | 54 | 1 | 1 | 0 | 0 | 361 | 1200 | 0 | 0 | 54 | 2 | 0 | 1561 | 0 |
| 6 | 0 | 0 | 143 | 2043 | 228 | 6 | 1617 | 0 | 0 | 0 | 0 | 2186 | 234 | 1617 | 0 |
| 7 | 11 | 0 | 0 | 15 | 0 | 0 | 2 | 185 | 0 | 571 | 11 | 15 | 0 | 187 | 571 |
| 8 | 0 | 4 | 76 | 4 | 0 | 0 | 0 | 0 | 1379 | 0 | 4 | 80 | 0 | 0 | 1379 |
| 9 | 146 | 0 | 130 | 0 | 0 | 108 | 116 | 0 | 0 | 72 | 146 | 130 | 108 | 116 | 72 |
| 10 | 0 | 0 | 356 | 1 | 626 | 0 | 0 | 0 | 0 | 48 | 0 | 357 | 626 | 0 | 48 |
| 11 | 0 | 0 | 0 | 295 | 0 | 378 | 762 | 385 | 0 | 1666 | 0 | 295 | 378 | 1147 | 1666 |
| 12 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 116 | 1 | 0 | 0 | 1 | 0 | 116 | 1 |
| 13 | 43 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 1 | 0 | 43 | 0 | 0 | 6 | 1 |
| 14 | 0 | 4 | 452 | 105 | 3599 | 837 | 6 | 0 | 18 | 343 | 4 | 557 | 4436 | 6 | 361 |
| 15 | 246 | 0 | 3331 | 413 | 29 | 0 | 1172 | 4 | 10 | 1 | 246 | 3744 | 29 | 1176 | 11 |
| 16 | 0 | 6 | 0 | 23 | 0 | 0 | 1 | 2 | 48 | 0 | 6 | 23 | 0 | 3 | 48 |
| 17 | 19 | 0 | 0 | 8 | 0 | 3169 | 0 | 0 | 0 | 368 | 19 | 8 | 3169 | 0 | 368 |
| 18 | 2682 | 34 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 179 | 2716 | 0 | 1 | 0 | 180 |
| 19 | 0 | 3 | 0 | 0 | 0 | 0 | 12 | 723 | 0 | 1 | 3 | 0 | 0 | 735 | 1 |

### Table C — Partition integrity (every training sample through the real reader; sample id = (class, row))

| Dataset | Protocol | Seeds | Expected / seed | Assigned / seed | Duplicates | Missing | Unexpected | Reader mismatches |
|---|---|---|---|---|---|---|---|---|
| cifar10 | iid | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| cifar10 | dir05 | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| cifar10 | dir01 | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| cifar100 | iid | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| cifar100 | dir05 | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| cifar100 | dir01 | 0,1,2 | 45000 | 45000 | 0 | 0 | 0 | 0 |
| imagenet100_64 | iid | 0,1,2 | 81700 | 81700 | 0 | 0 | 0 | 0 |
| imagenet100_64 | dir05 | 0,1,2 | 81700 | 81700 | 0 | 0 | 0 | 0 |
| imagenet100_64 | dir01 | 0,1,2 | 81700 | 81700 | 0 | 0 | 0 | 0 |

### Table D — Statistical heterogeneity (mean over tasks; mean ± sd over seeds 0, 1, 2)

| Dataset | Protocol | Mean TV | Weighted TV | Mean JS (nats) | Mean norm. entropy | Size CV | Mean H_c | Mean K_eff,c |
|---|---|---|---|---|---|---|---|---|
| cifar10 | iid | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.050 ± 0.000 | 20.000 ± 0.000 |
| cifar10 | dir05 | 0.323 ± 0.010 | 0.313 ± 0.018 | 0.092 ± 0.006 | 0.542 ± 0.028 | 0.973 ± 0.154 | 0.147 ± 0.022 | 7.366 ± 1.009 |
| cifar10 | dir01 | 0.448 ± 0.014 | 0.430 ± 0.008 | 0.177 ± 0.009 | 0.168 ± 0.041 | 1.766 ± 0.143 | 0.372 ± 0.040 | 3.017 ± 0.263 |
| cifar100 | iid | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.022 ± 0.000 | 0.050 ± 0.000 | 19.990 ± 0.000 |
| cifar100 | dir05 | 0.459 ± 0.004 | 0.459 ± 0.005 | 0.165 ± 0.003 | 0.786 ± 0.004 | 0.307 ± 0.014 | 0.137 ± 0.002 | 7.731 ± 0.107 |
| cifar100 | dir01 | 0.721 ± 0.003 | 0.713 ± 0.003 | 0.370 ± 0.002 | 0.483 ± 0.005 | 0.576 ± 0.022 | 0.371 ± 0.008 | 3.066 ± 0.073 |
| imagenet100_64 | iid | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.009 ± 0.000 | 0.050 ± 0.000 | 19.998 ± 0.000 |
| imagenet100_64 | dir05 | 0.463 ± 0.001 | 0.461 ± 0.002 | 0.165 ± 0.001 | 0.783 ± 0.001 | 0.283 ± 0.037 | 0.138 ± 0.002 | 7.784 ± 0.049 |
| imagenet100_64 | dir01 | 0.723 ± 0.008 | 0.716 ± 0.010 | 0.371 ± 0.006 | 0.480 ± 0.012 | 0.536 ± 0.033 | 0.368 ± 0.010 | 3.172 ± 0.086 |

### Table E — Client availability (seed 0 per task; all seeds in table_E_client_availability.csv)

| Dataset | Protocol | Task | Min | Max | Median | CV | Empty clients | Single-class clients |
|---|---|---|---|---|---|---|---|---|
| cifar10 | iid | 1 | 450 | 450 | 450 | 0.000 | 0 | 0 |
| cifar10 | iid | 2 | 450 | 450 | 450 | 0.000 | 0 | 0 |
| cifar10 | iid | 3 | 450 | 450 | 450 | 0.000 | 0 | 0 |
| cifar10 | iid | 4 | 450 | 450 | 450 | 0.000 | 0 | 0 |
| cifar10 | iid | 5 | 450 | 450 | 450 | 0.000 | 0 | 0 |
| cifar10 | dir05 | 1 | 3 | 1719 | 274 | 0.984 | 0 | 0 |
| cifar10 | dir05 | 2 | 28 | 2050 | 168 | 1.182 | 0 | 2 |
| cifar10 | dir05 | 3 | 8 | 3265 | 168 | 1.612 | 0 | 2 |
| cifar10 | dir05 | 4 | 10 | 1413 | 220 | 1.015 | 0 | 0 |
| cifar10 | dir05 | 5 | 3 | 1294 | 254 | 0.959 | 0 | 1 |
| cifar10 | dir01 | 1 | 0 | 2862 | 31 | 1.842 | 4 | 13 |
| cifar10 | dir01 | 2 | 0 | 3744 | 19 | 2.085 | 6 | 7 |
| cifar10 | dir01 | 3 | 0 | 4436 | 1 | 2.547 | 9 | 9 |
| cifar10 | dir01 | 4 | 0 | 1954 | 61 | 1.428 | 7 | 6 |
| cifar10 | dir01 | 5 | 0 | 2122 | 60 | 1.568 | 3 | 13 |
| cifar100 | iid | 1 | 440 | 460 | 450 | 0.022 | 0 | 0 |
| cifar100 | iid | 2 | 440 | 460 | 450 | 0.022 | 0 | 0 |
| cifar100 | iid | 3 | 440 | 460 | 450 | 0.022 | 0 | 0 |
| cifar100 | iid | 4 | 440 | 460 | 450 | 0.022 | 0 | 0 |
| cifar100 | iid | 5 | 440 | 460 | 450 | 0.022 | 0 | 0 |
| cifar100 | dir05 | 1 | 255 | 653 | 424 | 0.277 | 0 | 0 |
| cifar100 | dir05 | 2 | 278 | 756 | 424 | 0.271 | 0 | 0 |
| cifar100 | dir05 | 3 | 165 | 726 | 442 | 0.374 | 0 | 0 |
| cifar100 | dir05 | 4 | 216 | 753 | 474 | 0.308 | 0 | 0 |
| cifar100 | dir05 | 5 | 232 | 843 | 390 | 0.388 | 0 | 0 |
| cifar100 | dir01 | 1 | 72 | 818 | 412 | 0.502 | 0 | 0 |
| cifar100 | dir01 | 2 | 106 | 854 | 520 | 0.573 | 0 | 0 |
| cifar100 | dir01 | 3 | 21 | 1026 | 393 | 0.645 | 0 | 0 |
| cifar100 | dir01 | 4 | 49 | 923 | 372 | 0.582 | 0 | 0 |
| cifar100 | dir01 | 5 | 64 | 1372 | 368 | 0.629 | 0 | 0 |
| imagenet100_64 | iid | 1 | 800 | 820 | 820 | 0.009 | 0 | 0 |
| imagenet100_64 | iid | 2 | 800 | 820 | 820 | 0.009 | 0 | 0 |
| imagenet100_64 | iid | 3 | 800 | 820 | 820 | 0.009 | 0 | 0 |
| imagenet100_64 | iid | 4 | 800 | 820 | 820 | 0.009 | 0 | 0 |
| imagenet100_64 | iid | 5 | 800 | 820 | 820 | 0.009 | 0 | 0 |
| imagenet100_64 | dir05 | 1 | 441 | 1309 | 878 | 0.246 | 0 | 0 |
| imagenet100_64 | dir05 | 2 | 284 | 1707 | 790 | 0.358 | 0 | 0 |
| imagenet100_64 | dir05 | 3 | 228 | 1647 | 775 | 0.402 | 0 | 0 |
| imagenet100_64 | dir05 | 4 | 356 | 1499 | 763 | 0.295 | 0 | 0 |
| imagenet100_64 | dir05 | 5 | 390 | 1396 | 796 | 0.302 | 0 | 0 |
| imagenet100_64 | dir01 | 1 | 284 | 1795 | 754 | 0.486 | 0 | 0 |
| imagenet100_64 | dir01 | 2 | 73 | 2146 | 796 | 0.594 | 0 | 0 |
| imagenet100_64 | dir01 | 3 | 316 | 2964 | 670 | 0.696 | 0 | 0 |
| imagenet100_64 | dir01 | 4 | 87 | 1526 | 853 | 0.520 | 0 | 0 |
| imagenet100_64 | dir01 | 5 | 86 | 1847 | 795 | 0.570 | 0 | 0 |

Totals over seeds 0, 1, 2 (100 client-tasks per seed):

| Dataset | Protocol | Min client-task | Max client-task | Empty client-tasks | Single-class client-tasks |
|---|---|---|---|---|---|
| cifar10 | iid | 450 | 450 | 0 | 0 |
| cifar10 | dir05 | 2 | 3265 | 0 | 26 |
| cifar10 | dir01 | 0 | 4436 | 66 | 144 |
| cifar100 | iid | 440 | 460 | 0 | 0 |
| cifar100 | dir05 | 165 | 930 | 0 | 0 |
| cifar100 | dir01 | 21 | 1372 | 0 | 0 |
| imagenet100_64 | iid | 800 | 820 | 0 | 0 |
| imagenet100_64 | dir05 | 228 | 1707 | 0 | 0 |
| imagenet100_64 | dir01 | 73 | 2964 | 0 | 0 |

### Table F — Class availability, CIFAR-10, seed 0 (CIFAR-100 / ImageNet-100 and seeds 1, 2 in table_F_class_availability.csv)

| Protocol | Class | Total | Clients with samples | Eligible stewards (m_min=1) | K_eff,c |
|---|---|---|---|---|---|
| iid | 0 (airplane) | 4500 | 20 | 20 | 20.00 |
| iid | 1 (automobile) | 4500 | 20 | 20 | 20.00 |
| iid | 2 (bird) | 4500 | 20 | 20 | 20.00 |
| iid | 3 (cat) | 4500 | 20 | 20 | 20.00 |
| iid | 4 (deer) | 4500 | 20 | 20 | 20.00 |
| iid | 5 (dog) | 4500 | 20 | 20 | 20.00 |
| iid | 6 (frog) | 4500 | 20 | 20 | 20.00 |
| iid | 7 (horse) | 4500 | 20 | 20 | 20.00 |
| iid | 8 (ship) | 4500 | 20 | 20 | 20.00 |
| iid | 9 (truck) | 4500 | 20 | 20 | 20.00 |
| dir05 | 0 (airplane) | 4500 | 20 | 20 | 6.29 |
| dir05 | 1 (automobile) | 4500 | 20 | 20 | 7.95 |
| dir05 | 2 (bird) | 4500 | 19 | 19 | 4.57 |
| dir05 | 3 (cat) | 4500 | 19 | 19 | 4.44 |
| dir05 | 4 (deer) | 4500 | 20 | 20 | 8.20 |
| dir05 | 5 (dog) | 4500 | 19 | 19 | 5.22 |
| dir05 | 6 (frog) | 4500 | 20 | 20 | 4.75 |
| dir05 | 7 (horse) | 4500 | 19 | 19 | 7.28 |
| dir05 | 8 (ship) | 4500 | 19 | 19 | 5.52 |
| dir05 | 9 (truck) | 4500 | 20 | 20 | 8.03 |
| dir01 | 0 (airplane) | 4500 | 8 | 8 | 3.55 |
| dir01 | 1 (automobile) | 4500 | 11 | 11 | 4.26 |
| dir01 | 2 (bird) | 4500 | 9 | 9 | 1.77 |
| dir01 | 3 (cat) | 4500 | 6 | 6 | 1.51 |
| dir01 | 4 (deer) | 4500 | 10 | 10 | 2.48 |
| dir01 | 5 (dog) | 4500 | 7 | 7 | 1.86 |
| dir01 | 6 (frog) | 4500 | 9 | 9 | 2.20 |
| dir01 | 7 (horse) | 4500 | 12 | 12 | 3.01 |
| dir01 | 8 (ship) | 4500 | 10 | 10 | 2.82 |
| dir01 | 9 (truck) | 4500 | 12 | 12 | 4.17 |

Summary over all classes and seeds 0, 1, 2:

| Dataset | Protocol | Min clients with samples | Mean clients with samples | Min K_eff,c | Mean K_eff,c |
|---|---|---|---|---|---|
| cifar10 | iid | 20 | 20.0 | 20.00 | 20.00 |
| cifar10 | dir05 | 16 | 19.1 | 4.22 | 7.37 |
| cifar10 | dir01 | 6 | 10.8 | 1.36 | 3.02 |
| cifar100 | iid | 20 | 20.0 | 19.99 | 19.99 |
| cifar100 | dir05 | 14 | 17.7 | 3.32 | 7.73 |
| cifar100 | dir01 | 4 | 9.0 | 1.12 | 3.07 |
| imagenet100_64 | iid | 20 | 20.0 | 20.00 | 20.00 |
| imagenet100_64 | dir05 | 13 | 18.3 | 2.74 | 7.78 |
| imagenet100_64 | dir01 | 5 | 9.6 | 1.08 | 3.17 |

### Table G — Dirichlet sampler verification (K = 20; n = 20,000 sequential draws of the generator's own call)

| Alpha | Theoretical mean | Empirical mean | Theoretical variance | Empirical variance | Theoretical covariance | Empirical covariance | Theoretical concentration | Empirical concentration |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.0500 | 0.0500 (max component dev 9.75e-04, max z 2.10) | 0.004318 | 0.004335 ± 0.000014 (z 1.24) | -0.0002273 | -0.0002282 ± 0.0000007 | 0.136364 | 0.136706 ± 0.000276 (z 1.24) |
| 0.1 | 0.0500 | 0.0500 (max component dev 2.59e-03, max z 2.91) | 0.015833 | 0.015742 ± 0.000053 (z -1.71) | -0.0008333 | -0.0008285 ± 0.0000028 | 0.366667 | 0.364840 ± 0.001070 (z -1.71) |

Effective procedure (make_fcl_protocol.build, largest-remainder rounding; 4,000 classes each):

| Alpha | N_c | Mean H (± SE) | Raw theory | Rounding bound 2/N | Within bound + 4 SE | Conserved | Identical class allocations | E[1/H] | 1/E[H] |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 4500 | 0.13646 ± 0.00061 | 0.13636 | 0.00044 | True | True | 0 | 7.820 | 7.328 |
| 0.5 | 817 | 0.13631 ± 0.00062 | 0.13636 | 0.00245 | True | True | 0 | 7.845 | 7.336 |
| 0.5 | 450 | 0.13630 ± 0.00061 | 0.13636 | 0.00444 | True | True | 0 | 7.825 | 7.337 |
| 0.1 | 4500 | 0.36755 ± 0.00240 | 0.36667 | 0.00044 | True | True | 0 | 3.157 | 2.721 |
| 0.1 | 817 | 0.36561 ± 0.00243 | 0.36667 | 0.00245 | True | True | 0 | 3.180 | 2.735 |
| 0.1 | 450 | 0.36572 ± 0.00239 | 0.36667 | 0.00444 | True | True | 0 | 3.169 | 2.734 |

Realised partitions, 100 isolated seeds (1000-1099, metadata only):

| Dataset / protocol | Mean H_c ± SE | Theory (raw) | Mean K_eff,c | Mean TV | Mean size CV |
|---|---|---|---|---|---|
| cifar10_iid | 0.0500 ± 0.0000 | 0.0500 | 20.00 | 0.000 | 0.000 |
| cifar10_dir05 | 0.1351 ± 0.0012 | 0.1364 | 7.87 | 0.315 | 0.907 |
| cifar10_dir01 | 0.3721 ± 0.0049 | 0.3667 | 3.12 | 0.443 | 1.757 |
| cifar100_iid | 0.0500 ± 0.0000 | 0.0500 | 19.99 | 0.000 | 0.022 |
| cifar100_dir05 | 0.1370 ± 0.0004 | 0.1364 | 7.79 | 0.461 | 0.293 |
| cifar100_dir01 | 0.3672 ± 0.0015 | 0.3667 | 3.17 | 0.721 | 0.554 |
| imagenet100_64_iid | 0.0500 ± 0.0000 | 0.0500 | 20.00 | 0.000 | 0.009 |
| imagenet100_64_dir05 | 0.1363 ± 0.0004 | 0.1364 | 7.83 | 0.460 | 0.288 |
| imagenet100_64_dir01 | 0.3657 ± 0.0015 | 0.3667 | 3.17 | 0.719 | 0.560 |

### Table H — Split integrity (per class; source = official split)

| Dataset | Training | Calibration | Test | Sample-id overlap | Exact pixel-duplicate groups | …of which across splits | File hash mismatches |
|---|---|---|---|---|---|---|---|
| cifar10 | 4500 (rows 0-4499, source train) | 500 (rows 4500-4999, source train) | 1000 (rows 5000-5999, source test/val) | 0 (row ranges) | 0 | 0 | none |
| cifar100 | 450 (rows 0-449, source train) | 50 (rows 450-499, source train) | 100 (rows 500-599, source test/val) | 0 (row ranges) | 26 | 14 | none |
| imagenet100_64 | 817 (rows 0-816, source train) | 91 (rows 817-907, source train) | 50 (rows 908-957, source test/val) | 0 (row ranges) | 15 | 3 | none |

### Table I — Method consistency (one row per dataset × protocol × seed; every method listed shares it)

| Dataset | Protocol | Seed | Methods (configs) | Class-order sha256[:16] | Train-assign sha256[:16] | Class-order seed / partition seed | All match regenerated |
|---|---|---|---|---|---|---|---|
| cifar10 | iid | 0 | 23 | 0f1a8c35ac6b0506 | 6289c141d27f70e6 | 0 (stream 0) / 0 (stream 2) | True |
| cifar10 | iid | 1 | 23 | 9a22612c312c36ae | dfa888976183fb7f | 1 (stream 0) / 1 (stream 2) | True |
| cifar10 | iid | 2 | 23 | b280cf37204b5160 | d85707c567fc08bb | 2 (stream 0) / 2 (stream 2) | True |
| cifar10 | dir05 | 0 | 23 | 0f1a8c35ac6b0506 | ad2e601faae42b4e | 0 (stream 0) / 0 (stream 2) | True |
| cifar10 | dir05 | 1 | 23 | 9a22612c312c36ae | 63e39ecf649ca0d5 | 1 (stream 0) / 1 (stream 2) | True |
| cifar10 | dir05 | 2 | 23 | b280cf37204b5160 | a8ed0ecd77cd6d53 | 2 (stream 0) / 2 (stream 2) | True |
| cifar10 | dir01 | 0 | 23 | 0f1a8c35ac6b0506 | 37a4533a804a068f | 0 (stream 0) / 0 (stream 2) | True |
| cifar10 | dir01 | 1 | 23 | 9a22612c312c36ae | 3ce740f1ea21246b | 1 (stream 0) / 1 (stream 2) | True |
| cifar10 | dir01 | 2 | 23 | b280cf37204b5160 | d66c1fc48f5b2f01 | 2 (stream 0) / 2 (stream 2) | True |
| cifar100 | iid | 0 | 23 | 7c388d2be5e1ad3f | ad60b42619500f04 | 0 (stream 0) / 0 (stream 2) | True |
| cifar100 | iid | 1 | 23 | a0df1fa5a49719ea | ba415225c655b7ca | 1 (stream 0) / 1 (stream 2) | True |
| cifar100 | iid | 2 | 23 | 4c8cc7e0f324f7ad | df254d7e8d115b1f | 2 (stream 0) / 2 (stream 2) | True |
| cifar100 | dir05 | 0 | 23 | 7c388d2be5e1ad3f | b54647a89afdc99b | 0 (stream 0) / 0 (stream 2) | True |
| cifar100 | dir05 | 1 | 23 | a0df1fa5a49719ea | 5a748cd8da31d6e6 | 1 (stream 0) / 1 (stream 2) | True |
| cifar100 | dir05 | 2 | 23 | 4c8cc7e0f324f7ad | 7cdcca99a7efdb05 | 2 (stream 0) / 2 (stream 2) | True |
| cifar100 | dir01 | 0 | 23 | 7c388d2be5e1ad3f | edc1d1482433adc5 | 0 (stream 0) / 0 (stream 2) | True |
| cifar100 | dir01 | 1 | 23 | a0df1fa5a49719ea | 209304279c6e91b6 | 1 (stream 0) / 1 (stream 2) | True |
| cifar100 | dir01 | 2 | 23 | 4c8cc7e0f324f7ad | 4d83e5853aa8c3fc | 2 (stream 0) / 2 (stream 2) | True |
| imagenet100_64 | iid | 0 | 23 | 7c388d2be5e1ad3f | 154985e171197edc | 0 (stream 0) / 0 (stream 2) | True |
| imagenet100_64 | iid | 1 | 23 | a0df1fa5a49719ea | 43b392f1554e5c7b | 1 (stream 0) / 1 (stream 2) | True |
| imagenet100_64 | iid | 2 | 23 | 4c8cc7e0f324f7ad | 6288ff22f518770f | 2 (stream 0) / 2 (stream 2) | True |
| imagenet100_64 | dir05 | 0 | 23 | 7c388d2be5e1ad3f | f601a82a98757ed8 | 0 (stream 0) / 0 (stream 2) | True |
| imagenet100_64 | dir05 | 1 | 23 | a0df1fa5a49719ea | 2aecb4083ec21628 | 1 (stream 0) / 1 (stream 2) | True |
| imagenet100_64 | dir05 | 2 | 23 | 4c8cc7e0f324f7ad | 0bcc05cde5800b90 | 2 (stream 0) / 2 (stream 2) | True |
| imagenet100_64 | dir01 | 0 | 23 | 7c388d2be5e1ad3f | 8b277eb2c24d3ab7 | 0 (stream 0) / 0 (stream 2) | True |
| imagenet100_64 | dir01 | 1 | 23 | a0df1fa5a49719ea | 9d923aad48605d87 | 1 (stream 0) / 1 (stream 2) | True |
| imagenet100_64 | dir01 | 2 | 23 | 4c8cc7e0f324f7ad | b0c2f5a61aab8866 | 2 (stream 0) / 2 (stream 2) | True |

### Table J — Memory feasibility concerns (metadata-derived potential eligibility; seeds 0, 1, 2)

*First-boundary potential eligibility only* (n_k,c ≥ m_min = 1, q = 2). This is not a capacity check: accumulated classes, caps and eviction are excluded (§12).

| Dataset | Protocol | Class-boundary pairs | Min potential eligible clients | Pairs below q = 2 | Pairs with K_eff,c < 2 (one dominant holder) |
|---|---|---|---|---|---|
| cifar10 | iid | 24 | 20 | 0 | 0 |
| cifar10 | dir05 | 24 | 16 | 0 | 0 |
| cifar10 | dir01 | 24 | 6 | 0 | 4 |
| cifar100 | iid | 240 | 20 | 0 | 0 |
| cifar100 | dir05 | 240 | 14 | 0 | 0 |
| cifar100 | dir01 | 240 | 4 | 0 | 46 |
| imagenet100_64 | iid | 240 | 20 | 0 | 0 |
| imagenet100_64 | dir05 | 240 | 14 | 0 | 0 |
| imagenet100_64 | dir01 | 240 | 5 | 0 | 37 |

CIFAR-10 Dir 0.1 pairs with a dominant holder:

| Seed | Boundary after task | Class | Potential eligible | K_eff,c |
|---|---|---|---|---|
| 0 | 2 | 2 (bird) | 9 | 1.77 |
| 0 | 3 | 3 (cat) | 6 | 1.51 |
| 0 | 3 | 5 (dog) | 7 | 1.86 |
| 1 | 4 | 9 (truck) | 13 | 1.8 |

### Manifest checksums

| Dataset | Protocol | Seed | Protocol dir | sha256 class_order | sha256 train_assign | sha256 protocol.json |
|---|---|---|---|---|---|---|
| cifar10 | iid | 0 | cifar10_T5_K20_shared_iid_n4500_seed0 | 0f1a8c35ac6b0506f45cf4dcb8c2573bf6bb798d255cef7cd5bd88d1620ad330 | 6289c141d27f70e6e57b7583668f191775a5e87097dcb0191ffdaf1f55b30320 | 6b9fe5870155e0c7909fa3e9a5569ba4bf69486070a01a9db952dfe656d0fd7b |
| cifar10 | iid | 1 | cifar10_T5_K20_shared_iid_n4500_seed1 | 9a22612c312c36aeacd2f83530ea6b065c52e5decbdf4a61a4b0831938da7790 | dfa888976183fb7fae949c8c7d05a55d623924eb4f78bb9e5089e758d61afe40 | b95d55a7a530c7002e471a1f10bc95e3e86b4a38f6ac9bda9e0fc47e8cd78138 |
| cifar10 | iid | 2 | cifar10_T5_K20_shared_iid_n4500_seed2 | b280cf37204b51600299f3b863a4d79ecd85b7138c556cc2c5b6490582ae5e11 | d85707c567fc08bb4200daeff8a0794967a96882a12040e4aef651be37efd1f0 | 065be164b849ce32735eee8eeb24e97516201a1b8ab7489d95933dc666049e00 |
| cifar10 | dir05 | 0 | cifar10_T5_K20_shared_dir0.5_n4500_seed0 | 0f1a8c35ac6b0506f45cf4dcb8c2573bf6bb798d255cef7cd5bd88d1620ad330 | ad2e601faae42b4ef29aca241a9d68eb5bb2b0a9f08d5eea37aac75ad543542f | 08adf6fe2e6ac3f48c83232ce564dabc3f7f51f1bf7010f9dfb7cd8948b52f3e |
| cifar10 | dir05 | 1 | cifar10_T5_K20_shared_dir0.5_n4500_seed1 | 9a22612c312c36aeacd2f83530ea6b065c52e5decbdf4a61a4b0831938da7790 | 63e39ecf649ca0d577376ef465c5c36c502ec960d220946718520ffda67d4681 | 53d3b62130c608b03e272d5ce6831779af0dbab5d37b5132f80deec09698ffc1 |
| cifar10 | dir05 | 2 | cifar10_T5_K20_shared_dir0.5_n4500_seed2 | b280cf37204b51600299f3b863a4d79ecd85b7138c556cc2c5b6490582ae5e11 | a8ed0ecd77cd6d533fecc2f083b3a6083d79ceda648e6a6820ea3fab22950cec | fe8f5740be8b31f4fb7c9800c0f10b97c503b6eb99107acae17f83eb804ba55d |
| cifar10 | dir01 | 0 | cifar10_T5_K20_shared_dir0.1_n4500_seed0 | 0f1a8c35ac6b0506f45cf4dcb8c2573bf6bb798d255cef7cd5bd88d1620ad330 | 37a4533a804a068f5f531eaa9c36d30c76b2299217277f0cf5b539ce3dfcadaa | b22641b524d45f138d4f231daa94556e2b570a87fee6664e88dc8ea0c9acf3da |
| cifar10 | dir01 | 1 | cifar10_T5_K20_shared_dir0.1_n4500_seed1 | 9a22612c312c36aeacd2f83530ea6b065c52e5decbdf4a61a4b0831938da7790 | 3ce740f1ea21246b0bb41d3a1fdc36089ed84783ec262916309aac6d0f8ec277 | 5252f8a7b1f271c7709833c73f35fdb2996d4a096d920443d16ebe1e87e167c7 |
| cifar10 | dir01 | 2 | cifar10_T5_K20_shared_dir0.1_n4500_seed2 | b280cf37204b51600299f3b863a4d79ecd85b7138c556cc2c5b6490582ae5e11 | d66c1fc48f5b2f0195c5a1313197f8f26098c24e309334efbf2c06995e31e48e | 94d9c7189c4897fcee05061f27d2e5fce7a869dcb3089ef0906fd1aae1e69661 |
| cifar100 | iid | 0 | cifar100_T5_K20_shared_iid_n450_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | ad60b42619500f0404894b51e5f0ab4ce68d7e93e3aec15ad31e60f467c52f45 | 8e1b239323704a7ce10f4e539ea45177fc9367232ed0292fc0c0b03246dad42b |
| cifar100 | iid | 1 | cifar100_T5_K20_shared_iid_n450_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | ba415225c655b7ca77411a7c3baececd255c1fa322c76bd853ef306f1fca8139 | fedc381308a0e9a51b694aea1167742db8c92befae168130cd3ee4cece4dd783 |
| cifar100 | iid | 2 | cifar100_T5_K20_shared_iid_n450_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | df254d7e8d115b1f5a09857ee2fea1b39e2e025bac110553c7d5401e0a2f3511 | 9e4345b296ed98ee8df4d0cc86c77761949ca5583377f7ce61e280eed60fe90b |
| cifar100 | dir05 | 0 | cifar100_T5_K20_shared_dir0.5_n450_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | b54647a89afdc99b2bd521e156fd709e23216600d723ab31d9a13980e7067ed3 | bd451850227d2e850b2f808fa98d445f76c6e8c8028aece2cc62db5a75e23288 |
| cifar100 | dir05 | 1 | cifar100_T5_K20_shared_dir0.5_n450_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | 5a748cd8da31d6e66533b258da76f665483649537d17ede37cb80776d99ab365 | 889583ff350baf86c66f75e89ad4908ab9a19d22e8a01a9827ec8c59479ae041 |
| cifar100 | dir05 | 2 | cifar100_T5_K20_shared_dir0.5_n450_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | 7cdcca99a7efdb05f6321d17a97ae6c1ceceb0a83245677be913a7923b8c0aff | 9604ee8fe8f9381bb4e4e727a668e2c864e89c13e3704e62f28c51b94f29777e |
| cifar100 | dir01 | 0 | cifar100_T5_K20_shared_dir0.1_n450_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | edc1d1482433adc5ab271b40f618dca9fe82640069409bdf1cb3bf16d0a80e4a | b01538e76ff7acc970c26ba9279105ecd6dd61f58d35b5cf0aab46a88cf3afee |
| cifar100 | dir01 | 1 | cifar100_T5_K20_shared_dir0.1_n450_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | 209304279c6e91b6f178388c8810bb9d6c571d670fbff61fbf3d8026d0d7477f | b45c4402dc653fe082e3d5bb09f9d9537a7779e52cc2a29304b176f4e0c01289 |
| cifar100 | dir01 | 2 | cifar100_T5_K20_shared_dir0.1_n450_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | 4d83e5853aa8c3fcca0a2e909a0d42ee36724e6de7040e6a762f5b8b24d4e1ad | 7d1a2ad719874668d9b27faa1b3b8e7de8207ec7a61226f2e4cc460609f7ad85 |
| imagenet100_64 | iid | 0 | imagenet100_T5_K20_shared_iid_n817_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | 154985e171197edce9f22e961eefc174a1d808d632eef3b75c4689ce1a043ab0 | 075c261656c215e3907c6bce56491a6f033a80b82034accd709cd3b354508410 |
| imagenet100_64 | iid | 1 | imagenet100_T5_K20_shared_iid_n817_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | 43b392f1554e5c7b95c33d4061ac452d083006a80592dd9fd6c162c57a3bd465 | e8f7ff817cc9b15cb9f862b57bfd7853d65045c6486b327137faab4431ec418e |
| imagenet100_64 | iid | 2 | imagenet100_T5_K20_shared_iid_n817_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | 6288ff22f518770fb5662555ffc0f3783d35f203207d02ab8e7720d5213aa257 | ca99dcd70c9aff4d1767264345a327940b28f5421737a8d3cb798022ea836235 |
| imagenet100_64 | dir05 | 0 | imagenet100_T5_K20_shared_dir0.5_n817_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | f601a82a98757ed8882391503fe4fb11db1cb8402f62030c2f0fa0d6a36afb05 | 267da57df44e1b9452c40803786fa1b69e407165ac339a2a729c03acef3f58a4 |
| imagenet100_64 | dir05 | 1 | imagenet100_T5_K20_shared_dir0.5_n817_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | 2aecb4083ec21628a563cba68760e15888f94ae8216d9f0cd9111dc3ca64e303 | f2972e4e3cfc55212ca3f0f53c31c20d2a0ec84ef2140fff41c12adda6e39cba |
| imagenet100_64 | dir05 | 2 | imagenet100_T5_K20_shared_dir0.5_n817_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | 0bcc05cde5800b90e9d6746cd5189b2a0121a31a8d35b9555b4dd8434516bbe5 | bab7d1f2ee0a511a33243aedabc3e84ca8b6273736e0e637955dbc8481809885 |
| imagenet100_64 | dir01 | 0 | imagenet100_T5_K20_shared_dir0.1_n817_seed0 | 7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775 | 8b277eb2c24d3ab79ebe67b951a263b4db2ef1e319eba34a9c1825db0bcbb9e5 | b64ae5d73aa8bb29f4dd7b945f59d430fdb8733b476e7eac08320eb866a895c4 |
| imagenet100_64 | dir01 | 1 | imagenet100_T5_K20_shared_dir0.1_n817_seed1 | a0df1fa5a49719eae6e342f0496b5b3eda40c11db94e147865f463e553344485 | 9d923aad48605d87af36daa61e658af0db28a00e40f742f1d3b0e7c2a604d03c | d4d7cfd4e12cfa694e18e3019cd768b3aa4d28691da9d9c288232b93cc0b8a54 |
| imagenet100_64 | dir01 | 2 | imagenet100_T5_K20_shared_dir0.1_n817_seed2 | 4c8cc7e0f324f7adb94ce6a4a341e2b753e5f553cde18757d495c1c6f87f5e9f | b0c2f5a61aab88660e60a32aad8a5c85e5813780ef171204ab614e33999485c9 | 7cf72c0b0d14c4075644996a5ad163640a020ed63ae42cda7cabb54c384c19fa |

Dataset MANIFEST.json:

| Dataset | Version | MANIFEST.json sha256 | Matches configs/datasets | Image shape | Rows per class |
|---|---|---|---|---|---|
| cifar10 | CIFAR-10 python, official tarball (md5 c58f30108f718f92721af3b95e74349a) | 50d08593e9dc9164f47020f93a084011073c9e98c8b7834ed54f783224158482 | True | 3x32x32 | 6000 |
| cifar100 | CIFAR-100 python, official tarball (md5 eb9058c3a382ffc7106e4002c42a8d85) | 9919c45f5ab8fbbeaccaefd842ef292d3309902456aa90c7e576c71261db8152 | True | 3x32x32 | 600 |
| imagenet100_64 | huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64 @ f12246fedf1127d5b34bea760b61ef00e0f3d603 (parquet sha256-checked) | 3b7bde0ec4b3f21558bd5d4f3e497b821c1016eab4b55e7fc63a768704b61a34 | True | 3x64x64 | 958 |


## 9. Distribution figures (`docs/data_audit/feddms_v2/figures/`, seed 0)

The figures use consistent client order (0–19) and class order (global task order), and label the dataset,
protocol, α and seed.

| Figure | File |
|---|---|
| Client × class count heatmap (log scale, zeros in gray, shared scale per dataset) | `<ds>_heatmap_s0.png` |
| Per-task stacked class composition per client (CIFAR-10; 20-class tasks are shown by the heatmap) | `cifar10_task_composition_s0.png` |
| Client-task size distribution, empties shown | `<ds>_client_sizes_s0.png` |
| Effective clients and clients-with-samples per class | `<ds>_class_concentration_s0.png` |
| IID vs Dir 0.5 vs Dir 0.1 heterogeneity (seeds 0, 1, 2) | `<ds>_heterogeneity.png` |
| Global task schedule | `<ds>_task_schedule_s0.png` |

The underlying numbers are in `matrices/<ds>_<protocol>_s<seed>.csv` and `table_*.csv`.

## 10. Data integrity and split isolation

- **Integrity.** See Table C. The reader check compares the reader's pixel rows to the manifest rows with
  `array_equal`, class by class, and builds the (class, row) ownership map. It requires every training id exactly
  once.
- **Row ranges.** Rows of the training range only are served for training. Calibration rows are never served by the
  training or test reader (d13/d14).
- **Test shards.** The union of the client test shards is exactly the official test rows (checked by pixel
  multiset per task).
- **Pixel duplicates.** Exact pixel duplicates exist inside the official datasets: CIFAR-100 has 26 groups (14
  across splits, e.g. class 1 train row 153 = test row 595), ImageNet-100 has 15 (3 across splits), CIFAR-10 has
  none. They are distinct source records with identical pixels, not pipeline leakage. The official splits are kept;
  a duplicate-filtered evaluation is an optional sensitivity check.
- **Where each split is used.**
  - Calibration rows are used only by calibration diagnostics (`flcore/common/diagnostics.py`).
  - Test rows are used only by evaluation.
  - Memory candidates are the client's own training rows, checked against `train_assign` by `row_ids`.
  - Reconstruction reads only memory and current rows (d50).

## 11. Memory provenance, assigned-only replay, eviction

| Property | Evidence |
|---|---|
| Task 0: empty memory, no replay, no KD | `client_feddms_v2.py:158`; d35, test_27 |
| Assignment only at boundaries | `server_feddms_v2.py:295` is the only caller of `update_memory`; staging refuses any task other than the current one; d37 |
| Assigned-only replay | `memory.draw` draws only the retained (assigned) classes; d38 (old classes {0,1,2,3}, assigned {0} → replay labels {0}) |
| Capacity | `memory.check`/`verify`; test_01 |
| Provenance | candidates = own current rows (ids from `train_assign`, mismatch raises; d43) ∪ retained; test_04, test_06 |
| Irreversible eviction / no resurrection | `memory.py:92,101`; test_05, test_56 (state round trip) |
| No client-to-client or server raw transfer | no transfer path; simulator convention (one process, own-id reads) |

## 12. Non-IID stewardship feasibility

See Table J.
- **First boundary.** At the boundary closing task b, a class c ∈ C_new^b is eligible on client k iff
  n_k,c ≥ m_min = 1. The minimum number of potentially eligible clients over all seeds is 6 (CIFAR-10 Dir 0.1),
  4 (CIFAR-100 Dir 0.1) and 5 (ImageNet-100 Dir 0.1).
- **Redundancy.** No class has fewer than q = 2 potential stewards in any audited manifest.
- **Dominant holder.** Some classes have K_eff,c < 2: one client holds most rows, so other stewards hold few
  exemplars (4 class-boundary pairs on CIFAR-10 Dir 0.1, 46 on CIFAR-100, 37 on ImageNet-100).
- **Later boundaries.** A class that is already historical can only be held by clients that retained it, so its
  later eligibility is capped by the earlier assignment and eviction. That cannot be known before training, and
  Table J does not claim it.
- **Shortfalls.** `assignment.solve` minimizes coverage and redundancy slack lexicographically. It reports
  `uncoverable_classes` and `below_redundancy` and never fabricates availability (d44/d45).
- **Capacity.** Uniform-capacity cells need M ≥ eligible classes per client. At M = 50 this fails for the uniform
  cells on CIFAR-100 / ImageNet-100 (up to 80 classes at boundary 3); the v2 launcher refuses those cells.
  CIFAR-10 fits.

## 13. Replay exposure

- **Ratio.** 1:1: each current batch of size b gets b replay items (`client_feddms_v2.py:156`).
- **Order.** Items come from a seeded permutation of the whole buffer and repeat only after all have been drawn
  (`memory.py:156`).
- **Logging.** Per round the client logs `batches`, `steps`, `replay_draws`, `replay_repeats` and per-class
  occupancy (test_26). Occupancy and exposure are logged separately.
- **Empty or singleton batches.** A current batch of size < 2 skips the step before replay is drawn, so empty or
  one-row shards draw no replay (test_26b).
- **Matched budgets.** Uniform replay and FedDMS cells share epochs, batch size, optimizer and replay ratio. The
  number of optimizer steps follows from the client's own data size.
- **CUDA caveat.** An AMP overflow can skip a step on CUDA, so compare `steps` across paired cells.

## 14. Reconstruction data

- **Data sources.** Q_k,c is the retained memory for historical classes and D_k,c for current classes
  (`client_feddms_v2.py:147`).
- **Features.** The deterministic test transform, with the global encoder in eval mode and isolated RNG.
  Parameters and buffers are unchanged (test_43/44).
- **Counts.** N_c is the sum of the participating clients' actual row counts, from `stats()` (d50/d51, test_51).
- **Missing classes.** A class with no reconstruction data keeps its row (frozen) and stays in the prediction space
  (test_53).

## 15. Evaluation

- **Primary metric** (all methods, after fix P1): seen-masked argmax over C_seen^t on every seen task's official
  test rows, for the single global model. d55/d56 use a toy model where the unseen class has the largest logit:
  all-output accuracy 0.0, seen-masked 1.0.
- **Side effects.** Evaluation runs with isolated RNG, eval mode, and buffers asserted unchanged
  (test_global_eval_is_rng_and_bn_invariant).
- **Historical metric.** The all-output accuracy is still logged.
- **v2.** v2 logs `task_acc_seen` with the same rule (`diagnostics.py:30`).
- **Resume.** There is no mid-run resume. A failed run restarts from task 0 with the same seeds, and completed runs
  are never overwritten (test_77). GPU-level determinism of a restart is **not verified**: that would need a
  training run.

## 16. Manifest checksums and method consistency

See Table I and the checksum table:
- **Same manifest everywhere.** All 23 materialized method configs and the resolved v2 cells use one manifest per
  (dataset, protocol, seed) (d60).
- **Startup check.** Both array hashes are recomputed at startup (`protocol.py:57,59`); a tampered `train_assign`
  is refused (d61).
- **Missing manifests.** 24 of the 27 manifests (all except CIFAR-10 seed 0) did not exist on disk. They were
  generated with `--write-missing`, which never overwrites and writes only when the regenerated hashes equal the
  pins. They are byte-identical to the pinned protocols.

## 17. Problems found and corrections

| # | Original behaviour | Root cause | Violation | Results affected? | Fix | Test |
|---|---|---|---|---|---|---|
| P1 | shared `GlobalEvaluator` argmax over all C outputs | metric predates the strict protocol | §24: unseen classes in the prediction space; §25: unequal metrics across methods | stored numbers are unchanged; earlier runs have no seen-masked matrix (recomputing needs checkpoints) | additive `_accuracies` (same forward pass), `acc_seen_masked`, `*_seen_masked.csv`, summary keys | d55/56, test_global_eval_* (4 passed), mutation `eval_unmasked` caught |
| P2 | `DataLoader(shuffle=True)` on a 0-row shard raises | `RandomSampler` rejects 0 samples | §13: empty client-tasks must not crash | any comparison method on CIFAR-10 Dir 0.1 would have failed at its first empty client-task; v2 already guarded it | `shuffle=len(data) > 0` in `clientbase.load_train_data` and `clientGenReplay._loader`; v2 duplicate removed | d32b, test_26b, legacy hookup FedLwF (bit-identical) |
| P3 | launcher checked `MANIFEST.json` only | per-file digests never compared at launch | §26: dataset checksum | none (all files verified now) | `check_data` compares every class file to its `MANIFEST.json` digest | d61b |
| A1 | audit could exit 0 with missing evidence (Codex) | exit status covered pins and reader only | — (audit tool) | — | `failures()` fail-closed over every required check; both on-disk arrays hashed | probe: missing protocol / dataset → failed |

**Not fixed: needs your decision.** The cross-method (v1) launcher (`feddms_launch.resolve`) opens
`configs/feddms_v1/*.yaml`, which your commit `a9eda65` deleted (`FileNotFoundError` for every dataset). The v2
screening does not use it: v2 builds on the materialized `configs/experiments` A01 config. External baseline runs
through `run.sh --method B..` are blocked until those configs are restored, or the resolver reads
`configs/experiments`.

## 18. Tests

Run: `CUDA_VISIBLE_DEVICES="" python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2_data.py tests/test_feddms_v2.py`

Tolerances:
- exact integer equality for partitions and ids;
- 1e-12 for simplex sums;
- 1e-5 for the normalization check (float32);
- |z| < 5 Monte-Carlo SEs for moments (the max over 20 component means uses the same marginal bound; there is no
  joint calibration);
- 2/N + 4 SE for effective moments.

| Spec # | Test |
|---|---|
| 1–7 | d01, d02, d03_d04, d05, d06, d07 |
| 8–14 | d08_to_d12 (×3 protocols, through the real reader), d13_d14 |
| 15–20 | d15, d16_d17 (×3 sizes), d18, d19, d20 |
| 21–34 | d21_d22_d26_d27, d21 (config path), d23, d24_d25, d28, d29, d30, d31_d32, d32b, d33_d34 |
| 35–46 | d35, test_27 (36), d37, d38, test_01 (39), test_04/06 (40), test_05 (41), test_05/56 (42), d43, d44_d45, test_26/26b (46) |
| 47–52 | d47_d48, d49, d50_d51, test_44 (52) |
| 53–62 | test_32 (53), d54, d55_d56, test_42 (57), test_77 (58: launcher-level; no mid-run resume), d59, test_20/72 (59), d60, d61, d61b, test_76 (62) |

**Mutation checks** (`$CLAUDE_JOB_DIR/tmp/mut/mutate.py`, test-time monkeypatches). Each injected bug failed at
least one data test:

| Injected bug | Tests failed |
|---|---|
| IID replication | 6 |
| Dirichlet vector reused | 3 |
| α ignored | 3 |
| reader ignores `train_assign` | 5 |
| unmasked evaluation | 1 |
| client-specific order | 6 |

## 19. Independent Codex review

- **Tool.** The `codex-cc-plugin` plugin cannot start on this machine (Node v12.22.9; it needs a newer Node). The same
  Codex model was run directly: `codex exec -s read-only` (codex-cli 0.177.3).
- **Prompt and output.** `$CLAUDE_JOB_DIR/tmp/codex/d1_prompt.md`; the output is reproduced verbatim in the appendix.
- **What Codex checked independently:**
  - all 27 on-disk protocols, regenerated;
  - 621 materialized configs and 837 v2 cell resolutions;
  - the three `MANIFEST.json` pins;
  - four of the six mutation checks, reproduced;
  - the masking probe (one forward pass per slot; BN buffers, module modes and RNG unchanged).
- **Codex's verdict:** CIFAR-10 `DATA_PIPELINE_READY_FOR_MANUAL_TRAINING`; CIFAR-100 and ImageNet-100
  `…_READY_WITH_DOCUMENTED_LIMITATIONS`; the full cross-method launch matrix `…_BLOCKED` until the legacy resolver
  is restored.

Reconciliation. Each finding was checked against the code; agreement is not treated as proof.

| Codex finding | Severity | Decision | Action |
|---|---|---|---|
| Comparison (v1) launcher broken (deleted `configs/feddms_v1/`) | HIGH | agree | not changed: your deletion, so your decision (§17). It blocks only the baseline matrix, not the v2 screen. |
| Audit could exit 0 with missing evidence | HIGH | agree | fixed (A1): `failures()` fail-closed; both disk arrays hashed; final run `{"failed_checks": []}` |
| Empty-shard crash in shared loaders (CIFAR-10 Dir 0.1) | HIGH | agree (reproduced: `ValueError num_samples=0`) | fixed (P2), d32b |
| Runtime trusts less provenance than the audit (class files, metadata relabel, structure) | MEDIUM | partly agree | class-file digests now verified at launch (P3, d61b). The array hashes are the binding identity: relabeling `protocol.json` metadata cannot change the data served. Not added: a structural re-check of pinned arrays. |
| Cross-split pixel duplicates | MEDIUM | agree (dataset property) | disclosed (§10, spec §1); official splits kept; a duplicate-filtered evaluation is an optional sensitivity check |
| Memory admission rebuilds ids from labels and counts | MEDIUM | partly agree | the audit's reader check compares pixels to the manifest rows with `array_equal`, per client and class, so a foreign-row substitution would fail it. Admission depends on the verified reader; documented as a simulator convention. |
| Table J is not a capacity check | MEDIUM | agree | relabeled as first-boundary potential eligibility; capacity note added (§12) |
| Legacy readers callable; spec said "Evaluation: none" | LOW | agree | legacy paths shown unreachable under `protocol.validate` (§2 row 20); spec corrected (client-replica evaluation, simulator convention) |
| Q6: startup does not compare manifest α/seed metadata | PARTIAL | agree, accepted | the pinned array hashes bind the data; the α → array chain is verified by regeneration (§2) |
| Q10: three z-scores are one check; no joint threshold for component means | PARTIAL | agree | stated in §7 and §18 |
| Q18: test gaps (real comparison resolver, foreign-row substitution at admission, audit exit) | PARTIAL | partly addressed | audit exit fixed and probed; the other two are documented limitations |

## 20. Remaining limitations

1. The cross-method (v1) launcher is blocked by the deleted `configs/feddms_v1/` (your decision).
2. Earlier runs have no seen-masked matrices. Comparing to them needs a re-evaluation from checkpoints (not run
   here) or the all-output metric.
3. IID remainder rows go to the low-index clients (CIFAR-100, ImageNet-100). This is quantity skew only, CV ≤ 0.022.
4. The official splits contain exact pixel duplicates across splits (CIFAR-100: 14 groups, ImageNet-100: 3).
5. The class-order and partition seeds both come from the experiment seed (separate streams), so they cannot be
   varied independently.
6. Client data isolation is a simulator convention (one process), not an enforced boundary.
7. Stewardship eligibility after the first boundary depends on learned assignments and eviction; it is not
   predicted here.
8. No mid-run resume. GPU determinism of a restart is not verified.
9. Other comparison methods' own loaders (FedCIL, MFCL and others) were not audited for empty shards; only the shared
   `clientbase` and GenReplay loaders were fixed.
10. Free disk is 20 GiB, exactly the launcher's minimum. Free space before launching.

## 21. Final readiness gate

| Verification gate | Status | Evidence |
|---|---|---|
| Global synchronized task schedule | PASS | d01/d02/d07; 27/27 `shared_order`; Codex Q1 |
| No future-class leakage | PASS | d05 through the real reader; `client_feddms_v2.py:47` |
| Exact sample conservation | PASS | Table C: 45,000 / 45,000 / 81,700 per manifest, 0 missing |
| Disjoint client partitions | PASS | Table C: 0 duplicates by (class, row) |
| IID mathematical correctness | PASS | §5; d16–d18 |
| IID empirical correctness | PASS | TV = 0, counts 225 / 23-22 / 41-40 (Tables B, D) |
| Dirichlet sampling correctness | PASS | d21/d22/d26/d27; Table G |
| Dirichlet alpha propagation | PASS | config → regenerated array == pin == disk (§2); d21 |
| Non-IID statistical correctness | PASS | Table G effective rows; 100-seed sweep |
| Non-IID minimum-size policy | PASS | none exists; d33/d34; empties kept |
| Empty-client handling | PASS | after fix P2: d31/d32/d32b, test_26b |
| Protocol-specific cache correctness | PASS | d30; distinct names and hashes |
| Dataset split isolation | PASS | Table H (row ranges); d13/d14; duplicates disclosed |
| Global class mapping | PASS | test_32, d54; Codex Q16 |
| Conventional Task 1 behavior | PASS | d35, test_27 |
| Correct memory assignment timing | PASS | d37 |
| Assigned-only historical replay | PASS | d38 |
| Private memory provenance | PASS | d43, test_04/06 |
| Irreversible eviction | PASS | test_05, test_56 |
| Non-IID stewardship eligibility | PASS | d44/d45; Table J (no class below q = 2) |
| Replay exposure accounting | PASS | test_26/26b |
| Preprocessing consistency | PASS | d47–d49 |
| Reconstruction data validity | PASS | d50/d51, test_43/44/53 |
| Global evaluation correctness | PASS | after fix P1: d55/d56, test_global_eval_* |
| Baseline manifest equivalence | PASS | Table I, d60 (configs); the v1 launcher is blocked (separate) |
| Deterministic resume | NOT VERIFIED | no mid-run resume exists; GPU restart determinism needs training |
| Independent Codex review | PASS | §19 (run through the CLI; the plugin cannot start on Node 12) |

**Readiness:**

| Configuration | Status | Notes |
|---|---|---|
| CIFAR-10 IID | **ready** | v2 screening |
| CIFAR-10 Dir 0.5 | **ready** | |
| CIFAR-10 Dir 0.1 | **ready** | 66 empty client-tasks across seeds 0–2, handled |
| CIFAR-100 (all three) | **ready with documented limitations** | pixel duplicates across splits; uniform cells need M ≥ 80 |
| ImageNet-100 (all three) | **ready with documented limitations** | same as CIFAR-100 |
| Cross-method baseline matrix | **blocked** | until `configs/feddms_v1/` is restored or the resolver reads `configs/experiments` |

**Final status: DATA_PIPELINE_READY_WITH_DOCUMENTED_LIMITATIONS**

## 22. Manual execution commands (not run)

Validated with `--dry-run`: 4 / 7 / 7 runs per protocol, nothing started. Run CIFAR-10 first, in order, and review
each step before starting the next.

```bash
cd /home/jackson/FCL-cross-classifier/.claude/worktrees/v2s
# 1. replay sanity gate (G00/G01/G10/G11)
bash run.sh --suite feddms_v2_replay_gate --dataset cifar10 --protocol iid --seed 0 --memory-budget 50
# 2. memory x aggregation factorial
bash run.sh --suite feddms_v2_memory_factorial --dataset cifar10 --protocol iid --seed 0 --memory-budget 50
# 3. reconstruction factorial
bash run.sh --suite feddms_v2_reconstruction_factorial --dataset cifar10 --protocol iid --seed 0 --memory-budget 50
# then the same three steps with --protocol dir05,dir01 after the IID review
bash run.sh --v2 --status
```

Re-run the data audit, which is CPU only and takes about 6 minutes:

```bash
python -B scripts/feddms_v2_data_audit.py   # exits non-zero on any failed check
```

## 23. Execution compliance

- No training, GPU smoke test, diagnostic inference or fitting job was launched. All work ran on the CPU: data reading, statistics, and unit tests on artificial or metadata-only inputs. The legacy hookup test ran a miniature baseline on the repository's synthetic CPU world.
- No active job was interrupted, no queue was modified, and no process was stopped during this audit.
- No dataset partition was deleted or overwritten. 24 missing protocol directories were created, byte-identical to their pins; the existing CIFAR-10 seed-0 directories were left untouched.
- No completed result was overwritten, and no historical experiment configuration was modified.
- No Git push was made; commits are local only.

## Appendix — Codex review output (verbatim)

I verified all 27 on-disk protocols against regenerated arrays, both pinned hashes, and the exported count matrices. I checked 621 materialized configs and 837 v2 cell resolutions. The three dataset manifest JSON hashes matched their config pins. I did not rescan the image files, so pixel-duplicate counts below come from the supplied audit artifacts. No training, GPU jobs, or workspace writes were performed.

## A. Q1–Q18

| Q | Verdict | Evidence and counterexample |
|---|---|---|
| **1. Is the global task schedule synchronized?** | **YES** | All 27 arrays contain 20 identical rows, each a complete class permutation. For each dataset and seed, the order is identical across IID, Dir0.5 and Dir0.1. The generator uses a separate schedule RNG stream, startup requires shared order, and the v2 server advances all clients through the same task loop. `scripts/make_fcl_protocol.py:47–62`, `system/flcore/common/protocol.py:42–65`, `system/flcore/servers/server_genreplay.py:86–120`. |
| **2. Can a client encounter future classes prematurely?** | **NO** | On the pinned training path, the server supplies the current task, the reader slices that task’s classes, and v2 rejects training or memory staging for any other task. CIFAR-10 seed 0 starts with classes `[4, 6]`. A client may have neither class locally without advancing its schedule. The global evaluator does score future **test** slots for the historical metric. Raw-data access outside the prescribed client path is covered in Q14. `system/utils/data_utils.py:214–234`, `system/flcore/clients/client_feddms_v2.py:47–53,103–107`, `system/flcore/common/global_eval.py:59–73`. |
| **3. Does IID produce the declared stratified distribution?** | **YES** | Each class gets an independent permutation and `np.array_split`. The pinned counts are 225 per client per class for CIFAR-10, 23/22 for CIFAR-100, and 41/40 for ImageNet-100. Remainders always go to the same low-index clients. The last two datasets therefore have uniform local label proportions and slight quantity skew. `scripts/make_fcl_protocol.py:64–69`, `tests/test_feddms_v2_data.py:177–194`. |
| **4. Does IID replicate training samples?** | **NO** | Each source `(class, row)` has one owner, and the loader selects exactly that owner’s row indices. The legacy full-class branch would replicate rows, but startup rejects that mode for strict runs. `scripts/make_fcl_protocol.py:64–69`, `system/utils/data_utils.py:93–113,224–242`, `system/flcore/common/protocol.py:40–43`. |
| **5. Is the Dirichlet axis correct?** | **YES** | The draw is inside the class loop and its parameter vector has length `K`. Its coordinates allocate one class across clients. The spy test checks the number, shape and values of draws. I reproduced a failure when the first allocation vector was reused. `scripts/make_fcl_protocol.py:65–74`, `tests/test_feddms_v2_data.py:211–243,307–314`. |
| **6. Is configured alpha used end to end?** | **PARTIAL** | Both YAML alphas regenerated the exact on-disk arrays and materialized pins for all datasets and seeds. The loader consumes those realized assignments. Startup does not compare the manifest’s `alpha`, `allocation` or `seed` with the requested setting. Editing only `protocol.json` from `alpha: 0.1` to `alpha: 0.5` would still pass array-hash validation. The v1 resolver also derives its pins from the selected disk manifest. `configs/protocols/dir01.yaml:4–10`, `configs/protocols/dir05.yaml:4–10`, `scripts/make_fcl_protocol.py:70–74,84–90`, `scripts/feddms_run_matrix.py:121–142`, `system/flcore/common/protocol.py:51–68`, `system/utils/data_utils.py:57–61,101–104`. |
| **7. Does integer allocation preserve every sample?** | **YES** | Largest remainder floors the counts, distributes the residual and checks the sum before assigning the full shuffled row permutation. Every owner was in range in all 27 arrays. Each protocol accounted for all 45,000 CIFAR-10, 45,000 CIFAR-100 or 81,700 ImageNet-100 training row IDs. This is allocation conservation. V2 skips singleton training batches. `scripts/make_fcl_protocol.py:36–44,64–74`, `system/flcore/clients/client_feddms_v2.py:199–206`. |
| **8. Is there minimum-size conditioning?** | **NO** | There is one draw per class, followed by rounding. No retry or rebalance changes the distribution. CIFAR-10 Dir0.1 has 66 empty and 19 singleton client-tasks across seeds 0–2. Seed 0, client 0, task 2 is empty, using zero-based indices. `m_min` applies to exemplar assignment later and leaves the data partition intact. `scripts/make_fcl_protocol.py:64–76`, `system/utils/data_utils.py:101–116`, `system/flcore/feddms_v2/assignment.py:265–291`. |
| **9. Are label and quantity skew distinguished?** | **YES** | TV, JS and normalized entropy use within-client label proportions. Empty clients are excluded from these distributions and retained in size CV and empty-client counts. Per-class \(K_\mathrm{eff}\) describes how a class is spread across clients. CIFAR-100 IID illustrates the distinction with per-task TV zero and unequal client totals of 460 and 440. `scripts/feddms_v2_data_audit.py:94–127,422–430`. |
| **10. Are the statistics mathematically valid?** | **PARTIAL** | The formulas and per-draw SEs are valid for the audited settings. Pooled variance, off-diagonal covariance and \(H\) are algebraically linked by the simplex constraint, so their three z-scores are one moment check. The pooled mean is fixed at \(1/K\). The max component deviation uses a marginal SE and has no calibrated joint threshold. The \(2/N\) bound follows from \(\lvert s_k-p_k\rvert<1/N\) and \(\sum_k(s_k+p_k)=2\). The `4*SE` allowance is a Monte Carlo tolerance, and identical rounded allocations can occur by chance. I reproduced all six effective-moment checks. `scripts/feddms_v2_data_audit.py:94–174`, `tests/test_feddms_v2_data.py:273–284`. |
| **11. Are cache keys, directory names and hashes sufficient?** | **PARTIAL** | The names and pins distinguish the 27 current protocols. The pins hash raw array bytes without dtype or shape, and startup omits full shape, permutation and owner-range checks. For example, a shared row of length `C` with a repeated class can pass if its hashes are pinned. The reader reloads the class order by path after validation, and `_class_array` caches full class files by path. Replacing files in place can therefore produce stale or mixed inputs. `scripts/feddms_run_matrix.py:82–87`, `system/flcore/common/protocol.py:23–24,51–68`, `system/utils/data_utils.py:73–78,206–222`. |
| **12. Are the partitions identical across compared methods?** | **PARTIAL** | **Yes in the materialized configs and in all resolved v2 cells.** I found no differences in their dataset, row-count, schedule or pin fields within a setting. The ordinary comparison launcher rebuilds its config from the deleted `configs/feddms_v1/` tree. Calling its resolver reproduced `FileNotFoundError` for A01 on all three datasets. Thus the checked-in configs agree, while the comparison launch path is blocked. `scripts/feddms_v2_launch.py:90–109`, `scripts/feddms_launch.py:119–122`, `scripts/feddms_run_matrix.py:32–34,127–142`. |
| **13. Can historical samples reappear after eviction?** | **NO** | In the v2 replay path, a historical class without a current pool can only shrink. Even re-offering an evicted ID fails if the proposed allocation would re-admit it. Task advance replaces the current dataset, and real replay draws from retained memory. `system/flcore/feddms_v2/memory.py:79–135,156–178`, `system/flcore/clients/clientbase.py:97–102`, `system/flcore/clients/client_feddms_v2.py:155–164`, `tests/test_feddms_v2.py:123–145`. |
| **14. Can clients access another client’s raw samples?** | **YES** | The normal v2 calls use the correct client ID, and I found no foreign-row transfer in those calls. But this is a single-process simulator. `read_client_data` accepts a caller-supplied ID, the shard code wraps IDs modulo `K`, and the shared cache holds entire class files. Client 0 code could request client 1’s shard or read the file directly. `system/flcore/clients/clientbase.py:184–200`, `system/utils/data_utils.py:73–106,331–341`. |
| **15. Can reconstruction access unavailable historical data?** | **NO** | On the implemented path, a reconstruction term reads current rows and retained exemplars of old classes. The server calls the term handles, and a class with zero available rows is recorded as missing. Its classifier row is frozen by default. I found no historical disk-read fallback. `system/flcore/clients/client_feddms_v2.py:147–153`, `system/flcore/servers/server_feddms_v2.py:203–216`, `system/flcore/feddms_v2/reconstruction.py:38–51,72–91`, `configs/feddms_v2/base.yaml:18–20`. |
| **16. Are class mappings globally consistent?** | **YES** | CIFAR uses original class IDs. ImageNet’s manifest maps sorted source IDs to contiguous file IDs. The reader labels rows by file ID, v2 slices the global order, and the evaluator maps masked argmax indices back to global IDs. The pinned orders are complete permutations. `scripts/prepare_cifar10_classes.py:44–55`, `scripts/prepare_cifar100_classes.py:44–56`, `scripts/prepare_imagenet100_64.py:88–113`, `system/utils/data_utils.py:94–113`, `system/flcore/servers/server_feddms_v2.py:137–157`, `system/flcore/common/global_eval.py:59–73`. |
| **17. Does global evaluation cover all seen classes, and is masking additive?** | **YES** | The mask is the union of classes in slots `0..t`. Both metrics use the same forwards, and the old accuracy values, CSV names and summary keys are preserved. Masked forgetting only reads each column after its task becomes seen. In a CPU toy case, a future logit gave historical accuracy `0.0` and masked accuracy `1.0`. A separate probe confirmed one forward per slot with unchanged BN buffers, mixed module modes and Python/NumPy/Torch CPU RNG state. CUDA was not exercised. `system/flcore/common/global_eval.py:27–76,83–138`, `system/flcore/common/rng.py:14–49`, `tests/test_feddms_v2_data.py:402–426`. |
| **18. Can the tests detect these failures?** | **PARTIAL** | I ran 21 fixture-free cases directly and reproduced four in-memory mutation failures: IID replication, Dirichlet allocation reuse, ignored alpha and client-specific order. The real-reader ID assertions would catch ignored ownership, and the future-logit toy would catch unmasked evaluation. I did not independently rerun those two mutations. The full pytest run was blocked by its temporary-file requirements, and the escalation request failed. Important uncovered cases include the real comparison resolver, equal-count foreign-row substitution at memory admission and the audit’s fail-open exit status. `tests/test_feddms_v2_data.py:142–167,235–252,307–314,340–346,415–426,437–467`. |

## B. Findings and smallest fixes

| Severity | Finding and failure scenario | Smallest fix |
|---|---|---|
| **HIGH** | **The comparison launcher is broken on all three datasets.** A01 config resolution opens the deleted `configs/feddms_v1/a01_dir05_diag.yaml`. The audit reports agreement by reading materialized configs, which says nothing about whether the legacy resolver can launch them. `scripts/feddms_launch.py:119–122,390–393`, `scripts/feddms_run_matrix.py:32–34,127–142`, `scripts/feddms_v2_data_audit.py:65–72,431–433`. | Resolve comparison runs from the materialized YAML and preserve its pins. Add a resolver test against the actual checkout. |
| **HIGH** | **The audit can exit zero with failed or missing evidence.** Missing dataset roots produce no runs. Missing or mismatched protocol artifacts can skip `loader_check`. The exit gate ignores `on_disk`, manifest and file mismatches, test-shard failures and failed MC checks. It also never hashes the on-disk `class_order.npy` in its `on_disk` check. A missing protocol directory with matching config pins is a concrete false success. `scripts/feddms_v2_data_audit.py:298–342,365–367,596–607`. | Require complete verification for every requested setting, hash both disk arrays, and feed every required check into the exit status. Keep descriptive statistics separate from pass criteria. |
| **HIGH** | **Restoring the baseline launcher will expose an empty-shard crash on CIFAR-10 Dir0.1.** A01 calls the base training loader, which constructs a shuffled `DataLoader` even for zero rows. Client 0 at seed 0, task 2 is one pinned counterexample. V2 explicitly handles empties and skips singletons. `system/flcore/clients/client_genreplay.py:69–82`, `system/flcore/clients/clientbase.py:184–193`, `system/flcore/clients/client_feddms_v2.py:47–53,182–206`. | Handle empty shards without a random sampler and define consistent handling of clients with no optimizer step in each comparison method. Preserve the pinned partition. |
| **MEDIUM** | **The runtime trusts less provenance than the audit implies.** The launcher checks the manifest JSON hash and file existence, so a replaced `4.npy` with the same name can pass preflight. Startup also accepts same-hash metadata relabeling and repinned structurally invalid arrays. Class orders are subsequently reopened and client IDs wrap. A custom participation schedule can also bypass the full-participation fields if attached to a hand-edited config. `scripts/feddms_launch.py:173–183`, `system/flcore/common/protocol.py:42–68`, `system/utils/data_utils.py:93,206–222`, `system/flcore/servers/serverbase.py:125–137,480–494`. | Bind the resolved root and manifest to the config, verify class-file digests, validate protocol metadata and array structure, and serve the validated arrays with strict index bounds. Reject custom participation schedules in strict mode. |
| **MEDIUM** | **Disjoint row ranges still contain reported pixel duplicates across splits.** The supplied artifacts report 0 cross-split groups for CIFAR-10, 14 for CIFAR-100 and 3 for ImageNet-100. CIFAR-100 class 1 row 153 is reported identical to its test row 595. ImageNet class 61 row 21 is reported identical to class 24 test row 908. I found no path feeding calibration or test **row IDs** into v2 training, replay or reconstruction. Calibration diagnostics use held-out rows for reporting, including a separate linear probe. `docs/data_audit/feddms_v2/table_H_split_integrity.csv:1–4`, `scripts/feddms_v2_data_audit.py:246–277`, `system/flcore/common/diagnostics.py:195–219`, `system/flcore/servers/server_genreplay.py:177–200`. | Report overlap by split pair and include a duplicate-filtered evaluation sensitivity check. Keep the pinned official-split results identifiable. |
| **MEDIUM** | **Memory admission and the audit do not fully establish row identity.** V2 reconstructs row IDs from labels and owner counts. An equal-count replacement of one client’s images with another client’s images could be stamped with the expected IDs and pass admission. The audit’s `owner` map similarly comes from expected indices, and its test check compares an aggregate pixel multiset without checking labels or client ownership. `system/flcore/clients/client_feddms_v2.py:87–107`, `scripts/feddms_v2_data_audit.py:194–218,221–243`, `tests/test_feddms_v2_data.py:160–167,340–346`. | Carry `(class, row)` IDs from the loader into memory admission. Check exact IDs, labels and multiplicities for each client and task, and test an equal-count foreign-row substitution. Describe privacy as a simulator convention unless clients receive isolated file access. |
| **MEDIUM** | **A clean eligibility table does not establish that a cell fits its memory budget.** Table J uses static `m_min=1` availability for newly historical classes and hard-codes `q=2`. It omits accumulated eligible classes, policy caps and eviction. At `M=50`, uniform cells on CIFAR-100 and ImageNet-100 IID require 80 slots per client by boundary 3. Across seeds, Dir0.5 reaches 77 and 79 respectively. The v2 launcher correctly rejects these cells. `scripts/feddms_v2_data_audit.py:122–127,434–440`, `scripts/feddms_v2_launch.py:156–174,240–250`, `system/flcore/feddms_v2/assignment.py:265–296`. | Label Table J as initial eligibility and report the per-cell capacity check separately. Use `M=100` for those uniform cells if they are in the comparison. |
| **LOW** | **Legacy readers remain callable, and two documentation claims overreach.** Strict startup excludes `legacy_full_raw` and client-specific order, and the pinned CIFAR-10 wrapper supplies CIFAR-10 transforms. The direct CIFAR-10 legacy reader uses CIFAR-100 normalization in normalized modes. The protocol reader still wraps IDs and only checks the upper start bound for task indices. Clients also receive their own test shards for replica evaluation, despite the specification’s “Evaluation: none” statement. `system/flcore/common/protocol.py:42–43,61`, `system/utils/data_utils.py:206–222,331–378`, `system/flcore/clients/clientbase.py:195–203,249–269`, `docs/FedDMS_V2_DATA_PROTOCOL_SPECIFICATION.md:87–99`. | Enforce strict bounds in the protocol reader, correct the direct CIFAR-10 transform, and document client-replica evaluation and shared-process access. |

## C. Overall verdict

**CIFAR-10 — `DATA_PIPELINE_READY_FOR_MANUAL_TRAINING`** for exploratory runs through the strict v2 launcher on the verified pins. V2 handles the sparse Dir0.1 shards, and the audited uniform cells fit the supported budgets. **CIFAR-100 — `DATA_PIPELINE_READY_WITH_DOCUMENTED_LIMITATIONS`** and **ImageNet-100 (64×64) — `DATA_PIPELINE_READY_WITH_DOCUMENTED_LIMITATIONS`** for strict v2 runs with feasible budgets and the reported cross-split duplicates disclosed. **The full cross-method launch matrix is `DATA_PIPELINE_BLOCKED` on all three datasets** until the legacy resolver is restored. CIFAR-10 Dir0.1 also needs the empty-shard baseline fix. These verdicts rely on the direct array and config checks and the CPU probes. The audit script’s exit status and the incomplete pytest run do not certify readiness.