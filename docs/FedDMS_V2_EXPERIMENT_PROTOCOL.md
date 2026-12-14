# FedDMS v2: experiment protocol (CIFAR-10 screening)

## 1. Fixed setting

The fixed setting is inherited unchanged from the verified A01 config. The launcher enforces this: `check_inherited` refuses any v2 config that changes these keys.

- **Data:**
  - CIFAR-10, shared class order, IID partition;
  - K = 20, T = 5 × 2 classes, seed 0;
  - protocol `outputs/feddms_v1_protocols/cifar10_T5_K20_shared_iid_n4500_seed0`, hashes pinned;
  - splits: 4,500 train / 500 calibration / 1,000 test rows per class.
- **Model:** ResNet-18 from scratch, linear head.
- **Optimization:**
  - Adam with lr 1e-3, persistent across tasks;
  - batch 64, 5 local epochs, 5 rounds per task, full participation;
  - AMP;
  - BN buffers averaged (`fedavg_buffers`);
  - protocol train augmentation (crop, flip, colour jitter).
- **Replay:** ratio 1:1, separate mean reductions (`local_loss_reduction: separate`), λ_r = 1.
- **Never replayed:** calibration and test rows (memory only receives `client.train_data`).

## 2. v2 settings (provisional, not tuned)

| Setting | Value |
|---|---|
| Memory per client | M = 50 (screening). Prepared: 20, 100, 200 |
| Concentration | f = 0.5. Prepared: 0.25, 0.75, 1.0 |
| Redundancy | q = 2 |
| m_min | 1 |
| KD | λ_d = 1, T = 2, class set = all historical |
| Masking | on in the Stage 1 factorial; off in Stage 0 |
| Projection margin | γ = 1.0 |
| Exemplar selection | seeded random, identical across all cells |

## 3. Stages

### Stage 0: real replay sanity gate (`feddms_v2_replay_gate`)

| ID | Replay source | Objective | Memory |
|---|---|---|---|
| E00 | existing synthetic (A01 generator, server consolidation off) | CE | none |
| E01 | uniform real | CE | M=50 |
| E10 | existing synthetic | CE + replay-only KD | none |
| E11 | uniform real | CE + replay-only KD | M=50 |

All four cells:
- use T0, no masking, no freezing, no projection, no WA;
- share task-0 initialisation and RNG stream (the generator is RNG-isolated);
- use the same replay plan, augmentation, optimizer and schedule.

**Question.** Does real replay stop the first-local-round collapse? Read it from `v2_local_eval.jsonl` tag `local_after_epoch1`, round 0 of tasks ≥ 1, field `old_acc`, compared with the task-start global `old_acc`.

**Gate.** If E01 and E11 both collapse, debug the local objective and pipeline before any stewardship claim.

**Expected identity.** E11 and V2-A00 differ only in `v2_mask_absent`, which is a no-op under U, so the two runs should be numerically identical. This doubles as a determinism check: if time is short, run one and note it.

### Stage 1: memory-allocation × aggregation factorial (`feddms_v2_memory_factorial`)

V2-A00/A01 (U), V2-A10/A11 (R), V2-A20/A21 (O). In each pair, 0 = FedAvg and 1 = steward-gated. All six use M = 50, masking on, replay KD, no projection and no WA.

Primary comparisons:
- A10 vs A00: concentration.
- A01 vs A00: selective aggregation.
- A11 vs A01: concentration under T1.
- A21 vs A11: conflict-aware vs random assignment.
- A21 vs A20: T1 under optimized stewardship.

Report R ≈ O if that is what happens.

### Stage 2: projection, WA and anti-suppression (after the Stage 1 review)

`stage2_base` in `configs/feddms_v2/methods.yaml` (placeholder V2-A21) is set after the Stage 1 review. **Select on calibration-split metrics, not test:** at every boundary (phases `pre`/`post`) the global model is evaluated on the protocol calibration rows 4500–4999 of every seen class. These appear as `v2_global_eval.jsonl` field `calibration` and W&B `v2_calib_post/*`. Calibration rows are evaluation-only and are never replayed.

| ID | Cell |
|---|---|
| V2-B00 | base (same run key as the base: never rerun) |
| V2-B01 | + restricted Dual-QP |
| V2-B02 | + WA |
| V2-B03 | + both |
| V2-M0 | masking off |
| V2-M2 | + strict absent-row freezing |
| V2-K0 | KD off |

### Later stages

- **Seeds 1 and 2** after Stage 1/2: report mean and sample SD; three seeds are exploratory evidence.
- **Non-IID:** `--protocol dir05,dir01` (W&B group `v2_noniid`).
- **Sensitivity:** `--memory-budget 20,50,100,200` and `--concentration 0.25,0.5,0.75,1.0` (group `v2_memory_sensitivity`).
- **CIFAR-100 / ImageNet-100** only after the CIFAR-10 review.

## 4. Endpoints

- **Primary:** the global accuracy matrix after each boundary (`global_acc_matrix_post.csv`, argmax over all outputs, as for every baseline), giving final average accuracy, average incremental accuracy, forgetting and BWT.
- **Secondary:** v2 seen-restricted metrics (`v2_global_eval.jsonl`):
  - `acc_seen` (argmax over seen classes);
  - `old_acc`, `new_acc`;
  - `old_only_acc` (argmax over old classes);
  - `old_to_new`, `new_to_old`;
  - per-class accuracy.

## 5. Logged diagnostics: where to find them

| What | Where |
|---|---|
| Task start | `v2_global_eval.jsonl` phase `post` of the previous boundary |
| After first local epoch, before upload (round 0 and last round) | `v2_local_eval.jsonl`, scope `local`, per client |
| After aggregation | `v2_global_eval.jsonl` phase `round` |
| After projection | `per_client[k].projection` |
| Task completion | phase `pre` / `post` |
| Memory | `v2_memory.jsonl`: assignment, alloc, solver report (status, phase-I values, phase-II cost, gaps, runtime), conflict summary stats, evictions, changes, occupancy, unique exemplars, federation per class, concentration factor |
| Gradients (round 0, first replay batch) | `per_client[k].gradients`: per block (backbone / head / historical rows / current rows): per-term norms, weighted norms, cosines (None near 0) |
| Update norms | `update_norms`, including absent rows |
| Retention | `local_retention` / `global_retention` per class; W&B `v2_retention/*`: local pre-upload, global post-aggregation, certificate rate, violation rate, margin, KL to teacher, aggregation damage |
| Steward participation | `clients.steward_rows`; W&B `v2_aggregation/*` |
| Resources | `run_summary.json`: peak GPU, RSS, wall time, communication, exemplar bytes (as stored and uint8-equivalent), teacher bytes, assignment summary floats, solver seconds, total auxiliary bytes |

## 6. Rules

- No test-set-driven choices.
- No result fabrication.
- Negative results are reported.
- One GPU job at a time.
- Completed runs are never overwritten: `--rerun` makes a new attempt folder.
