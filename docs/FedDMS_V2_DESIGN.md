# FedDMS v2 — Design and Implementation Plan (strict revision)

The equations are in `docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md` and are cited here by ID. This page records the module boundaries, the switches, the state machine, and the plan the code follows.

## 1. Modules (`system/flcore/feddms_v2/`)

| Module | Responsibility | Formula IDs |
|---|---|---|
| `memory.py` `ExemplarMemory` | Private exemplars, manifest (global row id, label, acquisition task, retention task, eviction task), nested prefix selection, irreversible eviction, replay draws, accounting. | M1.1–M1.3 |
| `assignment.py` | Policies: uniform, random, conflict, aggregation. Phase I exact MILP (two tiers); Phase II enumeration or seeded local search; fill rule; independent verifier. | M1.4–M1.8 |
| `geometry.py` (new) | Analytic class gradients, cosine / interference with undefined handling, Gram matrix, competence, leave-one-client-out alignment. fp64. | G.1–G.7 |
| `losses.py` | Active-set masked CE (`active` / `seen` / `all`), separate means, replay-only KD, `RowFreezer`. | L.1–L.6 |
| `aggregation.py` | Historical-row aggregation (`steward` / `ordinary`), new-row count rule, previous-row fallback; true FedAvg is the framework's. | A.1–A.5 |
| `reconstruction.py` (new) | Client term F_k and ∇F_k (analytic), server loop (sum of client gradients + one proximal term), L̂_F step, schedule predicate, centralized reference. | R.1–R.7 |
| `projection.py` | Optional: loss-QP dual (Q.1–Q.2), two-objective law (Q.3), restricted Gram (Q.4), margin-QP and bounded Phase I and slack (Q.6–Q.8), distributed dual reference (Q.9), KL barrier (Q.10). Never on in core. | Q.* |
| `diagnostics.py` | Evaluation metrics (seen-restricted and all-output, old/new/H, per class), update norms. | E.* |

Client: `flcore/clients/client_feddms_v2.py`. Server: `flcore/servers/server_feddms_v2.py`. Both are kept thin; they call the modules above.

**Removed from bdc1d2c** (spec §10.6 exclusions; not used by any v2 cell):
- receipt-time local QP projection;
- weight alignment;
- cosine classifier;
- QP-cost conflict summaries.

The QP math itself stays in `projection.py` as the optional extension.

## 2. Switches (validated in `check_v2`; every config sets all of them explicitly)

| Switch | Values | Core default |
|---|---|---|
| `v2_replay_source` | real / synthetic / none | real |
| `v2_assignment` | uniform / random / conflict / aggregation | random |
| `v2_aggregation` | fedavg / ordinary / steward | steward |
| `v2_loss_mask` | active / seen / all | active |
| `v2_kd_weight` | ≥ 0 | 0 (off) |
| `v2_freeze_inactive_rows` | bool | false |
| `v2_reconstruction` | off / round / boundary / every_J | off (Core), boundary (Reconstruct, Full) |
| `v2_interference` | pairwise / dualqp | pairwise |
| `v2_consolidation` | bool (synthetic controls) | false |

Numeric settings:
- memory: `v2_memory_budget`, `v2_concentration` (0.5), `v2_redundancy` (2), `v2_m_min` (1);
- assignment: `v2_lambda_I` (1.0), `v2_alpha` (1.0), `v2_beta` (1.0), `v2_solver` (heuristic);
- reconstruction: `v2_rec_iters` (J_rec 10), `v2_rec_mu` (0.01), `v2_rec_lr_scale` (1.0), `v2_rec_every` (J), `v2_rec_weighting` (class / sample), `v2_rec_freeze_missing` (true);
- KD: `v2_kd_temperature` (2).

All are provisional and untuned. `check_v2` rejects unsupported combinations:
- assignment ≠ uniform, `steward`, `active` mask or reconstruction **without** real memory;
- `aggregation` assignment without β, α ≥ 0;
- `dualqp` with the `exact` solver;
- reconstruction with μ ≤ 0;
- synthetic replay with real-memory switches.

## 3. State machine (server)

Per round r of task t:
1. Clients train on D_k^t plus real replay from B_k (L.1–L.4).
2. `receive_models`: accepted set 𝒦_r.
3. `aggregate_parameters`: FedAvg (A.1), then historical, new and unseen rows per `v2_aggregation`.
4. If `rec_due(r)`: record the pre-reconstruction evaluation; then clients compute features with the frozen broadcast encoder and the server runs J_rec full-gradient steps (R.1–R.6).
5. `send_models`, then evaluate the actual global model.

At the boundary of task t (`server_boundary_step`, after `_global_eval("pre")`):
1. Offer D_k^t to the memory (candidates, M1.2).
2. Geometry summaries on the frozen global model (`conflict`, `aggregation`).
3. Solve the assignment and verify it independently.
4. Commit eviction.
5. Append to the manifest.
6. The KD teacher is snapshotted in the client's `next_task` from the received global model.

The final task skips the assignment, because no later task replays it.

## 4. Data and privacy boundaries

- Raw rows live only in the client's `ExemplarMemory`. `load_train_data` refuses past tasks.
- The server receives: counts, Q, cosines, and (aggregation-aware only) class gradients g_{k,c}; for reconstruction, per-class N and Σ‖h̄‖² and ∇F_k.
- No individual features and no images are sent. W&B gets scalars only. **No formal privacy claim.**

## 5. Implementation order and gates

1. Memory and assignment, with tests 1–12 and 71. The aggregation-aware utility is used only after geometry tests 13–20 pass.
2. Losses and aggregation, with tests 21–42.
3. Reconstruction, with tests 43–56. **Mathematical gate**: distributed equals centralized (objective and gradient) at ≤ 1e−10 relative error in fp64.
4. Optional QP / KL, with tests 57–70; disabled in configs except the projection ablation.
5. Configs, launcher and run.sh suites, with tests 72–78 and dry runs only.
6. Codex final audit and Ponytail pass.
