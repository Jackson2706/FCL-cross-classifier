# FedDMS v2 — Repository Audit (Phase 0)

Branch `feddms/v2-strict`, created from `feddms/main` @ `a9eda65` ("Remove the redundance").
Paths are relative to the repository root, and line numbers refer to that commit unless noted.
Static inspection only: no training, GPU job or checkpoint analysis was run.

## 0. State of the tree at audit time

| Item | Finding |
|---|---|
| Base commit | `a9eda65` deleted `configs/feddms_v1/` (19 method configs, including `a01_dir05_diag.yaml`), 49 pinned protocol folders, `assets/lander/`, and v1 reports/docs. |
| Consequence for v1 | `scripts/feddms_run_matrix.py:33` `BASE = configs/feddms_v1/a01_dir05_diag.yaml` no longer exists, so `bash run.sh --method …` (v1 launcher) cannot resolve a config. v1 launching was **not** repaired: that is the owner's cleanup, and v2 does not depend on it. |
| v2 base config | v2 inherits from the materialized `configs/experiments/<dataset>/<protocol>/A01__s<seed>.yaml`, which still exists (69 CIFAR-10 files). These are byte-for-byte resolutions of the verified A01 config. |
| Protocols | `outputs/feddms_v1_protocols/cifar10_T5_K20_shared_{iid,dir0.5,dir0.1}_n4500_seed0` were regenerated with `scripts/make_fcl_protocol.py` (CPU, deterministic). The `sha256` of `class_order.npy` and `train_assign.npy` **match the pinned values** (`configs/experiments/cifar10/iid/A01__s0.yaml:48-49`). Folders are git-ignored. |
| Run results | The untracked `outputs/` tree (all v1 / diagnostics runs) is no longer on disk. Nothing was deleted by this work. |
| Prior v2 work | `feddms/v2` @ `bdc1d2c` (first v2 pass). Its v2 modules, tests and docs were carried into this branch and revised. Diagnostics branch `feddms/diagnostics` @ `ed4db72` was not merged. |
| Active jobs | None (`pgrep main.py / feddms_launch`: empty). |
| Review tooling | Codex CLI 0.177.3 is installed (`~/.local/bin/codex`). The plugin `openai-codex/codex 1.0.6` is reached only through the `codex:codex-rescue` subagent, which forwards to `codex-companion.mjs task` (skill `codex:codex-cli-runtime`). Ponytail is active (session hook). |

## 1. Training entry and loop

| Component | Location |
|---|---|
| Entry | `system/main.py:59 run(args)`. `FEDDMS_ALGORITHMS` (`:54`) maps `"FedDMSv2"→FedDMSv2Server`. Protocol checks go through `feddms_protocol.validate(..., extra_switches=SWITCHES+NUMERIC)`. |
| Model | `system/main.py:127-148`: torchvision `resnet18(num_classes=C)`, `head = deepcopy(fc)`, `fc = Identity`, `BaseHeadSplit(base, head)` (`system/flcore/trainmodel/models.py:10`). Feature dimension 512; head `Linear(512, C)`. |
| Classifier | **Fixed width** `C = num_classes` (10 on CIFAR-10). Row `c` ↔ original class id `c`; tasks use the shared order `class_order.npy` (`cpt=2`). Rows of unseen classes exist from round 0 and receive gradient only through the softmax normaliser. |
| Server loop | `system/flcore/servers/server_genreplay.py:93 train()`: per round, `_prepare_client` → `client.train` → `receive_models(keep)` → `aggregate_parameters` → `send_models` → `_global_eval("round")` → `eval`. At the end of each task: `boundary(task)` (`:160`), which runs `_global_eval("pre")` → `server_boundary_step` → `send_models` → `_global_eval("post")` → `eval_task`. |
| Replay seed | `server_genreplay.py:156 _replay_seed = SeedSequence([seed, 7, k, global_round])`. |
| Client | `system/flcore/clients/client_genreplay.py:69 train()` (AMP, local epochs). `clientbase.py:81 next_task` deep-copies `last_copy`, swaps `train_data` and extends `classes_so_far`. `clientbase.py:184 load_train_data(task)` can read any task from disk; v2 overrides it to refuse any task other than the current one. |
| Data | `system/utils/data_utils.py:301 set_protocol_dataset`, `:278 PROTOCOL_DATASETS` (train/test transforms). Client rows: `:102 np.flatnonzero(train_assign[c] == k)`, so the global row index of every sample is recoverable for the manifest. Calibration rows `[4500, 5000)` per class. |

## 2. Federated mechanics

| Item | Location / behaviour |
|---|---|
| Client selection | `serverbase.py:480 select_clients`. A01: `join_ratio=1.0`, `client_drop_rate=0.0` (all 20 every round). |
| Accepted-upload filter | `serverbase.py:522 receive_models`: `random.sample` drop → time threshold → finite-parameter check (`:540`). The sets `uploaded_ids`, `uploaded_weights` (`len(client.train_data)`) and `uploaded_models` are the **accepted** set, and are the only lists aggregation may use. |
| Backbone weights | `uploaded_weights[k] = len(train_data_k)/Σ`. For v2 clients `train_data` is the **current-task** set (replay lives in a separate loader), so α_k = n_k^new as the spec requires. |
| FedAvg | `serverbase.py:576 aggregate_parameters`: weighted sum of parameters. Under `bn_buffer_policy=fedavg_buffers` (A01: yes, `A01__s0.yaml:73`), float BN buffers (running mean/var) are averaged with the same weights, and the integer `num_batches_tracked` keeps the first upload's value (`:587-591`). |
| Broadcast | `server_genreplay.py:252 send_models`: `client.set_parameters(global_model)` (`clientbase.py:205`) copies parameters and, under `fedavg_buffers`, buffers. |
| Optimizer state | Adam (`A01: optimizer adam, lr 1e-3, batch 64, local_epochs 5, global_rounds 5`). It is created once per client (`clientbase.py:58-60`), is **never transmitted and never reset** on receipt, and persists across rounds and tasks. `set_parameters` replaces `.data`, so moment estimates refer to the previous local trajectory. This is inherited behaviour, unchanged by v2. |
| Communication accounting | `flcore/metrics` `CommunicationAccountant`; `receive_models` records the uplink and `send_models` the downlink. |

## 3. Evaluation, logging, bookkeeping

| Item | Location |
|---|---|
| Global evaluation | `flcore/common/global_eval.py:27 _task_data` (balanced test set, 1000 per class on CIFAR-10), `:48 accuracy` = **argmax over all C outputs**, including unseen classes. `:69 evaluate` writes `global_eval.jsonl` and the `pre`/`post` accuracy matrices. v2 adds seen-restricted, old/new and per-class metrics (`flcore/feddms_v2/diagnostics.py eval_metrics`). |
| W&B | `flcore/tracking/wandb_logger.py:68 WandbTracker` (modes disabled/offline/online; `filter_private_metrics`). The key is never read or written by repository code; `wandb_default_mode()` (`scripts/feddms_launch.py`) only checks whether a credential exists. |
| Launcher | `run.sh` → `scripts/feddms_launch.py` (`launch(...)` `:411` handles LOCK, status, attempts and the registry). v2 has its own resolver `scripts/feddms_v2_launch.py`, which reuses `launch` through a `resolver=` argument. |
| Result collectors | `scripts/feddms_results.py`, `scripts/collect_results.py`. |
| Checkpoint/resume | Snapshots (`flcore/common/snapshots.py`, `_dump` `server_genreplay.py:211`) are evaluation-only. There is **no training resume**: a killed run restarts from scratch. |
| Baselines | `REGISTRY` in `scripts/feddms_launch.py`: B00–B13 and A-series. v2 adds no baseline, and does not depend on the removed FedRUA code. |

## 4. Mathematical component → implementation map (target state)

| Spec component | File / function | Status at audit |
|---|---|---|
| Memory manifest, irreversible eviction | `flcore/feddms_v2/memory.py ExemplarMemory` | Exists (bdc1d2c). Lacks global row id / acquisition / retention provenance; to be extended. |
| Assignment Phase I (coverage deficit) | `flcore/feddms_v2/assignment.py solve` | Exists as a 3-tier lexicographic MILP. To be revised to the weighted deficit Σν_c ξ_c. |
| Phase II utility + interference | `assignment.py` | Exists with QP-derived costs. To be replaced by log-utility U·f(m) − λ_I Σ a a I. |
| Gradient interference I_k(c,c') | new `flcore/feddms_v2/geometry.py` | Missing. |
| Aggregation-aware utility U^align | `geometry.py` | Missing. |
| Masked CE over A_k = S_k ∪ C_new | `flcore/feddms_v2/losses.py loss_terms` | Partial: currently masks only absent historical classes and leaves future-class rows inside the softmax. To be revised. |
| Replay-only KD | `losses.py` | Exists. Default must become **off** in core. |
| Steward-gated aggregation | `flcore/feddms_v2/aggregation.py steward_gated_head` | Exists. Weights m_{k,c}, fallback to previous row. |
| True FedAvg control | `serverbase.aggregate_parameters` | Exists (T0). |
| Joint global reconstruction (Stage II) | new `flcore/feddms_v2/reconstruction.py` | Missing (mandatory). |
| Dual-QP / margin-QP / KL | `flcore/feddms_v2/projection.py` | Exists for restricted margin QP / KL. Two-objective law and bounded Phase-I status are missing. All optional, off by default. |
| Client | `flcore/clients/client_feddms_v2.py` | Exists. To be revised (active-set mask, geometry summaries, reconstruction gradients). |
| Server | `flcore/servers/server_feddms_v2.py` | Exists. To be revised (assignment inputs, reconstruction gate, manifests). |

## 5. Risks found during the audit

1. **Unseen-class rows in evaluation.** Global accuracy uses argmax over all 10 outputs, so untrained future rows can win. v2 reports the protocol metric unchanged and additionally reports the seen-restricted metric.
2. **Persistent client Adam state.** It is unchanged for comparability. It also matters for the row-freezing ablation, which must restore moment estimates as well (`losses.RowFreezer`).
3. **`num_batches_tracked`.** It is not averaged, which is harmless because BN uses `momentum=0.1`, not cumulative averaging.
4. **v1 launcher broken by the base commit** (see §0). Not repaired, by design.
5. **Pre-existing hang** of `tests/test_legacy_protocol.py` (FedDGR case), observed on `ed4db72` before any v2 change.
