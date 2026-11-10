# AUDIT — FedRUA (Ours_v2) training path

Status: Claude lead audit, 2026-11-07. The independent Codex audit (P0-audit-001) is **blocked**: Codex could not
run shell tools in this container (see collab/tasks/P0-audit-001/STATUS.md). Nothing here has been peer-reviewed.

## Resolved inputs
| Item | Value |
|---|---|
| Project root | `/workspace/FCL-cross-classifier` (Git root; Source/ and Submissions/ tracked together) |
| Base revision | `b9f92e897372e0d27b83ebb24fa8a463abc7cc31` (branch main, clean at start). The campaign's previously inspected base `450b7bd` is an ancestor (HEAD~2) |
| Review packet | `Submissions/ICLR'27/Review_ICRL2027.md`. The file is named "ICRL", not the expected `Review_ICLR2027.md`; it is untracked and the expected name is in .gitignore. Reviewer IDs and numbering match: qjzy W1–W5, Q1–Q8; xHuE W1–W4; jUJM W1–W2, Q1–Q6 |
| LaTeX entry | `Submissions/ICLR'27/main.tex` → `Sections/{abstract,introduction,related-works,background,method,experiment,limitation,conclusion,statements,appendix}.tex`, `main.bib`. The response template is `rebuttal.tex`. The submitted PDF is not in the checkout |
| Missing historical inputs | `/media/jackson/.../class_order_cifar100.npy` (the historical client class orders), all historical CIFAR/ImageNet data, and the Table 1 run records. **Table 1 provenance is unrecoverable from this checkout** |

## Execution map (synchronous path; `system/main.py` → `OursV2.train`)
1. `main.py`: the YAML goes into `argparse.Namespace` unchanged. Unknown keys are accepted silently; e.g. `nz` and `latent_dim` are read by no OursV2 code, because `nz` is hard-coded to 256 for CIFAR-100 at `server_ourv2.py:270`. For YAML, a CLI mirror flag overrides only when it differs from its argparse default. `seed_everything(seed)`; the CIFAR data mode and class-order path are set globally. Before the fix, `CUDA_VISIBLE_DEVICES` was overwritten from `device_id`.
2. `Server.__init__` (`serverbase.py`) → `OursV2.__init__`: builds the generator, critic, `optimizer_g` (Adam 2e-4, β=(0.5, 0.999)) and **`optimizer_c` bound once to the initial `global_model`** (`server_ourv2.py:450`). `set_clients` loads task-0 data and `label_info`; `classes_so_far` records only labels with nonzero counts.
3. Per stage `task`, per round: `select_clients` → `client.train(task)` → `receive_models` (deep-copies each client model into `client_info_dict` with `classes_so_far`, then updates the expert cache) → `Server.aggregate_parameters` (**`self.global_model = deepcopy(uploaded_models[0])`**, sample-weighted parameter average, buffers copied from client 0 only) → `send_models` (`client.set_parameters`: **parameters only, BN buffers stay local**; the generator is deep-copied under the broadcast policy) → `eval` (each client's own model on its own test shard).
4. Boundary: `_refresh_singleton_class_owners` → optional `filter_anomalous_clients` → `train_global_generator` → `train_global_classifier` → diagnostics → `_evaluate_and_broadcast_boundary`. `eval_checkpoint` is `pre_consolidation` by default (eval, then send) and `post_consolidation` in the v4/paper YAMLs.
5. Local training (`client_ourv2.py`): at task 0, or with no generator, there is no replay. Otherwise the replay labels are `classes_so_far − current real labels`, with an equal per-class count totalling `len(train)·synth/real`. Real and synthetic samples are **concatenated into one CE**, trained under AMP autocast with Adam and an ExponentialLR stepped every epoch, whatever `learning_rate_decay` says.

## Findings
Classes: **E** confirmed by execution; **S** confirmed by source inspection; **H** hypothesis; **P** unresolved historical provenance.

| # | Severity | Finding | Evidence | Consequence | Fix in fedrua_corrected_v1 |
|---|---|---|---|---|---|
| 1 | Must | Server classifier replay steps a stale optimizer. `aggregate_parameters` replaces `global_model`; `optimizer_c` keeps the original Parameters. On the real methods: 0/6 current Parameters bound, current-model grad sum 4.37, **parameter delta 0.000000**, BN running-mean delta 0.113. Positive control (rebind): delta 13.77 (`evidence/P0-optimizer/repro_prefix.out`). Baselines: `serverdgr.py` inherits `Server.aggregate_parameters` and binds `optimizer_c` once (line 190), then steps it in `train_global_classifier` (lines 450–503), so it has the **same stale-optimizer defect** (S). `servercoplay.py:190` and `ours.py:194` use the same pattern (S, aggregation not traced). `servertarget.py` builds its KD optimizer locally on `student` and is not affected (S) | **E** | Replay, the reliability weights in replay, the gate and FGSM had **no effect on the evaluated classifier's parameters**, only BN-stat drift on the server copy. Because the server copy's buffers are not broadcast (#2), any effect was confined to client 0's buffers. This explains how "full" and "ungated" can coincide; whether it explains historical Table 1 needs the historical code (**P**) | `classifier_optimizer_policy: rebuild_per_consolidation` (a fresh optimizer per consolidation, no state across boundaries). The legacy default is kept for old configs and prints a warning. Tests: `tests/test_classifier_optimizer_binding.py` |
| 2 | Must | `Client.set_parameters` copies `parameters()` only; aggregation copies client 0's buffers into the global model and never averages them. | **S** (+**E**: fixture test) | Every client keeps private BN running stats. "Global" accuracy is client-specific BN plus shared weights, evaluated on each client's shard. The server's teacher BN statistics are the clients' own | `bn_buffer_policy: fedavg_buffers` (sample-weighted mean of float buffers; broadcast with parameters) |
| 3 | Must | `legacy_full_raw` (the default CIFAR mode) gives **every client all 500 training images** of each class in its task, with **no normalization**, while the generator outputs `NormalizeLayer`-normalized images | **S** | Training data are duplicated across clients, not partitioned. Local replay mixes raw [0,1] real images with normalized synthetic images in one batch, two coordinate systems | `cifar_data_mode: partitioned_normalized` + saved `train_assign.npy`; real data normalized once by the loader, generated data once by `NormalizeLayer` (same CIFAR-100 stats) |
| 4 | Must | The historical CIFAR-100 class order (one permutation per client of all 100 classes, per `generate_shared_class_order.py` docstring) is missing. The v4 shared order file is also missing | **P** | The task grouping behind Table 1 cannot be reconstructed | New seeded protocol: 5 fixed groups, client-specific group permutations (`scripts/make_fcl_protocol.py`) |
| 5 | Must | FGSM ε=0.03 is applied in **normalized** coordinates (`attacks.py:fgsm_attack`), ≈0.008 in pixel units on average, not 8/255 in pixel space | **S** | The attack radius is about 4× smaller than described | `pixel_fgsm`: radius ε/σ_c per channel, clipped to the normalized image of [0,1]; fixture test |
| 6 | Should | The gate uses **per-sample** spatial BN moments vs running stats, from the selected teacher only, a **current-batch median**, and strict `<`. The paper: class-sub-batch moments averaged over K_y, a fixed 75th-percentile τ from the first clean batch, and `<=` | **S** | The implemented gate is not the described gate; "density gate" admission is ~50% by construction | Implemented as specified in `fedrua_paper_v1.train_classifier` |
| 7 | Should | `fedrua_paper.yaml` uses `reliability_mode: multi_signal` = entropy×BN×trust on a routed ensemble, **not** JS. `mutual_information` is the generalized JS `H(p̄)−mean H(p_k)` | **S** | The "canonical" YAML runs a different reliability rule from Eq. reliability | paper_v1 implements Eq. reliability/single-expert/trust directly |
| 8 | Should | Teacher logits are masked to each teacher's observed classes (`_mask_unobserved_teacher_logits`); the paper uses the full label vocabulary | **S** | Softmax/entropy/JS/KL are computed on a different support | paper_v1 uses full-vocabulary teacher softmax |
| 9 | Should | Generator BN term: routed subsets, `MIN_BN_SAMPLES=16`, channel-normalized. Paper: the full mixed batch through every expert in ∪K_y, a raw layer sum | **S** | Different statistic and scale | paper_v1 `L_stat` = mean_k d_k(full batch) |
| 10 | Should | Local loss is concatenated CE; the paper has separately averaged real and replay terms with λ_rep=1 | **S** | The replay ratio changes the effective loss weight | `local_loss_reduction: separate` |
| 11 | Should | Classifier replay is Adam, one pass, `args.batch_size` (the local batch size), CE on logits/T (T=2) in reliability modes. Paper: SGD momentum 0.9, lr 1e-3, batch 128, 50 epochs, plain CE | **S** | Different optimizer, budget and loss | `classifier_optimizer: sgd`, `paper_classifier_epochs: 50`, class-structured batches of 8×16 |
| 12 | Should | Update-deviation trust is `max(floor, 1−div/median)`, measured against the **post**-aggregation global model at boundary time. Paper: `exp(−α[Δ−τ·median]_+)` against the round's pre-update reference | **S** | Different factor; with floor 0.25 most clients sit near the floor | `_record_update_deviation` at upload time; Eq. trust |
| 13 | Should | The generator is `AdvancedGenerator`: label embedding of dim `num_classes`, nz 256 for CIFAR-100, Sigmoid output, an extra 3×3 conv. Paper: z=100, embedding 128, Tanh, no extra conv. The non-CIFAR image size is hard-coded to 224 (the paper's ImageNet is 64×64) | **S** | Architecture differs from the description | **Kept as implemented** (documented deviation; the paper text must change) |
| 14 | Should | `ExponentialLR` is always constructed and stepped each local epoch; `learning_rate_decay: false` does not disable it | **S** | A schedule is present unless γ=1 | `learning_rate_decay_gamma: 1.0` |
| 15 | Should | YAML keys are silently accepted; `g_lr`, `nz`, `latent_dim` have no effect on OursV2 | **S** | Configs can claim settings that never ran | Runner records `unconsumed_config_keys`; `strict_config_keys: true` rejects them in new matrices |
| 16 | Nice | Local batches of size 1 crash train-mode BN at ResNet-18 layer4 (1×1 spatial); this occurs under Dirichlet allocations | **H** (arithmetic; no crash reproduced) | Run failure | Skip batches with <2 samples |
| 17 | Nice | `main.py` overwrote `CUDA_VISIBLE_DEVICES` | **S** | Explicit device selection lost | `setdefault` |
| 18 | Info | Under client-specific group orders with K=20 and T=5, almost every group is current for ~4 clients at every stage: real data for every class stay resident somewhere throughout (xHuE W4) | **S** (protocol arithmetic; per-run exposure logs pending) | Forgetting reflects replay and continued real training jointly | Auxiliary `order: shared` protocol supported by `make_fcl_protocol.py` |

## Ownership and lifetime
- `global_model`: replaced by a new object every round (`deepcopy`). Any long-lived reference (optimizers, hooks) goes stale. paper_v1 rebinds `optimizer_c` at each consolidation.
- Teachers: deep copies in `client_info_dict`, rebuilt every round, so the cache entries are the latest snapshots. In paper_v1 they are put in eval mode with `requires_grad=False`. `global_model.requires_grad` is turned off during generator consolidation and restored afterwards (test: `test_generator_step_freezes_teachers...`).
- Generator: one server object; clients deep-copy it (eval, no grad) when the version changes (`boundary_versioned`).
- Eligibility `K_y` = clients whose `classes_so_far` contains y. This is real-data exposure only; synthetic replay never adds labels.

## Coordinates, vocabulary, losses (fedrua_corrected_v1)
- Real images: `ToPILImage → crop/flip/jitter → ToTensor → Normalize(CIFAR-100 μ,σ)`, applied once. Generated images: `Sigmoid` → [0,1] → `NormalizeLayer` (same μ,σ), applied once. FGSM works in pixel space through μ,σ.
- Prediction vocabulary: all 100 labels for teachers and the student. Replay labels: C_use = seen labels with |K_y|>0.
- Reductions: generator `mean_i r_i/|K_y| Σ_k CE` and `mean_i r_i/|K_y| Σ_k KL(p_k‖p_θ)` (gradients through p_k and p_θ into x̂; parameters frozen), `+0.1·mean_k d_k(X̂)`. Classifier: `mean_i r_i[CE + 0.5 g CE_adv]`. No division by Σr.

## Baseline identity (not yet resolved)
| Name in paper | Local adapter | Status |
|---|---|---|
| DGR-FCL | `serverdgr.py` / `clientdgr.py`: conditional CNN generator replay | **Unverified**; not shown to be the cited diffusion method. Official source not yet pinned |
| TARGET | `servertarget.py` / `clienttarget.py` | Unverified against official code |
| FedCIL | `serverfedcil.py` / `clientfedcil.py` | Unverified |
| CAN | no adapter found by name | **Blocked** |

Not checked yet: baseline aggregation paths (#1 analogues), async/partial-participation paths, ImageNet loader (no data on host), heterogeneous-model distillation paths.

## Executed data audit (seed 0; `evidence/data_audit/sample_identity_seed0.txt`)
Run through the real loader (`read_client_data_FCL_cifar100`, `partitioned_normalized`) for all 20 clients × 5 tasks:
per-client class counts equal `train_assign.npy` exactly (0 mismatches) under both IID and Dirichlet α=0.1. Every
training image index is owned by exactly one client. Hash-level checks found 5 duplicate (class, pixel-hash) pairs
and 10 train/test identical images, which match exactly the pixel-identical duplicates present in the official
CIFAR-100 data (5 within-class train duplicates, 10 train/test identical images). They are dataset properties, not
allocation errors. Each client's test shards cover 9,998 distinct test images (10,000 minus duplicates).
