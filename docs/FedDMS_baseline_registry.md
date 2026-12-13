# FedDMS baseline registry

Last updated: 2026-12-12 (baseline programme). Status values: `EXISTING_VERIFIED`, `IMPLEMENTED_VERIFIED`, `IMPLEMENTED_PENDING_VALIDATION`, `BLOCKED`, `NOT_APPLICABLE`.

`IMPLEMENTED_PENDING_VALIDATION` means: code + unit tests with known answers + a CPU end-to-end run on the synthetic world, and the config passes the protocol validator. **No baseline other than A01 has a real-data CIFAR-100 run yet**; that is the validation step (GPU, one job at a time), and its numbers are not part of this registry.

Common protocol: CIFAR-100, ResNet-18 (random init), K = 20, T = 5, cpt 20, shared order, Dir 0.5 / 0.1 / IID, full participation, 5 rounds per task, 5 local epochs, Adam 1e-3, batch 64, n_train = 450 (rows 450–499 calibration, 500–599 test), explicit single-global-model evaluation (`GlobalEvaluator`). External methods keep their own mechanism and method hyperparameters; values a paper does not give are config keys **without code defaults** (the run refuses a missing key), set in the method's config with a `CHOICE` comment and listed below.

Memory tags:
- **data-free**: no real samples or real-derived inputs are stored or uploaded;
- **real-exemplar**: real samples are kept on clients;
- **other-memory**: class statistics or real-initialised surrogates.

**Decisions recorded 2026-12-12** (the researcher accepted the recommendations):
1. Main table = data-free methods + B01/B02. A separate **reference table** holds the real-exemplar group (FeDMRA, FedCBDR) and the other-memory group (ReSCENE, PRO / PRO-MAX).
2. PRO's shared SSL warm-up is a framework-wide protocol switch (`ssl_warmup_rounds`), **off in the main table for every method**; a sensitivity row (PRO, A01, B03 with 20 warm-up rounds) uses it.
3. Unspecified values are set to the documented choices below; each is a deviation to report.
4. CAN's expertise map and forgetting profile use client-side data only (see B09).

## Summary
| ID | Method | Memory | Table | Paper read | Official code | Status |
|---|---|---|---|---|---|---|
| B01 | FedAvg, no replay | none | main | — | — | IMPLEMENTED_PENDING_VALIDATION |
| A01 | Uniform generative replay | data-free | main | — | — | IMPLEMENTED_VERIFIED (bit-exact anchor) |
| B03 | A01 + C1 KD | data-free | main | — | — | IMPLEMENTED_PENDING_VALIDATION (R1/R2 runs: gate fails, see recovery report) |
| B02 | FedLwF | none | main | not re-audited | — | IMPLEMENTED_PENDING_VALIDATION (existing code, common-protocol hookup) |
| B04 | AF-FCL (`PreciseFCL`) | data-free | main | not re-audited | — | IMPLEMENTED_PENDING_VALIDATION (existing code; GPU-only: hard-coded `.cuda()`) |
| B05 | DGR-FCL (`FedDGR`) | data-free | main | identity unverified | — | IMPLEMENTED_PENDING_VALIDATION (existing code) |
| B06 | TARGET | data-free | main | not re-audited | — | IMPLEMENTED_PENDING_VALIDATION (existing code; synthetic folder made per run) |
| B07 | LANDER | data-free + fixed label-text embeddings (CLIP text) | main | full (CVPR 2024) + official code | github.com/tmtuan1307/lander (no license) | IMPLEMENTED_PENDING_VALIDATION (re-implemented on the clean framework) |
| B08 | MFCL | data-free | main | not re-audited | — | see B08 below |
| B09 | CAN | data-free | main | **main text + App. A (PMLR PDF)** | none (README only, no license) | IMPLEMENTED_PENDING_VALIDATION (**CAN-adapted**: expertise data, see B09) |
| B10 | FeDMRA | real-exemplar | reference | full (arXiv) | none | IMPLEMENTED_PENDING_VALIDATION |
| B11 | ReSCENE | other-memory (real-initialised surrogates uploaded) | reference | main + App. A/D/F | none | IMPLEMENTED_PENDING_VALIDATION |
| B12a/b | PRO / PRO-MAX | other-memory (class feature statistics) | reference | main + App. C/D | none | IMPLEMENTED_PENDING_VALIDATION |
| B13 | FedCBDR | real-exemplar | reference | full (NeurIPS LaTeX source) | none | IMPLEMENTED_PENDING_VALIDATION |
| — | FedCIL (not in the 12) | data-free | — | — | — | runs again after a bug fix (generator input width) |
| A02 | Centralized frozen-probe KD | data-free + frozen probe targets | screening | addendum / Round 3 | `server_feddms.py` (`feddms_transfer: probe`) | IMPLEMENTED_PENDING_VALIDATION |
| A03 | Centralized margin projection (M) | data-free + probes | screening | addendum / Round 2-3 | `server_feddms.py` (margin, global) | IMPLEMENTED_PENDING_VALIDATION |
| A04 | Centralized KL projection (K) | data-free + probes | — | addendum / Round 2-3 | `server_feddms.py` (kl, global) | IMPLEMENTED; **solver cost flagged** (see FEDDMS_STAGE5_6_READY.md) |
| A05 | Uniform personalized projection | data-free + probes | screening | addendum | `server_feddms.py` (uniform, margin, personalized) | IMPLEMENTED_PENDING_VALIDATION |
| A06 | Partitioned replay only (= F10) | data-free + probes | factorial | addendum | `server_feddms.py` (conflict, partitioned) | IMPLEMENTED_PENDING_VALIDATION |
| A07 | Random stewardship + partitioned replay | data-free + probes | screening | addendum / Round 3 | `server_feddms.py` (random, margin, partitioned) | IMPLEMENTED_PENDING_VALIDATION |
| A08 | Conflict-aware projection, uniform replay (= F01) | data-free + probes | factorial | addendum | `server_feddms.py` (conflict, margin) | IMPLEMENTED_PENDING_VALIDATION |
| Ours | FedDMS (= F11) | data-free + probes | main | addendum / Round 3 | `server_feddms.py` (conflict, margin, partitioned, steward) | IMPLEMENTED_PENDING_VALIDATION |

Tests: `tests/test_pro.py` (6), `tests/test_can.py` (5), `tests/test_lander.py` (6), `tests/test_reference_baselines.py` (7), `tests/test_legacy_protocol.py` (4), baseline pins `tests/test_baseline_pinning.py` (17). Configs: `configs/feddms_v1/b{02,04,05,06,07,08,09,10,11,12a,12b,13}_*_dir05.yaml`, all accepted by `flcore.common.protocol.validate`.

## Foundational / clean-framework entries
**B01 / A01 / B03.** `system/flcore/servers/server_genreplay.py`, `system/flcore/clients/client_genreplay.py`, `system/flcore/common/*`.
- **A01:** bit-exact with the historical C0 control (`tests/test_feddms_parity.py`).
- **B03:** C1 exactly as specified: CE + λ_KD·KL(q_y‖p_g), T = 1, λ_KD = 1, q_y the uniform mean softmax over the class-eligible final uploads (`consolidation.py`); `tests/test_feddms_methods.py`.
- Known inherited property: generator batch = `min(#seen classes, 128)` (20 to 100 at T = 5).
- Framework hooks added for the baselines (parity test unchanged): `_prepare_client` (per-client state before local training), `server_boundary_step` (server work at a boundary), `ssl_warmup_rounds` (shared warm-up switch, `flcore/common/ssl.py`).

## Existing repo baselines under the common protocol (B02, B04–B08)
`common_protocol: true` (`system/flcore/common/legacy_protocol.py`): the run passes the protocol validator (the BN-buffer rule is not imposed, each method keeps its own aggregation), records run hashes, and gets the same global evaluation: the first `client.next_task` call of task t evaluates the global model at the end of task t − 1, and the end of `train()` evaluates the last task. `tests/test_legacy_protocol.py` checks that this adds one row per task and leaves the final model and RNG digests **identical** (FedLwF, FedDGR, TARGET, FedCIL). Method hyperparameters are the historical ones hard-coded in each baseline. The line-by-line paper audit of these implementations is still open.
- **Configs (2026-12-12):** each holds the common protocol + `common_protocol: true` + the method's historical hyperparameters (`tests/fixtures/baseline_hparams/<name>.json`). A01-only keys were removed (they leaked: FedDGR reads `g_steps` through `getattr`, and would have used A01's 500 instead of its 100). `bn_buffer_policy: fedavg_buffers` is kept as a **protocol** choice for every method using the base aggregation: the historical default (`params_only`) leaves the global model with the first upload's BN statistics, which would handicap these methods under single-global-model evaluation. Pins use the historical setting, so they are unaffected.
- Run artefacts match the clean methods: `global_eval.jsonl`, `global_summary.json`, `run_manifest.json`, `run_summary.json` (read by `scripts/feddms_stats.py` and the matrix runner).
- **B04 AF-FCL:** uses its own model `AFFCLModel` (ResNet-18 + CBAM backbone, conditional normalizing flow over 512-d features), part of the method; deviation from the shared plain ResNet-18 to be reported. Historical flow/KD weights (k_loss_flow 0.5, k_kd_last_cls 0.2, k_kd_feature 0.5, k_kd_output 0.1, k_flow_lastflow 0.1, flow_lr 5e-3, flow_epoch 5, …); learning rate is the common Adam 1e-3 (historical 1e-2). **Two repo defects behind switches (historical default kept, pins unchanged):** the client loop trained ONE batch per "local epoch" (`affcl_full_epochs: true` = full passes, as the protocol requires); `aggregate_parameters_affcl` averaged parameters only, so the global model kept its initial BN running statistics and predicted uniformly (its own global accuracy was 0.0 while clients reached 7.8%); it now follows `bn_buffer_policy`, and `set_parameters_precise` copies buffers under the same policy. The shared evaluator calls `.classifier` (AFFCLModel has no `forward`). **Audit flag:** with both fixes the GPU smoke global model is still near chance (0.051 on task 0) while clients average 7.8%; check the seed-0 run before trusting it. Crashes on CPU only (`.cuda()` in `serveraffcl.py:151`, `AFFCL_models.py:215,259`); GPU only. Not changed.
- **B05 FedDGR:** historical generator values (g_lr 0.01, g_steps 100, kd 0.5, bn 1, oh 1, adv 0, nz 256). The per-round `send_models()` was commented out, so clients never received the FedAvg model inside a task; `dgr_round_sync: true` restores the broadcast (default off = historical). Debug images moved from the repo-relative `output_feddgr/` into the run folder. **Audit flag:** the end-of-task server classifier is trained on generator samples only; in smoke runs the global model scored 0.0 on task 0.
- **B06 TARGET:** wrote synthetic PNGs to the repo-relative `dataset/synthetic_data` and deleted that folder at every start (concurrent runs would clobber each other). Now `<save_folder>/synthetic_data`; numbers unchanged (pins).
- **B07 LANDER:** the old `severLander.py` / `clientLANDER.py` were a non-functional stub (no generator, no task loop, missing text-encoder module) and were removed; LANDER is now re-implemented on the clean framework (see the B07 section below).
- **B08 MFCL:** crashed at task 1 (`num_classes // args.nt` with `nt` unset in config runs). Fixing it exposed a label bug: synthetic labels were `argmax(z[:, :q])`, i.e. raw class ids 0..q−1, wrong under any shuffled class order. The server now keeps the classes in discovery order and maps noise dimension j to the j-th discovered class (server and client). Pin re-recorded; the evaluation hook now attaches to `client.train` because MFCL never calls `next_task`. **Audit flag:** in GPU smoke runs MFCL never predicts the current task's classes from task 1 on (new-task accuracy 0.0). The KD term is ‖W(F_t(x̃)) − W(F_{t−1}(x̃))‖² summed over the batch and all logits (weight 1, unnormalised), which likely dominates the CE; whether the paper averages it is unchecked. Code unchanged.
- **FedCIL (outside the 12):** `Generator_CIFAR.fc1` was `Linear(100, 384)` while CIFAR-100 noise is 110-d (100-d one-hot + 10); it crashed on any device. Fixed to `Linear(z_size, 384)`; pin re-recorded.

## External baselines

### B07 LANDER: Label Text Centered Data-Free Knowledge Transfer
- **Citation:** Tran, Le, Le, Harandi, Phung. CVPR 2024, arXiv 2403.14101. Read: main text + appendix; official code (`methods/lander.py`, `methods/generator.py`, `convs/resnet.py`, `main.py` defaults) read in full. The repository has no LICENSE, so nothing was copied; this is a re-implementation.
- **Files:** `system/flcore/servers/server_lander.py`, `system/flcore/clients/client_lander.py`, `configs/feddms_v1/b07_lander_dir05.yaml`, `assets/lander/cifar100_clip_vitb32.{npy,json}`, `tests/test_lander.py`.
- **Label-text embeddings:** CLIP ViT-B/32 text tower (`openai/clip-vit-base-patch32`, commit 3d74acf, safetensors), prompt "A photo of a {class}." (paper Sec. 5.4: CLIP, prompt P2), `get_text_features` (projected, not normalised), 100×512 float32, CIFAR-100 fine-label order. Computed once in a throw-away venv (the `feddms` env was not changed); the `.npy` is loaded with `allow_pickle=False` and its sha256 is checked against the provenance JSON. The official repo ships pickles; they were not used.
- **Implemented (paper + official code):** projector W = `model.mapping` (512→512, averaged by FedAvg); Bounding Loss relu(MSE(Wf, e_y) − r), r = 0.015, λ_ltc = 5; task 0: CE + λ_ltc·B; task t: cur·(CE over the current task's logits + λ_ltc·B) + pre·(KD at τ = 2 on old-class logits + feature MSE to the previous global model) with one synthetic batch per real batch; cur/pre with α_cur 0.2, α_pre 0.4. Server, at every boundary but the last: NLGenerator (LTE → BN1d → noisy Linear groups of 10 labels, re-initialised every round → conv decoder), learnable mean/std (lr 0.01), Adam 2e-3, batch 256 over the seen classes, 40 + 10 warm-up rounds of 40 steps, L = bn·L_bn (momentum 0.9) + 0.5·CE + adv·L_adv + 5·B; student Q (official weight_init) 50 steps SGD 0.1 with KL(T = 20) + 5·feature MSE; pool of the lowest-loss batch per round, capped at 10,000, only the latest pool kept.
- **Incremental head:** the official classifier grows at each task (old units copied, new units fresh); here the 100-way head masks classes not seen yet (`SeenHead`, set from the shared class order at each task), so unseen units get no gradient and never win the evaluator's argmax. Without it (first version) task-0 CE over all 100 logits pushed future-class logits down and the current-task-only CE of later tasks never lifted them: new tasks scored exactly 0.0 (GPU smoke, 5 rounds/task).
- **Choices / deviations:** the common protocol replaces the paper's (5 clients, 100 rounds, 2 local epochs, SGD 0.04 cosine, batch 128); cur/pre use the official code's class counts (all seen classes), which differ from Eq. 7's per-task counts; L_adv mask follows the code (agreement, `==`) where Eq. 14 states disagreement; synthetic images are kept in memory (fp16, quantised to uint8 like the official PNGs) and augmented with reflect-padded crop + flip (official: zero padding); the official end-of-task reload of the lowest-training-loss round is not used (paper does not mention it; the common protocol evaluates the last round).
- **Tests:** stored embeddings match their provenance, tampered file rejected, Bounding Loss and KD known answers, cur/pre formula, generator shape and noisy-layer re-init, end-to-end (W averaged, pool in [0, 1] and capped, old/new class split).

### B09 CAN: Clients As Navigators (CAN-adapted)
- **Citation:** Rong, Zhang, He, Ye. ICML 2025, PMLR 267:52025–52040. Read: main text and App. A from the PMLR PDF (with appendix).
- **Code:** https://github.com/XuankunRong/CAN: README and figure only, no LICENSE.
- **Files:** `system/flcore/servers/server_can.py`, `system/flcore/clients/client_can.py`, `configs/feddms_v1/b09_can_dir05.yaml`.
- **Implemented (paper):** expertise map (Eq. 2); generator of Table 4 (Linear+BN1d, three spectral-norm convs, Sigmoid→BN2d, nz = 256), new per task on that task's classes, Adam 2e-3, synthesis batch 256; L_G = (1 − λ)·L_nav + λ·L_gap with λ = 0.67 (Table 7); reference model Π trained only on synthetic data; forgetting profiling with τ = 20 iterations and w = 1/max(Acc, ε) (Eqs. 6–8); client loss α_new·CE + α_pre·KL with R-DFCIL scaling (Eqs. 9, 13, 14); buffer 1,250 (Table 1 headline).
- **Deviations / choices:**
  - Acc(c, y) for the expertise map: each client's accuracy on **its own training data** (the paper says "test set", which our protocol forbids); Acc_c^t for profiling: on the client's buffer samples of task t (clients hold no old real data); the profiling copy is discarded.
  - Label conditioning φ(y) = z + learned embedding (paper: "z_y ← φ(y)", unspecified).
  - Not given in the paper, taken from the TARGET/LANDER lineage CAN builds on: 30 synthesis rounds × 80 generator steps, Π trained after 20 warm-up rounds with 50 KD steps (T = 20, SGD 2e-3); client KL temperature 2; ε = 1e-3; base α factors 1.
  - The common protocol replaces the paper's (5 clients, 100 rounds, 2 local epochs, batch 128).
- **Tests:** Eq. 13–14 known answer; largest-remainder allocation and Eq. 7–8 shares; L_gap only where Π is correct; Table 4 output shape and three spectral norms; end-to-end (pools hold only their task's classes, profiled buffers sum to |B|).

### B10 FeDMRA (reference table, real exemplars)
- **Citation:** Wang, Xiang, Du. arXiv 2603.28455. Read in full (incl. Algorithms 1–2, App. C).
- **Files:** `system/flcore/servers/server_exemplar.py`, `system/flcore/clients/client_exemplar.py`, `configs/feddms_v1/b10_fedmra_dir05.yaml`.
- **Implemented:** at each task end the server splits the global budget M over clients ∝ b_c + d_c (Eq. 5: L2 norm of w_c − w_g at task start; Eq. 6: class-share index), clipped to [m_min, m_max] (Eq. 4), then over each client's classes with Eq. 8; each client rebuilds its cache from cache ∪ task data by Re-Fed gradient-norm selection (Eq. 9–10, proximal coefficient (1 − λ)/(2λ)); local loss CE + KL(global_{t−1}‖local) + δ·log(1 + ‖F(x)‖²) (Eq. 11–13), δ = 0.1, m_max = 400.
- **Choices:** M = 2,000 (same total real budget as FedCBDR); m_min = 0; a trailing PIM batch of one sample is merged into the previous batch (BatchNorm; every sample needs a score); a = 0.5; PIM settings from Re-Fed (λ 0.5, lr 0.01, 40 epochs, batch 64); the per-sample gradient norm is that of the last linear layer (closed form; `shortcut:` comment in code); Eq. 9's "+ q(λ)(v − w)" read as a proximal pull; KL from the previous-task global model (none in task 0); Eq. 8 applied over all classes the client holds (old classes use their recorded counts).
- **Tests:** head gradient norm equals autograd; end-to-end, total cache ≤ M, every exemplar is a training row of that client.

### B11 ReSCENE (reference table, other-memory)
- **Citation:** Kang, Tu, Lee. arXiv 2609.38833 v2. Read: main text, App. A, C, D.5, F.
- **Files:** `system/flcore/servers/server_rescene.py`, `configs/feddms_v1/b11_rescene_dir05.yaml`.
- **Implemented:** per round, clients condense each current class into IPC = 10 real-initialised surrogates by distribution matching (Eq. 1: mean feature + mean logit, 25 steps, image lr 1.0, parameters perturbed in a ball of radius 5) and do **no** model training; the server trains on B_{0:t−1} ∪ S_t for 100 epochs per round (SGD 0.01, cosine, momentum 0.9, wd 5e-4) with n_c^0.5 class sampling and logit adjustment τ = 1 (D.5); temporal herding (Eq. 2, λ = 0.75, B = 1,000 per class).
- **Choices:** image-SGD momentum 0.5 (FedDM); server batch 128; crop + flip on surrogates during server training; perturbation = Gaussian projected onto the ρ-ball (drawn on the GPU into one reused model copy); model in eval mode during condensation; herding on the GPU. The DP variant (noise init, DP-SGD) is not implemented.
- **Tests:** herding known answers; end-to-end, buffer per class ≤ B.

### B12a/b PRO / PRO-MAX (reference table, other-memory)
- **Citation:** Nguyen, Doan, Nguyen, Le-Phuoc, Wong. arXiv 2606.15695. Read: main text, App. C, D.
- **Files:** `system/flcore/servers/server_pro.py`, `system/flcore/clients/client_pro.py`, `system/flcore/common/ssl.py`, `configs/feddms_v1/b12a_pro_dir05.yaml`, `b12b_promax_dir05.yaml`.
- **Implemented (App. C/D):** controlled-plasticity fit (CE + λ_prox‖Π_r(Θ) − Π_r(Θ_g)‖², λ_prox = 1e-2, + λ_aux NT-Xent with λ_aux = 0.05 and τ = 0.5 while the base is unfrozen); base trainable only in the first 2 rounds of a task; class-balanced projected rehearsal before the adapter with ũ = μ + γσ⊙ε (γ = 0.10, 20 per old class per epoch), no proximal term; end-of-task memory refresh (Eq. 7); PRO-MAX transport with a 128-sample cache and K = 5 (Eq. 8–9).
- **Choices:** adapter one hidden layer of 512; aux head [512, 128]; fit and rehearsal epochs = local_epochs (5 each); τ_u² = median distance of the K neighbours (per class); fresh optimiser per local phase with the common Adam 1e-3 (paper: SGD 0.05); frozen base also keeps BN in eval; ε: variance floor 1e-8, transport 1e-12.
- **Warm-up:** `ssl_warmup_rounds` (SimCLR NT-Xent τ 0.5, head [512, 128], 1 local epoch per round, each client's **task-0 data only**, labels unused, FedAvg of the base; default 20 rounds for the sensitivity row, 0 in the main table).
- **Tests:** Eq. 8 known answer, median-bandwidth variant, weighted state averaging, NT-Xent sanity, Eq. 7 memory = pooled mean, base untouched after the plastic rounds, PRO and PRO-MAX (with warm-up) end to end.

### B13 FedCBDR (reference table, real exemplars)
- **Citation:** Qi et al., NeurIPS 2025. Read: full text (LaTeX source).
- **Files:** `system/flcore/servers/server_exemplar.py`, `system/flcore/clients/client_exemplar.py`, `configs/feddms_v1/b13_fedcbdr_dir05.yaml`.
- **Implemented:** at each task end, global-model features of every client's task data; leverage scores from the fp64 thin SVD of the stacked matrix (Eq. 3–5); one sampling distribution over all clients' samples (Eq. 6); N i.i.d. draws, the selected indices stay on their clients; task-aware temperature scaling with separate old/new averages (Eq. 9), (τ_old, τ_new, w_old, w_new) = (0.9, 1.1, 1.1, 0.9) (Sec. 5.6 best); task 0 plain CE.
- **Choices:** N = 500 per finished task (M = 2,000 after four tasks); duplicates from i.i.d. draws kept once; the unbiasedness weights 1/√(n_s·p) are not used in the loss (the paper does not say how they enter training); ISVD encryption is not simulated because it leaves the scores unchanged (test).
- **Tests:** ISVD-encrypted scores equal plain scores and sum to the rank; TTS known answer; end-to-end, exemplars are training rows.

## Additional audit (master prompt: "add only if necessary and compatible")
None is added; the reasons are recorded here. Identification is from the papers' abstracts and the standard literature; the full-text novelty reading stays with the researcher (master prompt item 9).
| Method | What it is | Verdict |
|---|---|---|
| MAS (Aljundi et al., ECCV 2018) | parameter-importance regularisation | not added: the regularisation family is covered by FedLwF (B02); no FCIL-specific mechanism |
| GEM / A-GEM (Lopez-Paz & Ranzato 2017; Chaudhry et al. 2019) | gradient projection against a real episodic memory | not added: real exemplars; the real-exemplar group already has FeDMRA and FedCBDR |
| CCVR (Luo et al., NeurIPS 2021) | classifier calibration from feature statistics in non-IID FL | not added: not continual; its feature-statistics idea is represented by PRO in the reference table |
| C²Prompt (NeurIPS 2025, OpenReview `pKqLOmF3Lf`) | prompt-based FCL on a pretrained ViT | NOT_APPLICABLE: pretrained backbone + prompts, not our randomly initialised ResNet-18 protocol |

FedAGC was removed from the audit list (researcher decision, 2026-12-12; no paper of that name was found).
