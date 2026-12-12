# FedDMS baseline registry

Last updated: 2026-12-12 (Checkpoint 2 recovery). Status values: `EXISTING_VERIFIED`, `IMPLEMENTED_VERIFIED`, `IMPLEMENTED_PENDING_VALIDATION`, `BLOCKED`, `NOT_APPLICABLE`.

Common protocol (where a method's assumptions allow): CIFAR-100, ResNet-18, K = 20, T = 5, cpt 20, shared order, Dir 0.5 / 0.1 / IID, full participation, n_train = 450, explicit single-global-model evaluation.

Memory tags:
- **data-free**: no real samples or real-derived inputs are stored or uploaded;
- **real-exemplar**: real samples are kept on clients;
- **other-memory**: class statistics or real-initialised surrogates.

Paper availability and implementation availability are recorded separately. No method below has an official code release that could be checked.

## Summary
| ID | Method | Memory | Paper | Official code | Fits main (data-free) table | Status |
|---|---|---|---|---|---|---|
| B01 | FedAvg, no replay | none | — | — | yes | IMPLEMENTED_PENDING_VALIDATION |
| A01 | Uniform generative replay | data-free | — | — | yes | IMPLEMENTED_VERIFIED (equivalence anchor) |
| B03 | A01 + C1 KD | data-free | — | — | yes | IMPLEMENTED_PENDING_VALIDATION |
| B02 | FedLwF | none | not re-audited | — | yes | IMPLEMENTED_PENDING_VALIDATION (existing, unaudited) |
| B04 | AF-FCL (`PreciseFCL`) | data-free (flow model) | not re-audited | — | yes | IMPLEMENTED_PENDING_VALIDATION (existing; fails in pin harness) |
| B05 | DGR-FCL (`FedDGR`) | data-free | identity unverified | — | yes | IMPLEMENTED_PENDING_VALIDATION (existing, unaudited) |
| B06 | TARGET | data-free | not re-audited | — | yes | IMPLEMENTED_PENDING_VALIDATION (existing, unaudited) |
| B07 | LANDER | data-free + pretrained text encoder | not re-audited | — | depends on the text encoder | IMPLEMENTED_PENDING_VALIDATION (existing, not registered) |
| B08 | MFCL | data-free | not re-audited | — | yes | IMPLEMENTED_PENDING_VALIDATION (existing; fails in pin harness) |
| B09 | CAN | data-free | **read (main text)**; appendix not obtained | **none** (README only, no license) | yes | BLOCKED (underspecified until the appendix is read) |
| B10 | FeDMRA | **real-exemplar** | **read** | none found | **no** | NOT_APPLICABLE to the data-free table; optional real-exemplar reference (researcher decision) |
| B11 | ReSCENE | **other-memory** (real-initialised surrogates uploaded) | **read** | none found | **no** (unless its noise-initialised DP variant is chosen) | NOT_APPLICABLE to the data-free table; optional reference (researcher decision) |
| B12a/b | PRO / PRO-MAX | other-memory (class feature statistics) | **read (main + App. C/D)** | none found | closest compatible competitor, but needs a shared SSL warm-up | IMPLEMENTED_PENDING_VALIDATION (code + unit tests; 4 unspecified keys + warm-up decision; real-data smoke pending) |
| B13 (candidate) | FedCBDR | **real-exemplar** | **read (main)** | none found (supplement zip not opened) | **no** | NOT_APPLICABLE to the data-free table; candidate real-exemplar reference |
| A02–A08, Ours | FedDMS controls | data-free | — | — | yes | not implemented (Phase 4/6) |

## Foundational / clean-framework entries
**B01 / A01 / B03.** Location: `system/flcore/servers/server_genreplay.py`, `system/flcore/clients/client_genreplay.py`, `system/flcore/common/*`.
- **A01:** bit-exact with the historical C0 control (`tests/test_feddms_parity.py`).
- **B03:**
  - implements C1 exactly as specified: CE + λ_KD·KL(q_y‖p_g), T = 1, λ_KD = 1, q_y the uniform mean softmax over the class-eligible final uploads, CE-only fallback rows logged (`consolidation.py`);
  - `tests/test_feddms_methods.py` checks that λ = 0 reproduces A01 and that the KD term is applied;
  - first full run: R1 of the Checkpoint 2 recovery.
- **Known property inherited from the historical code (not a deviation from the parity anchor):** the generator batch is `min(#seen classes, 128)`, one distinct class per sample, so the configured 128 is never reached at T = 5 (20 to 100). See `FEDDMS_CHECKPOINT2_RECOVERY.md`.
- Configs: `configs/feddms_v1/a01_dir05_diag.yaml`, `configs/feddms_v1/recovery_r*_b03.yaml`.

## External baselines (audit notes)

### B09 CAN: Clients As Navigators for Generative Replay in FCL
- **Citation:** Rong, Zhang, He, Ye. ICML 2025, PMLR 267. OpenReview `lvkVhZ776k`.
- **Code:** https://github.com/XuankunRong/CAN holds a README and a figure only (2 commits), with no code and no LICENSE.
- **Read:** the main text, through a full-text mirror; OpenReview blocks automated access.
- **Method** (generative replay, synthetic buffer, server-side generator):
  1. **Expertise map:** e_y = argmax_c Acc(c, y) over client models (Eq. 2).
  2. **Generator loss:** L_G = (1−λ)·L_nav + λ·L_gap. L_nav is the CE of the expert e_y on G(z_y). L_gap = −E[1_Π·KL(f_Π‖f_S)], with a reference model Π trained only on synthetic data and S the server model (Eqs. 3–5).
  3. **Forgetting profile:** clients first train τ iterations on a uniform buffer B. Then w_c^t = 1/max(Acc_c^t, ε), and the buffer is re-split per client and task ∝ w_c^t (Eqs. 6–8).
  4. **Client loss:** α_new·CE(D_c) + α_pre·KL on B_c (Eq. 9).
  5. Buffer sizes in the paper: 500–1,250 (CIFAR-100).
- **Blockers:**
  - (a) the hyperparameters λ, τ, ε, α_new / α_pre and the generator settings are in Appendix A.3, which wasn't obtained;
  - (b) the main text doesn't say **on what data** Acc(c, y) (the expertise map) and Acc_c^t (the forgetting profile) are measured. Eq. 4 even says "on the test set". In our protocol no real data may be used for this on the server, so a choice is needed.
- **Compatibility:** data-free, FCIL, single global model. It fits the main table once (a) and (b) are settled. If (b) has to be chosen by us, the method must be labelled **CAN-adapted**.
- **Next step:** Jackson downloads the PMLR PDF with supplement through a browser.

### B10 FeDMRA: Federated Incremental Learning with Dynamic Memory Replay Allocation
- **Citation:** Wang, Xiang, Du. arXiv 2603.28455 (30 Mar 2026). Read in full via arXiv.
- **Code:** no link in the paper.
- **Method:**
  - clients keep **real exemplar sets**, selected by gradient norm through a Re-Fed-style personal information model (Eq. 9);
  - the server splits a global memory M across clients ∝ (model-update deviation b_c + sample-share index d_c) (Eqs. 5–7), then across classes with a local/global mix a (Eq. 8);
  - clients add L_MG (δ = 0.1) and L_KL distillation from the global model;
  - experiments: medical WBC datasets at 224 px, ResNet-18, Adam 3e-3, M = 1200, m_max = 400.
- **Compatibility:** stores raw samples, so it is **incompatible with the exemplar-free main comparison**.
- **Relevance:** its client-level memory *allocation* idea is conceptually adjacent to FedDMS stewardship. Cite it in the novelty discussion.
- **Options (researcher decision):**
  - (i) exclude it from the main table and cite it;
  - (ii) run it as a tagged real-exemplar reference;
  - (iii) "FeDMRA-adapted", applying its allocation rule to a synthetic replay budget. That would be a new method, not FeDMRA.

### B11 ReSCENE: Server-Side Surrogate Replay for FCIL
- **Citation:** Kang, Tu, Lee. arXiv 2609.38833 v2 (23 Nov 2026). Read via arXiv.
- **Code:** no link in the paper.
- **Method:**
  - clients upload per-class condensed surrogates (distribution matching, **initialised from real images**; IPC 10, 25 steps, lr 1.0, ρ = 5) instead of model updates;
  - the server trains the global model on the buffers of earlier tasks plus the current pool (E_srv = 100 epochs per round, SGD 0.01 cosine), with square-root class sampling (α = 0.5) and logit adjustment (τ = 1);
  - temporal herding (λ = 0.75, B = 1000 per class).
- **Compatibility:** surrogates derived from real data leave the clients and are stored on the server, and there is no client-side model training. That is a different memory and communication paradigm from ours. **Not data-free.** Its DP variant (noise-initialised surrogates, DP-SGD) is closer but still uploads data-derived images.
- **Implementability:** fully specified in App. A, so it can be implemented from the specification as a tagged other-memory reference if the researcher wants it.

### B12 PRO / PRO-MAX: Projected Rehearsal Orchestration
- **Citation:** Nguyen, Doan, Nguyen, Le-Phuoc, Wong. arXiv 2606.15695 (14 Jun 2026). Main text and App. A/C read.
- **Code:** no link in the paper.
- **Method:**
  - the server keeps class-level feature statistics (means, second moments, radii, counts) in the base space;
  - clients sample old pseudo-features ũ = μ + γσ⊙ε and insert them **before an adapter** a_ψ, then train the classifier on class-balanced current and pseudo-old features;
  - the encoder is updated only in early rounds of a task, then frozen;
  - proximal term and optional in-stream contrastive term;
  - PRO-MAX adds memory transport: clients estimate drift on a small cache of their own samples, and the server averages it with confidence weights.
- **Protocol requirement:** a **shared federated in-domain self-supervised warm-up applied to all methods**. That changes our protocol, which has no warm-up.
- **Compatibility:**
  - no exemplars and no generator, single global model, FCIL; memory tag other-memory;
  - closest exemplar-free competitor;
  - "calibration subset" in PRO-MAX means clients' own samples, not our held-out rows 450–499.
- **Blockers:** the warm-up decision (warm up all methods, or run "PRO-adapted" without it), plus reading App. D/E (γ, λ_prox, plasticity rounds, adapter size, warm-up length).
- **Implementation (2026-12-12):**
  - files: `system/flcore/servers/server_pro.py`, `system/flcore/clients/client_pro.py`, configs `configs/feddms_v1/b12a_pro_dir05.yaml` and `b12b_promax_dir05.yaml`. Built on the clean framework's B01 path (generator off), so it shares the common protocol, its checks and global evaluation.
  - App. D values used: 2 plastic rounds, λ_prox = 1e-2, λ_aux = 0.05 (NT-Xent, τ = 0.5), γ = 0.10, 20 pseudo-features per old class per epoch, PRO-MAX cache 128 and K = 5. Memory is refreshed at each task end with σ² = max(m − μ², ε).
  - **Unspecified in the paper; required config keys left `null`:** adapter widths, fit/rehearsal epoch split, aux projection head, PRO-MAX τ_u.
  - **Implementation choices (to be listed as deviations if kept):**
    - the second view for NT-Xent is a tensor crop (pad 4) + flip;
    - fresh optimiser per local phase, using the common protocol's client optimiser (Adam 1e-3) rather than the paper's SGD 0.05;
    - a frozen base also keeps BN in eval mode;
    - ε constants: variance floor 1e-8, transport 1e-12.
  - The shared warm-up is not implemented (`pro_warmup_rounds` must be 0).
  - **Tests (`tests/test_pro.py`):** Eq. 8 transport known answer; NT-Xent sanity; Eq. 7 memory equals the pooled feature mean; the base (parameters and BN buffers) is untouched after the plastic rounds; PRO and PRO-MAX run end to end with global evaluation.

### B13 (candidate) FedCBDR: Class-wise Balancing Data Replay for FCIL
- **Citation:** Qi, Tang, Meng, Yu, Li, Meng. NeurIPS 2025 (DOI 10.52202/085713-4863). Main PDF read.
- **Code:** no link in the paper or on the abstract page. The supplement zip was not opened.
- **Method:**
  - each client keeps a **real-sample buffer** (M = 1000 for CIFAR-100 with 5 tasks);
  - the server reconstructs global pseudo-features from client features via inverse SVD, runs SVD, and samples exemplar indices by leverage scores so the union of buffers is class-balanced;
  - task-aware temperature scaling: τ_old ∈ {0.8, 0.9}, τ_new ∈ {1.1, 1.2}, w_old ∈ {1.1–1.4}, w_new ∈ {0.7–0.9};
  - experiments: K = 5, E = 2, batch 128, 100 rounds per task, ResNet-18.
- **Compatibility:** real-exemplar, so it is **not compatible with the data-free main table**. Candidate main baseline only in a separate real-exemplar reference group (researcher decision).

## Still to audit (from the master prompt)
FedAGC, MAS, GEM / A-GEM, CCVR, C²Prompt: not started. Existing repo baselines B02 and B04–B08 still need a line-by-line audit. AF-FCL, FedCIL and MFCL already fail in the synthetic pin harness (`tests/fixtures/baseline_pins.json`).

## Decisions needed from the researcher
1. Main-table scope: the strictly data-free comparison would contain only CAN and the existing generative baselines. The other options:
   - add a separately tagged real-exemplar group (FeDMRA, FedCBDR);
   - add an other-memory group (ReSCENE, PRO).
2. PRO warm-up: apply a shared SSL warm-up to every method, or run PRO-adapted without warm-up.
3. CAN: obtain the appendix. Then decide what data the server may use for the expertise map and forgetting profile.
