# FedDMS v2: math → code → test traceability

Each formula ID in `FedDMS_V2_MATHEMATICAL_FORMULATION.md` maps to the code that implements it and to the CPU tests in
`tests/test_feddms_v2.py` (numbered as in spec §21) that check it. Paths are relative to `system/flcore/`. Line numbers
are from commit `eabe315` and may drift.

| ID | Statement | Code | Tests |
|---|---|---|---|
| M1.1 | Memory state, manifest, Σm ≤ M_k | `feddms_v2/memory.py:27` `ExemplarMemory` (`counts`, `manifest_records`, `verify:126`) | 1, 3, 4 |
| M1.2 | Candidates = retained memory ∪ current-task rows only | `memory.py:57` `offer`; `clients/client_feddms_v2.py:94` `stage_candidates`, `:45` `load_train_data` guard | 6 |
| M1.3 | Irreversibility, seeded prefixes, no resurrection | `memory.py:75` `_order`, `:79` `apply` (`ResurrectionError`) | 5 |
| M1.4 | Fill rule, effective cap B̃ = min(B, ⌊M/m_min⌋) | `feddms_v2/assignment.py:42` `fill`, `:35` `class_budget` | 1, 8 |
| M1.5 | Constraints (cap, m_min, availability) | `assignment.py:243` `verify`, `:157` `_feasible_S` | 2, 11 |
| M1.6 | Phase I lexicographic: coverage ζ, then redundancy D | `assignment.py:65` `deficits`, `:92` `_milp`, `:130` `phase1` | 7, 8, 12 |
| M1.7 | Phase II objective J (competence, interference penalty) | `assignment.py:81` `client_value`, `:73` `pairwise_penalty`, `:143` `pinned_linear` | 10, 12 |
| M1.8 | Policies and solvers (uniform, random MILP, local search, exact) | `assignment.py:265` `solve`, `:161` `local_search`, `:218` `enumerate_exact` | 9, 10, 11, 12, 71 |
| M1.9 | Concentration statistics (descriptive) | `servers/server_feddms_v2.py:273` `update_memory` (report fields) | — (logged only) |
| G.1–G.2 | Per-class seen-softmax CE risk and analytic gradient | `feddms_v2/geometry.py:13` `softmax_seen`, `:19` `ce_grad`, `:35` `ce_loss`, `:44` `class_gradients` | 13 |
| G.3 | Cosine; undefined below τ_g = 1e−10 | `geometry.py:53` `cosine`, `:62` `interference` | 14, 15 |
| G.4 | Gram H_k symmetric PSD | `geometry.py:78` `gram` | 16 |
| G.5 | Competence | `geometry.py:84` `competence` | 19 (via summary) |
| G.6–G.7 | Leave-one-client-out reference and alignment | `geometry.py:91` `loo_alignment` | 17, 18 |
| G.8 | Information transmitted (summaries only, no raw data) | `client_feddms_v2.py:117` `geometry_summary`; `server_feddms_v2.py:323` `_geometry` (byte accounting) | 19, 20, 73 |
| L.1–L.2 | Active set A_k and masked CE | `feddms_v2/losses.py:17` `support_mask`, `:27` `masked_ce`; `client_feddms_v2.py:70` `support` | 21, 22, 23, 24 |
| L.3 | Separate new / replay means | `losses.py:35` `loss_terms`, `:53` `combine` | 25, 27 |
| L.4 | Replay exposure (per-batch draws, repeats) | `memory.py:138` `start_round`, `:142` `draw`; `client_feddms_v2.py:144` `_replay_batch` | 26 |
| L.5 | Optional KD = T² KL(teacher ‖ student) over C_old | `losses.py:35`; teacher = `last_copy` in `client_feddms_v2.py:51` `next_task` | 27, 28, 29, 30 |
| L.6 | Optional strict row freezing incl. Adam state | `losses.py:57` `RowFreezer` | 31 |
| A.1 | Backbone and BN via FedAvg; integer counters from first upload | `server_feddms_v2.py:178` `aggregate_parameters` → `servers/serverbase.py` | 40, 41 |
| A.2 | Historical rows: accepted stewards, β = m / Σm | `feddms_v2/aggregation.py:20` `aggregate_rows` | 32, 33, 34, 35 |
| A.3 | New rows weighted by n_new | `aggregation.py:20` | 36 |
| A.4 | Ordinary historical rows (FedAvg rows kept) | `aggregation.py:20` (`mode="ordinary"`) | 36, 39 |
| A.5 | Unseen rows: previous weight and bias restored; steward fallback logged | `aggregation.py:20` | 37, 39 |
| R.1–R.2 | Common frozen encoder, deterministic test-transform features | `client_feddms_v2.py:100` `_features`, `:135` `reconstruction_term` | 43, 44 |
| R.3 | Class/sample-balanced CE over all seen logits + μ/2 prox | `feddms_v2/reconstruction.py:64` `setup`, `:87` `objective` | 45, 48, 49, 50, 51 |
| R.4–R.5 | Distributed gradient = centralized gradient | `reconstruction.py:35` `ClientTerm.term`, `:137` `centralized` | 46, 47 |
| R.6 | L̂ bound, η = scale/L̂, monotone descent | `reconstruction.py:97` `reconstruct` | 52 |
| R.7 | Schedule (off / round / boundary / every_J); skip if C_rec = ∅ | `reconstruction.py:19` `due`; `server_feddms_v2.py:194` `reconstruct` | 53, 55 |
| R.8 | Reconstructed head is the global model; atomic commit; only free rows change | `server_feddms_v2.py:194`; `reconstruction.py:97` | 54, 56 |
| Q.1–Q.2 | Loss-QP and its dual (exact active set, Farkas) | `feddms_v2/projection.py:39` `loss_qp` | 57, 60, 65 |
| Q.3 | Two-objective closed form (r > 0 only) | `projection.py:67` `two_objective_closed` | 58, 59 |
| Q.4 | Restricted geometry | `projection.py:78` `restricted_gram` | 61 |
| Q.5 | Dual-QP assignment cost (optional, FedDMS-v2-QP) | `server_feddms_v2.py:323` `_geometry` → `loss_qp` | 78 (config gating) |
| Q.6 | Margin constraints match logits | `projection.py:86` `margin_gamma`, `:93` `margins`, `:104` `constraints` | 62 |
| Q.7 | Margin-QP, primal from dual, KKT | `projection.py:134` `margin_qp`, `:123` `kkt` | 57, 63, 64, 65 |
| Q.8 | Bounded Phase I lower bound; slack variant | `projection.py:168` `phase1_bound`, `:176` `bounded_phase1`, `:195` `slack_qp` | 66, 67 |
| Q.9 | Distributed dual vs averaged projections | `projection.py:212` `distributed_dual` | 65, 68 |
| Q.10 | KL barrier and per-example certificates | `projection.py:235` `kl_barrier`, `:244` `kl_certificates` | 69, 70 |
| E.1 | All-output and seen-restricted accuracy matrices | `feddms_v2/diagnostics.py:11` `eval_metrics`; `server_feddms_v2.py:228` `_v2_eval` | 42 |
| E.2–E.3 | AA_t (zero-based), unclipped F_t | `diagnostics.py:67` `average_accuracy`, `:72` `forgetting` | 42 |
| E.4 | A_old, A_new, H | `diagnostics.py:11`, `:60` `harmonic` | 42 |
| E.5 | Seed mean and sample s.d., paired differences | existing `scripts/collect_results.py` (ddof = 1), `scripts/feddms_stats.py` `paired_ci` | — (not re-tested here) |
| — | Evaluation and summaries leave RNG, optimizer and model state untouched | `server_feddms_v2.py:254` `eval`, `:258` `eval_task` (`isolated_rng`) | 20, 72, 73 |
| — | Config validation | `server_feddms_v2.py:50` `check_v2` | 78 |
| — | Launcher: inherited settings, manifests, dry run, resume | `scripts/feddms_v2_launch.py` | 74, 75, 76, 77 |

**Not wired into training (by design, spec §0 I9):** the global margin-QP (Q.6–Q.9) and the KL barrier (Q.10) are
implemented and tested as offline tools only. `mechanisms.global_margin_qp` is recorded as `false` in every manifest.
