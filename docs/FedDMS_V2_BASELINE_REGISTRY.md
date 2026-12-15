# FedDMS v2: baseline registry

**Status vocabulary:**
- **INTERNAL_CONTROL**: a v2 cell, same code path as the method.
- **IMPLEMENTED_PENDING_VALIDATION**: code exists in this repo (audit in `docs/FedDMS_baseline_registry.md`).
- **EXISTING_CODE_UNAUDITED**: older repo code, not re-audited against the paper.
- **NOT_IMPLEMENTED**.

**Rules:**
- No approximation is labelled as an exact published baseline.
- Paper, repository, commit and license fields are filled only from what was actually read. "not recorded" means it still has to be looked up before the method enters a paper table.

## Priority for the CIFAR-10 screening

The first internal comparison needs only the internal controls (replay gate, memory factorial, reconstruction factorial). External baselines follow after the screening review.

## Primary matched-memory comparisons

| Method | Repo status | Paper / venue | Official code, commit, license | Memory | Adaptation needed for a matched-memory v2 table |
|---|---|---|---|---|---|
| Uniform real-exemplar FedAvg | **INTERNAL_CONTROL** (= G01, seen-class CE; V2-F00, active mask) | — | — | M real exemplars per client | none: same code as FedDMS v2 |
| FedCBDR (B13) | IMPLEMENTED_PENDING_VALIDATION (`server_exemplar.py`) | Qi et al., NeurIPS 2025 (LaTeX source read in full) | none found (registry v1) | real exemplars, global budget | v1 config uses N = 500 per task (2,000 total). Matched memory needs a total of 20 × M (1,000 at M = 50), and their sampling is global rather than per client. Document as "FedCBDR (matched total budget)" |
| Re-Fed / Re-Fed+ | EXISTING_CODE_UNAUDITED (`serverrefedplus.py`; Re-Fed scoring is also inside B10) | not recorded | not recorded | real exemplars per client | audit against the paper; set the per-client cache = M |
| GLFC | EXISTING_CODE_UNAUDITED (`serverGLFC.py`) | not recorded (CVPR 2022) | not recorded | real exemplars plus a proxy server | audit; its proxy-server gradient sharing differs from our setting, so note the communication |
| FedAGC | NOT_IMPLEMENTED | not recorded | not recorded | — | needs paper and code audit |

## Mechanism comparisons

| Method | Repo status | Notes |
|---|---|---|
| Coordinated Replay Sample Selection | NOT_IMPLEMENTED | closest prior work on *coordinated* exemplar selection; must be read before any novelty claim (see NOVELTY doc) |
| FedRS | NOT_IMPLEMENTED | restricted softmax for missing classes: related to absent-class masking |
| GEM / A-GEM | NOT_IMPLEMENTED | gradient projection on an episodic memory. v1 registry: not added. Related only to the optional, offline margin-QP tools (not used in training) |
| FedSSA or another verified class-wise aggregation | NOT_IMPLEMENTED | class-wise aggregation prior art for T1; T1 is not claimed as novel |

## Secondary generative comparisons (existing runs)

| Method | Repo ID | Status |
|---|---|---|
| CAN | B09 | IMPLEMENTED_PENDING_VALIDATION (CAN-adapted) |
| DGR-FCL | B05 | IMPLEMENTED_PENDING_VALIDATION (identity unverified) |
| TARGET | B06 | IMPLEMENTED_PENDING_VALIDATION |
| MFCL | B08 | IMPLEMENTED_PENDING_VALIDATION |
| FedDMS v1 | FedDMS | completed CIFAR-10 IID s0 run (final 0.186; outputs/feddms_runs) |

Generative methods use no real exemplars, so they are not matched-memory comparisons. Report them in a separate block.

## Per-method documentation still required before paper use

For every external method, record:
- paper and publication;
- official repository, source commit and license;
- original assumptions;
- memory requirements;
- pretraining;
- adaptations to this protocol;
- implementation status;
- validation status;
- known deviations.

The v1 registry has these fields for B07, B09, B10, B11, B12, B13. For the others, filling them is open work, deliberately not guessed here.
