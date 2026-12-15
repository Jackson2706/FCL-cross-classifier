# FedDMS v2 strict: results template (empty; fill only from completed, validated runs)

Every number cites its attempt folder (`outputs/feddms_v2_runs/<dataset>/<protocol>/<key>/seed_<s>/<run_id>`) and
the git commit and `config_version` from `run_manifest.json`. Accuracy is in %, reported as mean ± sample s.d. when
there are ≥ 2 seeds, with n stated.

**Definitions** (zero-based tasks, [E.1]–[E.4]):
- AA_T: mean of the last matrix row.
- F_T = (1/T) Σ_{j<T} (max_{s∈[j,T−1]} A_{s,j} − A_{T,j}), unclipped.
- H: harmonic mean of A_old and A_new.
- "all": argmax over all C outputs (`global_acc_matrix_post.csv`). "seen": argmax over seen classes
  (`v2_global_eval.jsonl`). Never compare an "all" number with a "seen" number.

## T1. Replay sanity gate (CIFAR-10 IID, seed 0, M = 50)
| ID | Replay | KD | AA_T all | F_T all | AA_T seen | A_old | A_new | H | Task-0 row equal to G00? |
|---|---|---|---|---|---|---|---|---|---|
| G00 | synthetic | — | | | | | | | — |
| G01 | real | — | | | | | | | |
| G10 | synthetic | ✓ | | | | | | | |
| G11 | real | ✓ | | | | | | | |

## T2. Memory × aggregation factorial (AA_T all / F_T all / H)
| Allocation | true FedAvg | ordinary | steward / eligibility-gated |
|---|---|---|---|
| uniform | V2-F00: | V2-A00: | V2-A01: |
| random concentrated | — | V2-A10: | V2-A11: |
| conflict-aware | — | V2-A20: | V2-A21: |

Also report ζ, D and the minimum number of stewards per class at each boundary (`v2_memory.jsonl`).

## T3. Reconstruction factorial
| Allocation | off | joint CE | Δ_rec at last boundary (post − pre_rec) | F_last − F_first (mean over boundaries) | descent violations |
|---|---|---|---|---|---|
| uniform | V2-R00 (= A01): | V2-R01: | | | |
| random | V2-R10 (= A11): | V2-R11: | | | |
| conflict-aware | V2-R20 (= A21): | V2-R21: | | | |
| aggregation-aware | — | V2-R31: | | | |

## T4. Named methods vs external baselines (after the screening review)
| Method | Category (§19) | Memory bytes | AA_T all | F_T all | A_old | A_new |
|---|---|---|---|---|---|---|
| FedDMS-v2-Core | exemplar | | | | | |
| FedDMS-v2-Conflict | exemplar | | | | | |
| FedDMS-v2-Reconstruct | exemplar | | | | | |
| FedDMS-v2-Full | exemplar | | | | | |
| FedDMS-v2-QP | exemplar | | | | | |
| (baselines per `FedDMS_V2_BASELINE_REGISTRY.md`) | | | | | | |

## T5. Single-switch ablations on FedDMS-v2-Reconstruct
| Cell | Changed switch | AA_T all | F_T all | H |
|---|---|---|---|---|
| FedDMS-v2-Reconstruct | — | | | |
| V2-X-seenCE | loss mask seen | | | |
| V2-X-KD | KD λ_d = 1 | | | |
| V2-X-recRound | reconstruction every round | | | |
| V2-X-recJ20 | J_rec = 20 | | | |
| V2-X-mu0.1 | μ = 0.1 | | | |
| V2-X-sampleRec | sample-balanced | | | |
| V2-X-q1 | q = 1 | | | |
| V2-X-freeze | strict row freezing | | | |

## T6. Sensitivity (memory budget M ∈ {20, 50, 100, 200}; concentration f ∈ {0.25, 0.5, 0.75, 1.0})
| Method | M=20 | M=50 | M=100 | M=200 | f=0.25 | f=0.5 | f=0.75 | f=1.0 |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## T7. Non-IID (Dir 0.5 / Dir 0.1)
| Method | Dir0.5 AA_T | Dir0.5 F_T | Dir0.1 AA_T | Dir0.1 F_T |
|---|---|---|---|---|
| | | | | |

## T8. Resources (`run_summary.json`)
| Method | Exemplar bytes | Teacher bytes | Generator bytes | Extra upload bytes | Solver s / boundary | Reconstruction s / boundary | Wall-clock h |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## Figures (placeholders)
- F1. Post-boundary accuracy matrices per cell (all and seen).
- F2. Class × client stewardship heatmaps per boundary (`v2_memory.jsonl` alloc).
- F3. Coverage ζ, redundancy D and stewards per class over boundaries.
- F4. Reconstruction objective F per iteration and Δ_rec per boundary.
- F5. Old→new confusion before and after reconstruction.
