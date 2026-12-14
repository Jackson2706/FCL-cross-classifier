# FedDMS v2: results template (empty; never fill without a completed, validated run)

Every number must cite its run folder (`outputs/feddms_v2_runs/<dataset>/<protocol>/<key>/seed_<s>/<run_id>`) and the git commit from `manifest.json`.

**Format:** accuracy in %; mean ± sample SD when there are ≥ 2 seeds, with the seed count stated.

**Metric definitions:**
- **Final Acc:** last row of `global_acc_matrix_post.csv`.
- **Avg Inc Acc:** mean over boundaries of the seen-task average.
- **Forgetting, BWT:** standard definitions over the post-boundary matrix.

## T1. Main CIFAR-10 comparison (IID, M = 50)
| Method | Memory / client | Final Acc | Avg Inc Acc | Forgetting | BWT | Old acc (final) | New acc (final) |
|---|---|---|---|---|---|---|---|
| Uniform real FedAvg (V2-A00) | 50 | | | | | | |
| FedDMS v2 (selected) | 50 | | | | | | |
| FedCBDR (matched total) | 50 | | | | | | |
| Re-Fed+ | 50 | | | | | | |
| GLFC | 50 | | | | | | |

## T2. CIFAR-10 non-IID (Dir 0.5 / Dir 0.1)
| Method | Dir0.5 Final | Dir0.5 Forg. | Dir0.1 Final | Dir0.1 Forg. |
|---|---|---|---|---|
| | | | | |

## T3. Memory budget sensitivity (M ∈ {20, 50, 100, 200})
| Method | M=20 | M=50 | M=100 | M=200 |
|---|---|---|---|---|
| | | | | |

## T4. Concentration ratio sensitivity (f ∈ {0.25, 0.5, 0.75, 1.0})
| Method | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| | | | | |

## T5. Memory allocation × aggregation factorial (Stage 1)
| | T0 FedAvg | T1 steward-gated |
|---|---|---|
| U uniform | V2-A00: | V2-A01: |
| R random | V2-A10: | V2-A11: |
| O conflict-aware | V2-A20: | V2-A21: |

## T6. Assignment optimization comparison
| Policy | Phase-I (coverage / redundancy / balance) | Phase-II cost | Solver status | Solver time | Final Acc |
|---|---|---|---|---|---|
| R | | | | | |
| O exact | | | | | |
| O heuristic (if run) | | | | | |

## T7. Anti-suppression and KD ablation
| Cell | Masking | Freezing | KD | Final Acc | Old acc | Absent-row update norm |
|---|---|---|---|---|---|---|
| V2-M0 | off | off | on | | | |
| V2-B00 | on | off | on | | | |
| V2-M2 | on | on | on | | | |
| V2-K0 | on | off | off | | | |

## T8. Projection ablation
| Cell | QP | WA | Final Acc | Feasible rate | Local cert. | Global cert. | Collateral (Δ current acc) |
|---|---|---|---|---|---|---|---|
| V2-B00 | | | | | | | |
| V2-B01 | ✓ | | | | | | |
| V2-B02 | | ✓ | | | | | |
| V2-B03 | ✓ | ✓ | | | | | |

## T9. Communication and memory overhead
| Method | Uplink model MB / round | Assignment summary floats / boundary | Exemplar bytes (stored / uint8-eq.) | Teacher bytes | Total auxiliary |
|---|---|---|---|---|---|
| | | | | | |

## T10. Runtime
| Method | Wall-clock (h) | Peak GPU (MiB) | Peak RSS (MiB) | Assignment s / boundary | Projection s / round |
|---|---|---|---|---|---|
| | | | | | |

## T11. Local-to-global retention gap
| Method | Local pre-upload retention | Global post-aggregation retention | Aggregation damage | Violation rate |
|---|---|---|---|---|
| | | | | |

## Figures (placeholders)
- F1. Accuracy matrices (post-boundary), per cell.
- F2. Forgetting curves.
- F3. First-round retention curves: task-start global old acc → `local_after_epoch1` → `local_pre_upload` → round-0 global.
- F4. Class stewardship heatmaps (client × class, from `v2_memory.jsonl` alloc).
- F5. Memory allocation visualisation (exemplars per class per client, per boundary).
- F6. Projection cost distributions (per client, per round).
- F7. Class coverage and redundancy per boundary.
