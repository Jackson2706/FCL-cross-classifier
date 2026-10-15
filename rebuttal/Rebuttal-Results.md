<!-- AUTO-GENERATED TEMPLATE: regenerate Rebuttal-Results.md with scripts/fill_rebuttal_tables.py. -->

# Rebuttal Results

This report contains every result currently recorded under `out/`. `Not recorded`
means the required artifact or field is absent; `Failed` means the run terminated
before producing metrics.

## Table 1: Partial Participation {#table-1}

<!-- E2 K=20 (reduced from spec's K=100/40 for the 12GB GPU). FEDRUA = async; TARGET/DGR = participation-gated lockstep. -->

| Method | Participation | Aavg | Forgetting | BWT | AAA |
|---|---:|---:|---:|---:|---:|
<!-- FEDRUA is async: metrics are per-client-stage macro-averages. Aavg column shows anytime accuracy (async has no single-snapshot Aavg). -->
<!-- Note: TARGET at 25%/10% crashed on 0-participant rounds (sync baseline asserts >=1 client); FEDRUA async tolerates empty rounds. -->
| FEDRUA | 100% | 0.0455 (1 seed) | -0.0670 (1 seed) | 0.0746 (1 seed) | 0.0455 (1 seed) |
| FEDRUA | 50% | 0.0241 (1 seed) | -0.0196 (1 seed) | 0.0307 (1 seed) | 0.0241 (1 seed) |
| FEDRUA | 25% | 0.0174 (1 seed) | -0.0082 (1 seed) | 0.0172 (1 seed) | 0.0174 (1 seed) |
| FEDRUA | 10% | 0.0122 (1 seed) | 0.0089 (1 seed) | -0.0023 (1 seed) | 0.0122 (1 seed) |
| TARGET | 100% | 0.0403 (1 seed) | 0.0526 (1 seed) | -0.0108 (1 seed) | 0.0557 (1 seed) |
| TARGET | 50% | 0.0130 (1 seed) | 0.0852 (1 seed) | -0.0434 (1 seed) | 0.0502 (1 seed) |
| TARGET | 25% | Failed | Failed | Failed | Failed |
| TARGET | 10% | Failed | Failed | Failed | Failed |
| DGR-FCL | 100% | 0.0863 (1 seed) | 0.5248 (1 seed) | -0.5248 (1 seed) | 0.2425 (1 seed) |
| DGR-FCL | 10% | 0.0228 (1 seed) | 0.1296 (1 seed) | -0.1296 (1 seed) | 0.0663 (1 seed) |

## Table 2: Singleton Reliability {#table-2}

<!-- source for accuracy split columns: <run>/Global/singleton_accuracy_split.json -->
<!-- The split is reported at task 1, the only boundary with historical singleton classes. -->

| Mode | Aavg | Forgetting | BWT | Singleton-class accuracy | Non-singleton accuracy |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.3815 (1 seed) | 0.0137 (1 seed) | 0.0788 (1 seed) | 0.0000 (1 seed) | 0.0924 (1 seed) |
| Entropy | 0.3863 (1 seed) | 0.0066 (1 seed) | 0.0842 (1 seed) | 0.0000 (1 seed) | 0.0924 (1 seed) |
| Entropy+BN | 0.3745 (1 seed) | 0.0133 (1 seed) | 0.0726 (1 seed) | 0.0000 (1 seed) | 0.0924 (1 seed) |
| Entropy+BN+trust | 0.3800 (1 seed) | 0.0123 (1 seed) | 0.0788 (1 seed) | 0.0000 (1 seed) | 0.0924 (1 seed) |

## Table 3: Backbone & Pretraining {#table-3}

<!-- Assumed E5 slugs follow the model-factory names; reconcile them with the E5 matrix when finalized. -->

| Backbone | Initialization | Method | Aavg | Forgetting | BWT | AAA |
|---|---|---|---:|---:|---:|---:|
| ResNet-18 | Scratch | FEDRUA | 0.3813 (1 seed) | 0.0080 (1 seed) | 0.0789 (1 seed) | 0.2945 (1 seed) |
| ResNet-18 | ImageNet pretrained | FEDRUA | 0.4092 (1 seed) | -0.0085 (1 seed) | 0.1152 (1 seed) | 0.3000 (1 seed) |

## Table 4: BWT Matrix {#table-4}

<!-- source: E4/full/Global/Ours_v2_accuracy_matrix.csv; row BWT is the mean
of A[i,j] - A[j,j] over prior tasks j. -->

| Evaluation point | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Per-task BWT contribution | Mean BWT |
|---|---:|---:|---:|---:|---:|---:|---:|
| After task 1 | 0.1107 | 0.0865 | 0.0756 | 0.0926 | 0.0784 | — | — |
| After task 2 | 0.2283 | 0.2791 | 0.2026 | 0.1887 | 0.1967 | +0.1177 | +0.1177 |
| After task 3 | 0.3288 | 0.3299 | 0.3721 | 0.3224 | 0.2970 | +0.2181, +0.0508 | +0.1345 |
| After task 4 | 0.3674 | 0.3699 | 0.3722 | 0.4230 | 0.3687 | +0.2568, +0.0908, +0.0001 | +0.1159 |
| After task 5 | 0.3752 | 0.3691 | 0.3583 | 0.3979 | 0.4062 | +0.2645, +0.0901, −0.0138, −0.0251 | +0.0789 |

## Table 5: Generator Stability {#table-5}

<!-- source: <run>/generator_metrics_task_<t>.json -->

| Variant | Old-class oracle accuracy | KID | Class coverage | Mean uncertainty | Generator forgetting |
|---|---:|---:|---:|---:|---:|
| Full FEDRUA | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| BN-only | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Uniform weighting | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Without KD | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

## Table 6: Expert Cache {#table-6}

<!-- E3 runs at fixed 50% participation; the 3 cache modes are the variables. Cache-age / zero-expert columns come from expert_cache_log.json (not auto-filled). -->
<!-- Zero-expert values are means across the five logged task boundaries. -->

| Participation | Cache mode | Mean cache age | Zero current-expert classes | Zero current/cached-expert classes | Aavg |
|---:|---|---:|---:|---:|---:|
| 50% | Current only | Not recorded | 1.0000 | 1.0000 | 0.1723 (1 seed) |
| 50% | Current + cached | Not recorded | 1.0000 | 1.0000 | 0.1723 (1 seed) |
| 50% | Cached + staleness | Not recorded | 1.0000 | 1.0000 | 0.1723 (1 seed) |

## Table 7: ImageNet Retention & Efficiency {#table-7}

<!-- source: verified ImageNet evaluation and efficiency outputs (not aggregate_results.csv) -->

| Method | Aavg | Forgetting | BWT | AAA | Communication | Server compute |
|---|---:|---:|---:|---:|---:|---:|
| FEDRUA | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| DGR-FCL | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| TARGET | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

## Table 8: Server Scaling {#table-8}

<!-- source: outputs/rebuttal/e7/scaling_results.csv -->

| Clients | Experts per class | Epoch time | Peak GPU memory | Peak CPU memory | Expert forwards |
|---:|---:|---:|---:|---:|---:|
| Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

## Table 9: Direct Controls {#table-9}

| Variant | L_BN | L_cls | L_kd | Reliability | Adversarial mode | Aavg | Forgetting |
|---|:---:|:---:|:---:|---|---|---:|---:|
| BN-only | ✓ | ✗ | ✗ | None | None | 0.3730 (1 seed) | 0.0024 (1 seed) |
| BN+classifier | ✓ | ✓ | ✗ | None | None | 0.3885 (1 seed) | 0.0065 (1 seed) |
| Uniform KD | ✓ | ✓ | ✓ | None | None | 0.3805 (1 seed) | 0.0132 (1 seed) |
| No adversarial replay | ✓ | ✓ | ✓ | Multi-signal | None | 0.3813 (1 seed) | 0.0080 (1 seed) |
| Ungated FGSM | ✓ | ✓ | ✓ | Multi-signal | Ungated FGSM | 0.3813 (1 seed) | 0.0080 (1 seed) |
| Full FEDRUA | ✓ | ✓ | ✓ | Multi-signal | Density-gated FGSM | 0.3813 (1 seed) | 0.0080 (1 seed) |

## Table 10: Replay Ratio {#table-10}

<!-- E8: 3 real:synthetic ratios x {T10, T20} at the default class order, plus the alternate class order at 1:1/T10. -->

| Tasks | Task order | Real:Synthetic | Aavg | Forgetting | BWT | AAA |
|---:|---|---|---:|---:|---:|---:|
| 10 | Default | 1:2 | 0.3212 (1 seed) | 0.0434 (1 seed) | 0.0041 (1 seed) | 0.2391 (1 seed) |
| 10 | Default | 1:1 | 0.3294 (1 seed) | 0.0273 (1 seed) | 0.0304 (1 seed) | 0.2361 (1 seed) |
| 10 | Default | 2:1 | 0.3082 (1 seed) | 0.0369 (1 seed) | 0.0375 (1 seed) | 0.2300 (1 seed) |
| 20 | Default | 1:2 | 0.2434 (1 seed) | 0.1319 (1 seed) | -0.1146 (1 seed) | 0.1712 (1 seed) |
| 20 | Default | 1:1 | 0.2423 (1 seed) | 0.0896 (1 seed) | -0.0660 (1 seed) | 0.1587 (1 seed) |
| 20 | Default | 2:1 | 0.2000 (1 seed) | 0.0867 (1 seed) | -0.0612 (1 seed) | 0.1374 (1 seed) |
| 10 | Alternate | 1:1 | 0.3285 (1 seed) | 0.0338 (1 seed) | 0.0273 (1 seed) | 0.2425 (1 seed) |

## Table 11: Boundary Robustness {#table-11}

<!-- source: <run>/boundary_log.json and robust-accuracy fields -->
<!-- Clean accuracy is global Aavg; robust accuracy is final-task FGSM Aavg.
Gate acceptance is pooled across the five consolidation records. -->

| Adversarial mode | Clean accuracy | Robust accuracy @2/255 | @4/255 | @8/255 | Gate acceptance |
|---|---:|---:|---:|---:|---:|
| None | 0.3813 (1 seed) | Not run | Not run | Not run | — |
| Ungated FGSM | 0.3813 (1 seed) | 0.1298 (1 seed) | 0.0652 (1 seed) | 0.0243 (1 seed) | 1.0000 |
| Density-gated FGSM | 0.3813 (1 seed) | 0.1298 (1 seed) | 0.0652 (1 seed) | 0.0243 (1 seed) | 0.4920 |
