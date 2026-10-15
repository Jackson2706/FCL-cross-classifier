<!-- AUTO-GENERATED TEMPLATE: regenerate Rebuttal-Results.md with scripts/fill_rebuttal_tables.py. -->

# Rebuttal Results

This is an auto-generated, numbers-only results report. `TBD` means the result is not yet available.

## Table 1: Partial Participation {#table-1}

<!-- E2 K=20 (reduced from spec's K=100/40 for the 12GB GPU). FEDRUA = async; TARGET/DGR = participation-gated lockstep. -->

| Method | Participation | Aavg | Forgetting | BWT | AAA |
|---|---:|---:|---:|---:|---:|
<!-- FEDRUA is async: metrics are per-client-stage macro-averages. Aavg column shows anytime accuracy (async has no single-snapshot Aavg). -->
<!-- Note: TARGET at 25%/10% crashed on 0-participant rounds (sync baseline asserts >=1 client); FEDRUA async tolerates empty rounds. -->
| FEDRUA | 100% | {{E2_fedrua|rate_1_0|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} | {{E2_fedrua|rate_1_0|async.per_client_stage_continual_metrics.macro_average.forgetting}} | {{E2_fedrua|rate_1_0|async.per_client_stage_continual_metrics.macro_average.backward_transfer}} | {{E2_fedrua|rate_1_0|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| FEDRUA | 50% | {{E2_fedrua|rate_0_5|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} | {{E2_fedrua|rate_0_5|async.per_client_stage_continual_metrics.macro_average.forgetting}} | {{E2_fedrua|rate_0_5|async.per_client_stage_continual_metrics.macro_average.backward_transfer}} | {{E2_fedrua|rate_0_5|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| FEDRUA | 25% | {{E2_fedrua|rate_0_25|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} | {{E2_fedrua|rate_0_25|async.per_client_stage_continual_metrics.macro_average.forgetting}} | {{E2_fedrua|rate_0_25|async.per_client_stage_continual_metrics.macro_average.backward_transfer}} | {{E2_fedrua|rate_0_25|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| FEDRUA | 10% | {{E2_fedrua|rate_0_1|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} | {{E2_fedrua|rate_0_1|async.per_client_stage_continual_metrics.macro_average.forgetting}} | {{E2_fedrua|rate_0_1|async.per_client_stage_continual_metrics.macro_average.backward_transfer}} | {{E2_fedrua|rate_0_1|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| TARGET | 100% | {{E2_target|rate_1_0|global.average_accuracy}} | {{E2_target|rate_1_0|global.forgetting}} | {{E2_target|rate_1_0|global.backward_transfer}} | {{E2_target|rate_1_0|global.average_anytime_accuracy}} |
| TARGET | 50% | {{E2_target|rate_0_5|global.average_accuracy}} | {{E2_target|rate_0_5|global.forgetting}} | {{E2_target|rate_0_5|global.backward_transfer}} | {{E2_target|rate_0_5|global.average_anytime_accuracy}} |
| TARGET | 25% | {{E2_target|rate_0_25|global.average_accuracy}} | {{E2_target|rate_0_25|global.forgetting}} | {{E2_target|rate_0_25|global.backward_transfer}} | {{E2_target|rate_0_25|global.average_anytime_accuracy}} |
| TARGET | 10% | {{E2_target|rate_0_1|global.average_accuracy}} | {{E2_target|rate_0_1|global.forgetting}} | {{E2_target|rate_0_1|global.backward_transfer}} | {{E2_target|rate_0_1|global.average_anytime_accuracy}} |
| DGR-FCL | 100% | {{E2_dgr|rate_1_0|global.average_accuracy}} | {{E2_dgr|rate_1_0|global.forgetting}} | {{E2_dgr|rate_1_0|global.backward_transfer}} | {{E2_dgr|rate_1_0|global.average_anytime_accuracy}} |
| DGR-FCL | 10% | {{E2_dgr|rate_0_1|global.average_accuracy}} | {{E2_dgr|rate_0_1|global.forgetting}} | {{E2_dgr|rate_0_1|global.backward_transfer}} | {{E2_dgr|rate_0_1|global.average_anytime_accuracy}} |

## Table 2: Singleton Reliability {#table-2}

<!-- source for accuracy split columns: <run>/Global/singleton_accuracy_split.json -->

| Mode | Aavg | Forgetting | BWT | Singleton-class accuracy | Non-singleton accuracy |
|---|---:|---:|---:|---:|---:|
| Uniform | {{E6|uniform|global.average_accuracy}} | {{E6|uniform|global.forgetting}} | {{E6|uniform|global.backward_transfer}} | TBD | TBD |
| Entropy | {{E6|entropy|global.average_accuracy}} | {{E6|entropy|global.forgetting}} | {{E6|entropy|global.backward_transfer}} | TBD | TBD |
| Entropy+BN | {{E6|entropy_bn|global.average_accuracy}} | {{E6|entropy_bn|global.forgetting}} | {{E6|entropy_bn|global.backward_transfer}} | TBD | TBD |
| Entropy+BN+trust | {{E6|entropy_bn_trust|global.average_accuracy}} | {{E6|entropy_bn_trust|global.forgetting}} | {{E6|entropy_bn_trust|global.backward_transfer}} | TBD | TBD |

## Table 3: Backbone & Pretraining {#table-3}

<!-- Assumed E5 slugs follow the model-factory names; reconcile them with the E5 matrix when finalized. -->

| Backbone | Initialization | Method | Aavg | Forgetting | BWT | AAA |
|---|---|---|---:|---:|---:|---:|
| ResNet-18 | Scratch | FEDRUA | {{E5|resnet18_scratch|global.average_accuracy}} | {{E5|resnet18_scratch|global.forgetting}} | {{E5|resnet18_scratch|global.backward_transfer}} | {{E5|resnet18_scratch|global.average_anytime_accuracy}} |
| ResNet-18 | ImageNet pretrained | FEDRUA | {{E5|resnet18_pretrained|global.average_accuracy}} | {{E5|resnet18_pretrained|global.forgetting}} | {{E5|resnet18_pretrained|global.backward_transfer}} | {{E5|resnet18_pretrained|global.average_anytime_accuracy}} |

## Table 4: BWT Matrix {#table-4}

<!-- source: <run>/Global/<algo>_accuracy_matrix.csv -->

| Evaluation point | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Per-task BWT contribution | Mean BWT |
|---|---:|---:|---:|---:|---:|---:|---:|
| After task 1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| After task 2 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| After task 3 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| After task 4 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| After task 5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Table 5: Generator Stability {#table-5}

<!-- source: <run>/generator_metrics_task_<t>.json -->

| Variant | Old-class oracle accuracy | KID | Class coverage | Mean uncertainty | Generator forgetting |
|---|---:|---:|---:|---:|---:|
| Full FEDRUA | TBD | TBD | TBD | TBD | TBD |
| BN-only | TBD | TBD | TBD | TBD | TBD |
| Uniform weighting | TBD | TBD | TBD | TBD | TBD |
| Without KD | TBD | TBD | TBD | TBD | TBD |

## Table 6: Expert Cache {#table-6}

<!-- E3 runs at fixed 50% participation; the 3 cache modes are the variables. Cache-age / zero-expert columns come from expert_cache_log.json (not auto-filled). -->

| Participation | Cache mode | Mean cache age | Zero current-expert classes | Zero current/cached-expert classes | Aavg |
|---:|---|---:|---:|---:|---:|
| 50% | Current only | TBD | TBD | TBD | {{E3|current_only|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| 50% | Current + cached | TBD | TBD | TBD | {{E3|cached|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |
| 50% | Cached + staleness | TBD | TBD | TBD | {{E3|cached_staleness|async.per_client_stage_continual_metrics.macro_average.average_anytime_accuracy}} |

## Table 7: ImageNet Retention & Efficiency {#table-7}

<!-- source: verified ImageNet evaluation and efficiency outputs (not aggregate_results.csv) -->

| Method | Aavg | Forgetting | BWT | AAA | Communication | Server compute |
|---|---:|---:|---:|---:|---:|---:|
| FEDRUA | TBD | TBD | TBD | TBD | TBD | TBD |
| DGR-FCL | TBD | TBD | TBD | TBD | TBD | TBD |
| TARGET | TBD | TBD | TBD | TBD | TBD | TBD |

## Table 8: Server Scaling {#table-8}

<!-- source: outputs/rebuttal/e7/scaling_results.csv -->

| Clients | Experts per class | Epoch time | Peak GPU memory | Peak CPU memory | Expert forwards |
|---:|---:|---:|---:|---:|---:|
| TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD | TBD | TBD |

## Table 9: Direct Controls {#table-9}

| Variant | L_BN | L_cls | L_kd | Reliability | Adversarial mode | Aavg | Forgetting |
|---|:---:|:---:|:---:|---|---|---:|---:|
| BN-only | ✓ | ✗ | ✗ | None | None | {{E1|bn_only|global.average_accuracy}} | {{E1|bn_only|global.forgetting}} |
| BN+classifier | ✓ | ✓ | ✗ | None | None | {{E1|bn_cls|global.average_accuracy}} | {{E1|bn_cls|global.forgetting}} |
| Uniform KD | ✓ | ✓ | ✓ | None | None | {{E1|uniform_weight|global.average_accuracy}} | {{E1|uniform_weight|global.forgetting}} |
| No adversarial replay | ✓ | ✓ | ✓ | Multi-signal | None | {{E1|no_adv|global.average_accuracy}} | {{E1|no_adv|global.forgetting}} |
| Ungated FGSM | ✓ | ✓ | ✓ | Multi-signal | Ungated FGSM | {{E1|ungated_fgsm|global.average_accuracy}} | {{E1|ungated_fgsm|global.forgetting}} |
| Full FEDRUA | ✓ | ✓ | ✓ | Multi-signal | Density-gated FGSM | {{E1|full|global.average_accuracy}} | {{E1|full|global.forgetting}} |

## Table 10: Replay Ratio {#table-10}

<!-- E8: 3 real:synthetic ratios x {T10, T20} at the default class order, plus the alternate class order at 1:1/T10. -->

| Tasks | Task order | Real:Synthetic | Aavg | Forgetting | BWT | AAA |
|---:|---|---|---:|---:|---:|---:|
| 10 | Default | 1:2 | {{E8|ratio_1_2_t10|global.average_accuracy}} | {{E8|ratio_1_2_t10|global.forgetting}} | {{E8|ratio_1_2_t10|global.backward_transfer}} | {{E8|ratio_1_2_t10|global.average_anytime_accuracy}} |
| 10 | Default | 1:1 | {{E8|ratio_1_1_t10|global.average_accuracy}} | {{E8|ratio_1_1_t10|global.forgetting}} | {{E8|ratio_1_1_t10|global.backward_transfer}} | {{E8|ratio_1_1_t10|global.average_anytime_accuracy}} |
| 10 | Default | 2:1 | {{E8|ratio_2_1_t10|global.average_accuracy}} | {{E8|ratio_2_1_t10|global.forgetting}} | {{E8|ratio_2_1_t10|global.backward_transfer}} | {{E8|ratio_2_1_t10|global.average_anytime_accuracy}} |
| 20 | Default | 1:2 | {{E8|ratio_1_2_t20|global.average_accuracy}} | {{E8|ratio_1_2_t20|global.forgetting}} | {{E8|ratio_1_2_t20|global.backward_transfer}} | {{E8|ratio_1_2_t20|global.average_anytime_accuracy}} |
| 20 | Default | 1:1 | {{E8|ratio_1_1_t20|global.average_accuracy}} | {{E8|ratio_1_1_t20|global.forgetting}} | {{E8|ratio_1_1_t20|global.backward_transfer}} | {{E8|ratio_1_1_t20|global.average_anytime_accuracy}} |
| 20 | Default | 2:1 | {{E8|ratio_2_1_t20|global.average_accuracy}} | {{E8|ratio_2_1_t20|global.forgetting}} | {{E8|ratio_2_1_t20|global.backward_transfer}} | {{E8|ratio_2_1_t20|global.average_anytime_accuracy}} |
| 10 | Alternate | 1:1 | {{E8|order_alt|global.average_accuracy}} | {{E8|order_alt|global.forgetting}} | {{E8|order_alt|global.backward_transfer}} | {{E8|order_alt|global.average_anytime_accuracy}} |

## Table 11: Boundary Robustness {#table-11}

<!-- source: <run>/boundary_log.json and robust-accuracy fields -->

| Adversarial mode | Clean accuracy | Robust accuracy @2/255 | @4/255 | @8/255 | Gate acceptance |
|---|---:|---:|---:|---:|---:|
| None | TBD | TBD | TBD | TBD | TBD |
| Ungated FGSM | TBD | TBD | TBD | TBD | TBD |
| Density-gated FGSM | TBD | TBD | TBD | TBD | TBD |
