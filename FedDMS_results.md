# FedDMS experiment results

**Main question.** Does FedDMS retain earlier classes better than uniform allocation when both use selective aggregation and joint classifier reconstruction (JCR)? Record the primary difference in final average accuracy, **g₁**, in [Paired comparisons](#paired-comparisons). Check [earlier and current tasks](#earlier-and-current-tasks) to see which tasks account for the difference.

[Setup](#setup) · [Main results](#main-results) · [Ablations](#ablations) · [Memory and sensitivity](#memory-and-sensitivity) · [Diagnostics](#diagnostics) · [Resources](#resources) · [Figures](#figures) · [Run record](#run-record)
**18 December 2026.** The previous report recorded 26/27 FedDMS main runs. Their source files are absent from this checkout, and ImageNet-100 (64×64), α = 0.1, seed 2 has no available completion record here.

This update adds eight completed CAN runs and four completed Uniform Replay runs, all at seed 0. The CAN run for ImageNet-100, α = 0.1, seed 0 has two of five task rows and remains excluded. The uniform allocation control with selective aggregation and JCR (A8) is still missing, so g₁ remains open. Seed cells link to the raw seen-class accuracy matrices. All summaries use unrounded measurements.


1. Copy the [run record](#run-record) for each run or link its raw logs. Keep unrounded measurements.
2. Fill the seed cells in the metric order given above each table. Use **—** for missing values, **0** for a measured zero and **N/A** where a metric does not apply.
3. Report **mean ± sample SD** in summary columns. Count only complete matched seeds in **n**. For one seed, enter the value alone. Calculate paired differences before averaging.

## Setup

Appendix `tab:exp_config`. The middle column is the plan. Record the actual settings in the last column and any method-specific changes in the run record.

| Setting | Planned value | Actual value or exception |
| --- | --- | --- |
| Clients / tasks | 20 / 5 | 20 / 5 |
| Classes per task | 2 / 20 / 20 for CIFAR-10 / CIFAR-100 / ImageNet-100 | 2 / 20 / 20 |
| Partitions | Balanced IID, Dirichlet α = 0.5 and 0.1 | IID, α = 0.5 and 0.1 |
| Participation fraction | — | 100% configured |
| Seeds | 0, 1, 2 | 0, 1, 2 |
| Backbone / classifier | ResNet-18 / linear | ResNet-18 / linear |
| Rounds per task / local epochs | 20 / 5 | 20 / 5 |
| Optimizer / learning rate | Adam / 0.001 | Adam / 0.001 |
| Batch size / current-to-replay ratio | 64 / 1∶1 when both are available | 64 / 1∶1 when available |
| Replay loss weight λᵣ | — | 1.0 |
| Exemplars per client M | 100 / 500 / 500 in the dataset order above | 100 / 500 / 500 |
| Minimum active allocation m_min | — | 1 |
| Specialization fraction ρ / target q | 0.5 / 2 | 0.5 / 2 |
| Interference weight λ_I | — | 1.0 |
| Exemplar selection rule | — | Real exemplars, heuristic allocation |
| Reconstruction steps J | 10 per task boundary | 10 |
| Proximal coefficient μ | 0.01 | 0.01 |
| Reconstruction step size η | — | Adaptive, scale 1.0 |

## Main results

Main paper `tab:exp_main`. Each seed cell holds **AIA / FAA / FF**. Enter the three numbers in that order, separated by slashes. Average incremental accuracy (AIA) and final average accuracy (FAA) are percentages. Final forgetting (FF) is in percentage points (pp). Higher accuracy and lower forgetting are better.

Use the indicated M for exemplar methods. For LANDER and CAN, record the generator and synthesis budget in the run record. Uniform replay here uses federated averaging. CAN uses a class-conditional generator with a pool of 7,680 synthetic examples per completed synthesis boundary and a replay buffer of 1,250 per client. [CAN implementation](system/flcore/servers/server_can.py) · [CAN configuration](configs/experiments/cifar100/iid/B09__s0.yaml)

### CIFAR-10 · M = 100

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | — | — | — | — | — | — | — |
| IID | FedCBDR | — | — | — | — | — | — | — |
| IID | FEAT-F | — | — | — | — | — | — | — |
| IID | CLIF | — | — | — | — | — | — | — |
| IID | LANDER | — | — | — | — | — | — | — |
| IID | CAN | [41.63 / 16.54 / 46.24](results/paper_v2/seed_0/runs/CAN_CIFAR10_IID_Syn1250_Main_S0/20261216T221548540605Z-d498f2/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 41.63 | 16.54 | 46.24 |
| IID | FedDMS | [70.75 / 62.02 / 26.97](results/paper_v2/seed_0/runs/FedDMS_CIFAR10_IID_M100_Full_S0/20261216T233227654444Z-64cdf5/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_IID_M100_Full_S0/global_acc_matrix_post_seen_masked.csv) | [74.01 / 58.04 / 35.26](results/paper_v2/seed_1/runs/FedDMS_CIFAR10_IID_M100_Full_S1/20261217T021932416858Z-a452a1/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_IID_M100_Full_S1/global_acc_matrix_post_seen_masked.csv) | [71.52 / 62.03 / 31.79](results/paper_v2/seed_2/runs/FedDMS_CIFAR10_IID_M100_Full_S2/20261217T051356931980Z-ad5093/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_IID_M100_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 72.09 ± 1.70 | 60.70 ± 2.30 | 31.34 ± 4.16 |
| α = 0.5 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.5 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.5 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.5 | CLIF | — | — | — | — | — | — | — |
| α = 0.5 | LANDER | — | — | — | — | — | — | — |
| α = 0.5 | CAN | [28.60 / 11.38 / 7.40](results/paper_v2/seed_0/runs/CAN_CIFAR10_Dir0.5_Syn1250_Main_S0/20261217T004637471045Z-7c6f51/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 28.60 | 11.38 | 7.40 |
| α = 0.5 | FedDMS | [60.99 / 54.37 / 41.00](results/paper_v2/seed_0/runs/FedDMS_CIFAR10_Dir0.5_M100_Full_S0/20261217T002949544238Z-3f95ca/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.5_M100_Full_S0/global_acc_matrix_post_seen_masked.csv) | [69.95 / 54.75 / 41.73](results/paper_v2/seed_1/runs/FedDMS_CIFAR10_Dir0.5_M100_Full_S1/20261217T031925824608Z-5900b6/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.5_M100_Full_S1/global_acc_matrix_post_seen_masked.csv) | [62.36 / 48.66 / 48.55](results/paper_v2/seed_2/runs/FedDMS_CIFAR10_Dir0.5_M100_Full_S2/20261217T061153853549Z-b9f722/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.5_M100_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 64.43 ± 4.83 | 52.59 ± 3.41 | 43.76 ± 4.17 |
| α = 0.1 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.1 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.1 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.1 | CLIF | — | — | — | — | — | — | — |
| α = 0.1 | LANDER | — | — | — | — | — | — | — |
| α = 0.1 | CAN | [24.80 / 16.89 / 1.77](results/paper_v2/seed_0/runs/CAN_CIFAR10_Dir0.1_Syn1250_Main_S0/20261217T030919177203Z-0963fc/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.1_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 24.80 | 16.89 | 1.77 |
| α = 0.1 | FedDMS | [49.08 / 36.99 / 58.33](results/paper_v2/seed_0/runs/FedDMS_CIFAR10_Dir0.1_M100_Full_S0/20261217T012630901344Z-046b49/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.1_M100_Full_S0/global_acc_matrix_post_seen_masked.csv) | [57.54 / 34.93 / 63.82](results/paper_v2/seed_1/runs/FedDMS_CIFAR10_Dir0.1_M100_Full_S1/20261217T041950896616Z-29161b/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.1_M100_Full_S1/global_acc_matrix_post_seen_masked.csv) | [53.35 / 41.11 / 44.33](results/paper_v2/seed_2/runs/FedDMS_CIFAR10_Dir0.1_M100_Full_S2/20261217T070906088227Z-c0c10b/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.1_M100_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 53.33 ± 4.23 | 37.68 ± 3.15 | 55.49 ± 10.05 |

### CIFAR-100 · M = 500

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | [49.18 / 39.33 / 21.86](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 49.18 | 39.33 | 21.86 |
| IID | FedCBDR | — | — | — | — | — | — | — |
| IID | FEAT-F | — | — | — | — | — | — | — |
| IID | CLIF | — | — | — | — | — | — | — |
| IID | LANDER | — | — | — | — | — | — | — |
| IID | CAN | [32.91 / 19.83 / 11.16](results/paper_v2/seed_0/runs/CAN_CIFAR100_IID_Syn1250_Main_S0/20261217T053241000534Z-5ca05a/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 32.91 | 19.83 | 11.16 |
| IID | FedDMS | [49.36 / 40.75 / 14.69](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [51.65 / 41.29 / 14.56](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [52.98 / 42.48 / 14.64](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 51.33 ± 1.83 | 41.51 ± 0.89 | 14.63 ± 0.06 |
| α = 0.5 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.5 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.5 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.5 | CLIF | — | — | — | — | — | — | — |
| α = 0.5 | LANDER | — | — | — | — | — | — | — |
| α = 0.5 | CAN | [27.59 / 13.95 / 6.66](results/paper_v2/seed_0/runs/CAN_CIFAR100_Dir0.5_Syn1250_Main_S0/20261217T081222690568Z-15dd61/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 27.59 | 13.95 | 6.66 |
| α = 0.5 | FedDMS | [49.15 / 40.39 / 16.84](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S0/20261216T053340649897Z-218924/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [50.91 / 41.03 / 15.19](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S1/20261216T093701553153Z-eac352/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [51.12 / 40.45 / 17.56](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S2/20261216T144503468723Z-b025c0/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 50.39 ± 1.08 | 40.62 ± 0.35 | 16.53 ± 1.22 |
| α = 0.1 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.1 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.1 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.1 | CLIF | — | — | — | — | — | — | — |
| α = 0.1 | LANDER | — | — | — | — | — | — | — |
| α = 0.1 | CAN | [14.39 / 4.20 / 5.02](results/paper_v2/seed_0/runs/CAN_CIFAR100_Dir0.1_Syn1250_Main_S0/20261217T105524219675Z-e80518/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.1_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 14.39 | 4.20 | 5.02 |
| α = 0.1 | FedDMS | [44.62 / 36.27 / 21.41](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_Dir0.1_M500_Full_S0/20261216T063404265091Z-875016/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.1_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [46.46 / 37.96 / 19.01](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_Dir0.1_M500_Full_S1/20261216T124334793335Z-a77abf/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.1_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [46.48 / 36.98 / 21.81](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_Dir0.1_M500_Full_S2/20261216T154631349316Z-b6993b/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.1_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 45.85 ± 1.07 | 37.07 ± 0.85 | 20.75 ± 1.51 |

### ImageNet-100 · M = 500

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | — | — | — | — | — | — | — |
| IID | FedCBDR | — | — | — | — | — | — | — |
| IID | FEAT-F | — | — | — | — | — | — | — |
| IID | CLIF | — | — | — | — | — | — | — |
| IID | LANDER | — | — | — | — | — | — | — |
| IID | CAN | [33.09 / 19.64 / 7.77](results/paper_v2/seed_0/runs/CAN_ImageNet100_IID_Syn1250_Main_S0/20261217T134156828709Z-525a48/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 33.09 | 19.64 | 7.77 |
| IID | FedDMS | [51.51 / 40.48 / 21.85](results/paper_v2/seed_0/runs/FedDMS_ImageNet100_IID_M500_Full_S0/20261217T080421634029Z-8f422f/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_IID_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [48.70 / 41.64 / 19.32](results/paper_v2/seed_1/runs/FedDMS_ImageNet100_IID_M500_Full_S1/20261217T141925311705Z-540c6f/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_IID_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [49.94 / 40.90 / 21.02](results/paper_v2/seed_2/runs/FedDMS_ImageNet100_IID_M500_Full_S2/20261217T203117021022Z-c3544e/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_IID_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 50.05 ± 1.41 | 41.01 ± 0.59 | 20.73 ± 1.29 |
| α = 0.5 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.5 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.5 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.5 | CLIF | — | — | — | — | — | — | — |
| α = 0.5 | LANDER | — | — | — | — | — | — | — |
| α = 0.5 | CAN | [27.75 / 15.80 / 3.90](results/paper_v2/seed_0/runs/CAN_ImageNet100_Dir0.5_Syn1250_Main_S0/20261217T183852049775Z-e038ac/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 27.75 | 15.80 | 3.90 |
| α = 0.5 | FedDMS | [49.98 / 40.66 / 21.25](results/paper_v2/seed_0/runs/FedDMS_ImageNet100_Dir0.5_M500_Full_S0/20261217T100820096599Z-68566c/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_Dir0.5_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [46.15 / 39.26 / 20.40](results/paper_v2/seed_1/runs/FedDMS_ImageNet100_Dir0.5_M500_Full_S1/20261217T162252809466Z-e5efec/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_Dir0.5_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [49.62 / 41.16 / 21.45](results/paper_v2/seed_2/runs/FedDMS_ImageNet100_Dir0.5_M500_Full_S2/20261217T223244212826Z-013c60/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_Dir0.5_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 48.58 ± 2.12 | 40.36 ± 0.98 | 21.03 ± 0.56 |
| α = 0.1 | Uniform replay | — | — | — | — | — | — | — |
| α = 0.1 | FedCBDR | — | — | — | — | — | — | — |
| α = 0.1 | FEAT-F | — | — | — | — | — | — | — |
| α = 0.1 | CLIF | — | — | — | — | — | — | — |
| α = 0.1 | LANDER | — | — | — | — | — | — | — |
| α = 0.1 | CAN | — | — | — | — | — | — | — |
| α = 0.1 | FedDMS | [44.56 / 36.70 / 22.82](results/paper_v2/seed_0/runs/FedDMS_ImageNet100_Dir0.1_M500_Full_S0/20261217T121413692880Z-09067e/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_Dir0.1_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [41.75 / 34.42 / 24.63](results/paper_v2/seed_1/runs/FedDMS_ImageNet100_Dir0.1_M500_Full_S1/20261217T182745812735Z-9f7f3e/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_ImageNet100_Dir0.1_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 43.16 ± 1.98 | 35.56 ± 1.61 | 23.73 ± 1.27 |

## Ablations

Main paper `tab:exp_ablation`. **CIFAR-100 IID, M = 500.** Each seed cell holds **FAA (%) / FF (pp)**. The uniform control shares the local training procedure with FedDMS. Keep it separate from the uniform replay baseline above.

| ID | Allocation | Old rows | JCR | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Uniform | Ordinary | Off | — | — | — | — | — | — |
| A2 | Random | Ordinary | Off | — | — | — | — | — | — |
| A3 | Conflict-only | Ordinary | Off | — | — | — | — | — | — |
| A4 | Uniform | Selective | Off | — | — | — | — | — | — |
| A5 | Random | Selective | Off | — | — | — | — | — | — |
| A6 | Conflict-only | Selective | Off | — | — | — | — | — | — |
| A7 | Full policy | Selective | Off | — | — | — | — | — | — |
| A8 | Uniform | Selective | On | — | — | — | — | — | — |
| A9 | Random | Selective | On | — | — | — | — | — | — |
| A10 | Conflict-only | Selective | On | — | — | — | — | — | — |
| A11 | Full policy | Selective | On | [40.75 / 14.69](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [41.29 / 14.56](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [42.48 / 14.64](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 41.51 ± 0.89 | 14.63 ± 0.06 |

### Earlier and current tasks

Main paper `tab:exp_oldnew`. For the four selective aggregation runs with JCR enabled, enter **O₅ / N₅ / H₅** in each seed cell. All three values are percentages.

| ID | Allocation | Seed 0 | Seed 1 | Seed 2 | n | Earlier O₅ | Current N₅ | Harmonic H₅ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A8 | Uniform | — | — | — | — | — | — | — |
| A9 | Random | — | — | — | — | — | — | — |
| A10 | Conflict-only | — | — | — | — | — | — | — |
| A11 | Full policy | [38.35 / 50.35 / 43.54](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [39.51 / 48.40 / 43.51](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [40.81 / 49.15 / 44.59](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 39.56 ± 1.23 | 49.30 ± 0.98 | 43.88 ± 0.62 |

## Paired comparisons

Appendix `tab:exp_contrasts`. Subtract FAA values using the ablation IDs above. Report differences in **pp**. For each row, include only seeds that have all terms in the formula.

| Contrast | Calculation per seed | Seed 0 | Seed 1 | Seed 2 | n | Mean ± SD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random − uniform, JCR off | A5 − A4 | — | — | — | — | — |
| Conflict-only − random, JCR off | A6 − A5 | — | — | — | — | — |
| Full − conflict-only, JCR off | A7 − A6 | — | — | — | — | — |
| Aggregation interaction Δint | (A6 − A3) − (A4 − A1) | — | — | — | — | — |
| Full − uniform, JCR off · g₀ | A7 − A4 | — | — | — | — | — |
| **Full − uniform, JCR on · g₁** | **A11 − A8** | — | — | — | — | — |
| Change in gap · g₁ − g₀ | (A11 − A8) − (A7 − A4) | — | — | — | — | — |

A positive g₁ favors full assignment. A positive g₁ − g₀ means the signed gap shifted in favor of full assignment with JCR. Check each policy’s FAA separately to see whether it improved.

## Memory and sensitivity

### Per-client capacity

Main paper `tab:exp_budget`. **CIFAR-100 IID.** Seed cells hold **FAA (%) / FF (pp)**. Use the same measurement boundary across runs. Slots are occupied examples per client, depth is examples per nonempty client–class pair, and stewards are clients per earlier class.

Memory measured after task 4, before training task 5. Depth is the total number of retained examples divided by the number of occupied client–class pairs.

| M | Method | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Slots | Depth | Stewards |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Uniform replay | [27.33 / 43.79](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M100_Main_S0/20261216T094017457136Z-e74c6b/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 27.33 | 43.79 | [100.00](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M100_Main_S0/20261216T094017457136Z-e74c6b/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S0/v2_memory.jsonl) | 1.25 | 20.00 |
| 100 | FedCBDR | — | — | — | — | — | — | — | — | — |
| 100 | FedDMS | — | — | — | — | — | — | — | — | — |
| 200 | Uniform replay | [32.25 / 35.44](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M200_Main_S0/20261216T123936057149Z-a5ebad/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 32.25 | 35.44 | [200.00](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M200_Main_S0/20261216T123936057149Z-a5ebad/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S0/v2_memory.jsonl) | 2.50 | 20.00 |
| 200 | FedCBDR | — | — | — | — | — | — | — | — | — |
| 200 | FedDMS | — | — | — | — | — | — | — | — | — |
| 500 | Uniform replay | [39.33 / 21.86](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 39.33 | 21.86 | [500.00](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/v2_memory.jsonl) | 6.25 | 20.00 |
| 500 | FedCBDR | — | — | — | — | — | — | — | — | — |
| 500 | FedDMS | [40.75 / 14.69](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [41.29 / 14.56](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [42.48 / 14.64](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 41.51 ± 0.89 | 14.63 ± 0.06 | 500.00 ± 0.00 | 13.82 ± 0.02 | 9.04 ± 0.01 |
| 1000 | Uniform replay | [43.61 / 13.54](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M1000_Main_S0/20261216T153824214477Z-c82340/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 43.61 | 13.54 | [1000.00](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M1000_Main_S0/20261216T153824214477Z-c82340/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S0/v2_memory.jsonl) | 12.50 | 20.00 |
| 1000 | FedCBDR | — | — | — | — | — | — | — | — | — |
| 1000 | FedDMS | — | — | — | — | — | — | — | — | — |

### One parameter at a time

Main paper `fig:exp_sensitivity`. **FedDMS, CIFAR-100, α = 0.5, M = 500.** Enter **FAA (%) / FF (pp)** by seed. The first row is the shared default for all three curves. Measure the mean stewards per class and the percentage of earlier classes reaching the requested q.

| ρ | q | J | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Stewards | At least q (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 2 | 10 | [40.39 / 16.84](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S0/20261216T053340649897Z-218924/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S0/global_acc_matrix_post_seen_masked.csv) | [41.03 / 15.19](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S1/20261216T093701553153Z-eac352/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S1/global_acc_matrix_post_seen_masked.csv) | [40.45 / 17.56](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_Dir0.5_M500_Full_S2/20261216T144503468723Z-b025c0/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_Dir0.5_M500_Full_S2/global_acc_matrix_post_seen_masked.csv) | 3 | 40.62 ± 0.35 | 16.53 ± 1.22 | 8.05 ± 0.07 | 100.00 ± 0.00 |
| 0.25 | 2 | 10 | — | — | — | — | — | — | — | — |
| 0.75 | 2 | 10 | — | — | — | — | — | — | — | — |
| 0.5 | 1 | 10 | — | — | — | — | — | — | — | — |
| 0.5 | 4 | 10 | — | — | — | — | — | — | — | — |
| 0.5 | 2 | 5 | — | — | — | — | — | — | — | — |
| 0.5 | 2 | 20 | — | — | — | — | — | — | — | — |

Reuse matching main results for M = 500, A11 and the sensitivity default only if the dataset, partition, seed, training settings and checkpoint match. Use the same run ID wherever a result is reused.

## Diagnostics

### Memory before task five

Appendix `tab:exp_depth` and `fig:exp_memory`. **CIFAR-100 IID, M = 500.** Save the 20 × 80 matrix of retained counts for each policy and seed. Keep zero counts. Use the same client order, class order and color scale across heatmaps.

Selective aggregation with JCR. The linked logs contain the task-four allocation at zero-based boundary 3. Missing client–class entries count as zero.

| Allocation | n | Slots per client | Depth | Stewards | ≥1 steward (%) | ≥2 stewards (%) | Matrix files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | — | — | — | — | — | — | — |
| Random | — | — | — | — | — | — | — |
| Conflict-only | — | — | — | — | — | — | — |
| Full policy | 3 | 500.00 ± 0.00 | 13.82 ± 0.02 | 9.04 ± 0.01 | 100.00 ± 0.00 | 100.00 ± 0.00 | [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_memory.jsonl), [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_memory.jsonl) |

For each class c, count clients with a positive entry to obtain s_c. Divide the number of classes meeting each threshold by **80**, including uncovered classes in the denominator. Depth equals total retained examples divided by the number of positive entries. It is undefined for an empty matrix.

### Gradient interference and replay

Appendix `fig:exp_conflict`. Use the same checkpoint, frozen encoder, candidate pool and all seen-class logits. Save each valid within-client class pair score **max(0, −cos(gₖ,c, gₖ,d))**. Exclude pairs with either gradient norm zero. Compute the excluded percentage per seed and keep the score distribution and per-class replay counts.

Checkpoint / candidate pool —  
Task boundary / dataset / split / M —

| Allocation | n | Mean score | Excluded pairs (%) | Coverage (%) | Pair scores file | Replay draws file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | — | — | — | — | — | — |
| Random | — | — | — | — | — | — |
| Conflict-only | — | — | — | — | — | — |
| Full policy | — | — | — | — | — | — |

### Before and after reconstruction

Appendix `fig:exp_reconstruction`. **CIFAR-100 IID, M = 500.** Copy this table per policy and seed. Compare the classifier before JCR (W₀) with the classifier after JCR (Wᴶ) using the same encoder, images and seen classes. Differences are after minus before.

Full policy with selective aggregation and JCR. Each link opens the evaluation log. Values compare pre_rec with the immediately following round evaluation.

| Seed | After task | O before (%) | O after (%) | ΔO (pp) | N before (%) | N after (%) | ΔN (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 2 | 54.05 | 53.75 | -0.30 | 48.45 | 49.10 | 0.65 |
| [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 3 | 44.60 | 44.45 | -0.15 | 54.50 | 54.70 | 0.20 |
| [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 4 | 43.75 | 43.75 | 0.00 | 45.65 | 45.90 | 0.25 |
| [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 5 | 38.42 | 38.35 | -0.07 | 50.35 | 50.35 | 0.00 |
| [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 2 | 57.25 | 57.00 | -0.25 | 57.30 | 57.80 | 0.50 |
| [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 3 | 51.40 | 51.32 | -0.08 | 48.90 | 48.95 | 0.05 |
| [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 4 | 45.43 | 45.28 | -0.15 | 45.85 | 46.00 | 0.15 |
| [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 5 | 39.56 | 39.51 | -0.05 | 48.25 | 48.40 | 0.15 |
| [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 2 | 58.75 | 58.50 | -0.25 | 57.10 | 57.50 | 0.40 |
| [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 3 | 53.25 | 53.23 | -0.02 | 52.40 | 52.55 | 0.15 |
| [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 4 | 46.82 | 46.85 | 0.03 | 47.30 | 47.30 | 0.00 |
| [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 5 | 40.88 | 40.81 | -0.06 | 48.90 | 49.15 | 0.25 |

### Final task confusion

Appendix `fig:exp_stability`. Copy this matrix for **uniform replay** and **FedDMS** per seed. Map the predicted class to its original task. Record counts and divide each cell by the row total for the figure. Each nonempty normalized row must sum to one. Use the run record for the Oₜ and Nₜ curves.

Method / dataset / split / M / seed —

| True task | Pred. 1 | Pred. 2 | Pred. 3 | Pred. 4 | Pred. 5 | Row total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | — | — | — | — | — | — |
| 2 | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — |
| 4 | — | — | — | — | — | — |
| 5 | — | — | — | — | — | — |

## Resources

Appendix `tab:exp_resources`. **CIFAR-100 IID, five tasks, M = 500 for exemplar methods.** Average each client’s peak exemplar and auxiliary storage separately. Exclude the shared model and count generators as auxiliary state. Sum traffic across all clients in both directions, including broadcasts, updates, generator transfers, assignment and JCR. Use the same hardware and timing window.

Hardware / worker count —  
Timing uses wall_seconds from each run summary. Peak GPU is allocated memory.  
Per-seed logs · [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/run_summary.json) · [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/run_summary.json) · [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/run_summary.json)

| Method | n | Exemplars (MiB/client) | Auxiliary (MiB/client) | Peak GPU (MiB) | Traffic (MiB) | Time (h) | FAA (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Uniform replay](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/run_summary.json) | 1 | — | — | 5395.56 | — | 9.07 | 39.33 |
| FedCBDR | — | — | — | — | — | — | — |
| FEAT-F | — | — | — | — | — | — | — |
| CLIF | — | — | — | — | — | — | — |
| LANDER | — | — | — | — | — | — | — |
| [CAN](results/paper_v2/seed_0/runs/CAN_CIFAR100_IID_Syn1250_Main_S0/20261217T053241000534Z-5ca05a/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S0/run_summary.json) | 1 | — | — | 6326.87 | — | 2.66 | 19.83 |
| FedDMS | 3 | — | — | 5395.14 ± 1.01 | — | 1.00 ± 0.01 | 41.51 ± 0.89 |

### FedDMS overhead

Appendix `tab:exp_overhead`. Each seed cell holds **traffic (MiB) / time (h)** over all five tasks. These costs are already part of the FedDMS total. Times are sums of the logged component seconds divided by 3,600. Assignment traffic and complete end-to-end traffic could not be verified.

| Component | Seed 0 | Seed 1 | Seed 2 | n | Traffic (MiB) | Time (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory assignment | — / 0.024560 | — / 0.026104 | — / 0.030833 | 3 | — | 0.027166 ± 0.003268 |
| Classifier reconstruction | 861.12 / 0.010052 | 861.12 / 0.010145 | 861.12 / 0.010136 | 3 | 861.12 ± 0.00 | 0.010111 ± 0.000051 |

## Figures

Link the raw data and mark each PDF ready after checking its labels, units and seed set. For `fig:exp_curves`, plot the seed mean of Aₜ with bands of one sample SD. Arrange datasets by row and partitions by column.

| Part | Expected file | Data needed | Source path | Ready |
| --- | --- | --- | --- | --- |
| Main | `figures/accuracy_curves.pdf` | A₁–A₅ by dataset, split, method and seed | — | ☐ |
| Main | `figures/sensitivity.pdf` | FAA and FF versus ρ, q and J | — | ☐ |
| Appendix | `figures/reconstruction_effect.pdf` | Oₜ and Nₜ before and after JCR, tasks 2–5 | — | ☐ |
| Appendix | `figures/stability_plasticity.pdf` | Oₜ and Nₜ curves and final task confusion | — | ☐ |
| Appendix | `figures/stewardship_heatmap.pdf` | Client-by-class buffers before task five | — | ☐ |
| Appendix | `figures/gradient_conflict.pdf` | Pair scores, zero-norm exclusions and coverage | — | ☐ |

### Accuracy curves

Copy this table once per dataset and split. Each task column holds the mean ± sample SD of Aₜ across the indicated seeds. The final column of accuracies should match FAA for the same seeds.

**FedDMS** · M = 100 for CIFAR-10 and 500 otherwise. Seed links in the main tables open the source matrices.

| Dataset | Split | Seeds used | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | IID | 0, 1, 2 | 92.47 ± 3.57 | 77.08 ± 4.25 | 66.94 ± 4.70 | 63.28 ± 1.14 | 60.70 ± 2.30 |
| CIFAR-10 | α = 0.5 | 0, 1, 2 | 86.82 ± 10.92 | 72.14 ± 12.35 | 59.02 ± 8.29 | 51.59 ± 4.11 | 52.59 ± 3.41 |
| CIFAR-10 | α = 0.1 | 0, 1, 2 | 81.88 ± 10.86 | 58.68 ± 3.88 | 49.18 ± 13.81 | 39.20 ± 2.36 | 37.68 ± 3.15 |
| CIFAR-100 | IID | 0, 1, 2 | 63.48 ± 1.00 | 55.61 ± 3.64 | 50.47 ± 2.57 | 45.57 ± 1.34 | 41.51 ± 0.89 |
| CIFAR-100 | α = 0.5 | 0, 1, 2 | 61.73 ± 1.01 | 54.43 ± 2.35 | 50.25 ± 1.57 | 44.92 ± 0.88 | 40.62 ± 0.35 |
| CIFAR-100 | α = 0.1 | 0, 1, 2 | 55.72 ± 0.75 | 50.26 ± 2.43 | 44.96 ± 1.83 | 41.26 ± 1.41 | 37.07 ± 0.85 |
| ImageNet-100 | IID | 0, 1, 2 | 58.50 ± 1.28 | 54.37 ± 3.58 | 50.49 ± 2.40 | 45.89 ± 1.73 | 41.01 ± 0.59 |
| ImageNet-100 | α = 0.5 | 0, 1, 2 | 55.67 ± 0.45 | 52.68 ± 3.40 | 49.14 ± 4.01 | 45.06 ± 2.49 | 40.36 ± 0.98 |
| ImageNet-100 | α = 0.1 | 0, 1 | 50.85 ± 0.35 | 46.92 ± 3.78 | 42.82 ± 2.33 | 39.62 ± 1.84 | 35.56 ± 1.61 |

## Run record

Copy this block per method, configuration and seed. If the logs contain the full matrices, enter the file paths and summary metrics here.

### Run ID —

| Field | Value |
| --- | --- |
| Dataset / split / seed / M | — |
| Method or ablation ID / aggregation / JCR | — |
| ρ / q / J and other overrides | — |
| Code revision / configuration file | — |
| Class order / partition / participation files | — |
| Train, calibration and test split IDs | — |
| Generator storage / synthetic examples per task | — |
| Status / last completed task / exclusion reason | — |
| Logs / checkpoints / raw metrics | — |
| Figure data / per-class replay logs | — |

### Global accuracy by task

Enter each accuracy Aₜ,ⱼ (%) on test task j after training through task t. Evaluate over all seen classes without task IDs or client masks. The first five numeric columns contain the 15 measurements needed for the global metrics.

| After task | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | Aₜ | Oₜ | Nₜ | Hₜ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | — | N/A | N/A | N/A | N/A | — | N/A | N/A | N/A |
| 2 | — | — | N/A | N/A | N/A | — | — | — | — |
| 3 | — | — | — | N/A | N/A | — | — | — | — |
| 4 | — | — | — | — | N/A | — | — | — | — |
| 5 | — | — | — | — | — | — | — | — | — |

| Run ID | AIA (%) | FAA (%) | FF (pp) | O₅ (%) | N₅ (%) | H₅ (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| — | — | — | — | — | — | — |

- **Aₜ** is the equal-weight mean of the first t test columns in row t. **AIA** is the mean of A₁ through A₅. **FAA** is A₅.
- **FF** is the mean of four signed drops. For each test task j from 1 to 4, take the highest accuracy in rows j through 4 and subtract its row 5 accuracy. Keep negative drops.
- For t > 1, **Oₜ** is the mean of the first t − 1 test columns, **Nₜ** is the diagonal entry, and **Hₜ** is 2OₜNₜ / (Oₜ + Nₜ). Set Hₜ to zero when both accuracies are zero.

### Per-run measurements

| Quantity | Value or raw file |
| --- | --- |
| Mean slots / depth / mean stewards / measurement boundary | — |
| Classes with ≥1, ≥2 and ≥q stewards / total classes | — |
| Valid pairs / zero-norm pairs / all pairs | — |
| Peak exemplar and auxiliary storage per client (MiB) | — |
| Peak GPU (MiB) / elapsed time (h) | — |
| Upload / download (MiB) | — |
| Assignment traffic (MiB) / time (h) | — |
| JCR traffic (MiB) / time (h) | — |

## Final checks

- [ ] Every reported value links to a completed run. Missing or excluded seeds have a reason.
- [ ] The same seed uses the same task order, client partitions and evaluation data across compared methods.
- [ ] Each run satisfies FAA = (4O₅ + N₅) / 5 before rounding.
- [ ] Paired comparisons use the intersection of the required seeds. Each SD comes from the per-seed values or differences.
- [ ] Reused runs agree across all tables and curves. The six figure files match the final results.
