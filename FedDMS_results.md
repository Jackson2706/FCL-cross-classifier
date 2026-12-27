# FedDMS experiment results

**Main question.** Does FedDMS retain earlier classes better than uniform allocation when both use selective aggregation and joint classifier reconstruction (JCR)? Record the primary difference in final average accuracy, **g₁**, in [Paired comparisons](#paired-comparisons). Check [earlier and current tasks](#earlier-and-current-tasks) to see which tasks account for the difference.

[Setup](#setup) · [Main results](#main-results) · [Ablations](#ablations) · [Memory and sensitivity](#memory-and-sensitivity) · [Diagnostics](#diagnostics) · [Resources](#resources) · [Figures](#figures) · [Run record](#run-record)
**27 December 2026 · 153 completed FedDMS runs.** All 27 main runs now have five task boundaries. On CIFAR-100 IID with selective aggregation and JCR, full allocation averaged 41.51 ± 0.89% FAA versus 40.27 ± 0.47% for uniform allocation. The paired gap **g₁ was 1.24 ± 0.63 pp** across three seeds.

Earlier-task accuracy averaged 39.56% with full allocation and 36.03% with uniform allocation. Current-task accuracy averaged 49.30% and 57.22%, respectively. The advantage in FAA therefore came from retaining earlier tasks.

Across both [Dirichlet splits](#dirichlet-ablations), full allocation with JCR beat uniform allocation on every seed. The mean FAA gain was **1.64 ± 0.31 pp at α = 0.5** and **1.06 ± 0.37 pp at α = 0.1**. Conflict-only allocation with JCR had slightly higher mean FAA than full allocation on both splits (41.24% versus 40.62% and 37.24% versus 37.07%, respectively).

The update uses local completed runs and unrounded seen-class accuracy matrices. Links open the logged W&B run or local file. The tables exclude incomplete attempts and count completed retries once. A1–A3 lack matched FedDMS runs, so the aggregation interaction remains open.

**Baselines (updated 27 December 2026).** The main tables contain 70 current baseline runs and 27 historical LANDER runs. Seed 0 covers all nine dataset and split combinations for Uniform replay, FedCBDR, FEAT-F, CLIF and CAN. At seed 1, FedCBDR and CAN cover all nine combinations, FEAT-F covers CIFAR-10 and CIFAR-100, and Uniform replay has CIFAR-100 IID. Uniform replay now has two seeds at all four CIFAR-100 IID capacity settings. There are no completed current LANDER or baseline seed-2 runs in the local records.

**LANDER revision 2 · historical results only.** All LANDER numbers below predate the revision 3 loss and optimizer corrections. Exclude these runs from final comparisons pending a rerun. CIFAR-100 α = 0.1 ended at 1.00% FAA on each seed, equal to uniform guessing over 100 classes. All 27 matrices agree with the logged post-task evaluations. The cause of the low accuracy remains unverified.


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

LANDER uses NLGenerator with a 10,000-image pool cap, 40 synthesis rounds and 40 generator steps per round. Uniform replay uses federated averaging.

### CIFAR-10 · M = 100

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | [71.76 / 63.28 / 30.61](results/paper_v2/seed_0/runs/UniformReplay_CIFAR10_IID_M100_Main_S0/20261221T043442295335Z-0445b2/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR10_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 71.76 | 63.28 | 30.61 |
| IID | FedCBDR | [49.84 / 41.37 / 38.44](results/paper_v2/seed_0/runs/FedCBDR_CIFAR10_IID_M100_Main_S0/20261218T044226561082Z-a21656/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [59.24 / 44.67 / 48.84](results/paper_v2/seed_1/runs/FedCBDR_CIFAR10_IID_M100_Main_S1/20261225T132304873059Z-fece58/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_IID_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 54.54 ± 6.64 | 43.02 ± 2.33 | 43.64 ± 7.35 |
| IID | FEAT-F | [48.28 / 42.56 / 31.30](results/paper_v2/seed_0/runs/FEAT-F_CIFAR10_IID_M100_Main_S0/20261219T042352567822Z-2627b7/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [55.51 / 44.97 / 26.26](results/paper_v2/seed_1/runs/FEAT-F_CIFAR10_IID_M100_Main_S1/20261226T132014838277Z-7ebfb7/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_IID_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 51.90 ± 5.11 | 43.77 ± 1.70 | 28.78 ± 3.56 |
| IID | CLIF | [44.70 / 39.25 / 45.91](results/paper_v2/seed_0/runs/CLIF_CIFAR10_IID_M100_Main_S0/20261220T052727529791Z-389705/CIFAR10_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR10_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 44.70 | 39.25 | 45.91 |
| IID | LANDER | [29.50 / 11.58 / 37.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_iid_syn10000_main_s0__20261224T121236382967Z-2c223a) | [33.25 / 9.98 / 38.34](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_iid_syn10000_main_s1__20261224T224318606824Z-4c541a) | [30.44 / 10.80 / 36.96](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_iid_syn10000_main_s2__20261225T101004527915Z-391e0b) | 3 | 31.06 ± 1.95 | 10.79 ± 0.80 | 37.71 ± 0.69 |
| IID | CAN | [41.63 / 16.54 / 46.24](results/paper_v2/seed_0/runs/CAN_CIFAR10_IID_Syn1250_Main_S0/20261216T221548540605Z-d498f2/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [33.07 / 13.23 / 19.37](results/paper_v2/seed_1/runs/CAN_CIFAR10_IID_Syn1250_Main_S1/20261224T053840317263Z-b98c82/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_IID_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 37.35 ± 6.06 | 14.89 ± 2.34 | 32.81 ± 18.99 |
| IID | FedDMS | [70.75 / 62.02 / 26.97](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_iid_m100_full_s0__20261216T233227654444Z-64cdf5) | [74.01 / 58.04 / 35.26](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_iid_m100_full_s1__20261217T021932416858Z-a452a1) | [71.52 / 62.03 / 31.79](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_iid_m100_full_s2__20261217T051356931980Z-ad5093) | 3 | 72.09 ± 1.70 | 60.70 ± 2.30 | 31.34 ± 4.16 |
| α = 0.5 | Uniform replay | [60.97 / 57.79 / 33.03](results/paper_v2/seed_0/runs/UniformReplay_CIFAR10_Dir0.5_M100_Main_S0/20261221T080101080089Z-5dc44a/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR10_Dir0.5_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 60.97 | 57.79 | 33.03 |
| α = 0.5 | FedCBDR | [52.61 / 48.25 / 28.11](results/paper_v2/seed_0/runs/FedCBDR_CIFAR10_Dir0.5_M100_Main_S0/20261218T062615804501Z-f33853/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_Dir0.5_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [60.45 / 50.70 / 7.62](results/paper_v2/seed_1/runs/FedCBDR_CIFAR10_Dir0.5_M100_Main_S1/20261225T150709071242Z-bc73aa/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_Dir0.5_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 56.53 ± 5.54 | 49.48 ± 1.73 | 17.87 ± 14.49 |
| α = 0.5 | FEAT-F | [56.10 / 53.50 / 40.38](results/paper_v2/seed_0/runs/FEAT-F_CIFAR10_Dir0.5_M100_Main_S0/20261219T061122599583Z-9a9dee/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_Dir0.5_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [61.40 / 54.87 / 43.33](results/paper_v2/seed_1/runs/FEAT-F_CIFAR10_Dir0.5_M100_Main_S1/20261226T163051417059Z-9ca8a4/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_Dir0.5_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 58.75 ± 3.75 | 54.18 ± 0.97 | 41.85 ± 2.09 |
| α = 0.5 | CLIF | [54.98 / 56.69 / 35.59](results/paper_v2/seed_0/runs/CLIF_CIFAR10_Dir0.5_M100_Main_S0/20261220T070725089645Z-531cc5/CIFAR10_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR10_Dir0.5_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 54.98 | 56.69 | 35.59 |
| α = 0.5 | LANDER | [37.76 / 19.82 / 64.44](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p5_syn10000_main_s0__20261224T130651551092Z-4cd212) | [41.98 / 16.78 / 69.36](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p5_syn10000_main_s1__20261224T233723954954Z-14daef) | [38.48 / 15.96 / 62.91](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p5_syn10000_main_s2__20261225T110208872789Z-9ed20c) | 3 | 39.41 ± 2.26 | 17.52 ± 2.03 | 65.57 ± 3.37 |
| α = 0.5 | CAN | [28.60 / 11.38 / 7.40](results/paper_v2/seed_0/runs/CAN_CIFAR10_Dir0.5_Syn1250_Main_S0/20261217T004637471045Z-7c6f51/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [32.37 / 10.76 / 14.06](results/paper_v2/seed_1/runs/CAN_CIFAR10_Dir0.5_Syn1250_Main_S1/20261224T081841958556Z-6f0cc2/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.5_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 30.49 ± 2.66 | 11.07 ± 0.44 | 10.73 ± 4.71 |
| α = 0.5 | FedDMS | [60.99 / 54.37 / 41.00](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_dir0p5_m100_full_s0__20261217T002949544238Z-3f95ca) | [69.95 / 54.75 / 41.73](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_dir0p5_m100_full_s1__20261217T031925824608Z-5900b6) | [62.36 / 48.66 / 48.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_dir0p5_m100_full_s2__20261217T061153853549Z-b9f722) | 3 | 64.43 ± 4.83 | 52.59 ± 3.41 | 43.76 ± 4.17 |
| α = 0.1 | Uniform replay | [49.13 / 42.32 / 48.80](results/paper_v2/seed_0/runs/UniformReplay_CIFAR10_Dir0.1_M100_Main_S0/20261221T112032774014Z-cb2800/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR10_Dir0.1_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 49.13 | 42.32 | 48.80 |
| α = 0.1 | FedCBDR | [37.12 / 31.97 / 34.36](results/paper_v2/seed_0/runs/FedCBDR_CIFAR10_Dir0.1_M100_Main_S0/20261218T080608821548Z-f1a78a/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_Dir0.1_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [32.89 / 18.50 / 21.89](results/paper_v2/seed_1/runs/FedCBDR_CIFAR10_Dir0.1_M100_Main_S1/20261225T164822516268Z-7766dc/CIFAR10_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR10_Dir0.1_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 35.01 ± 2.99 | 25.23 ± 9.52 | 28.12 ± 8.82 |
| α = 0.1 | FEAT-F | [35.03 / 28.37 / 46.45](results/paper_v2/seed_0/runs/FEAT-F_CIFAR10_Dir0.1_M100_Main_S0/20261219T075641674275Z-7b292b/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_Dir0.1_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [31.69 / 21.96 / 53.11](results/paper_v2/seed_1/runs/FEAT-F_CIFAR10_Dir0.1_M100_Main_S1/20261226T182616795158Z-effbbc/CIFAR10_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR10_Dir0.1_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 33.36 ± 2.37 | 25.16 ± 4.53 | 49.78 ± 4.71 |
| α = 0.1 | CLIF | [33.72 / 26.02 / 51.38](results/paper_v2/seed_0/runs/CLIF_CIFAR10_Dir0.1_M100_Main_S0/20261220T084532211856Z-10b4e6/CIFAR10_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR10_Dir0.1_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 33.72 | 26.02 | 51.38 |
| α = 0.1 | LANDER | [23.01 / 10.98 / 35.06](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p1_syn10000_main_s0__20261224T135926970189Z-74bca9) | [32.07 / 13.41 / 17.39](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p1_syn10000_main_s1__20261225T003024235869Z-4f9983) | [25.35 / 10.79 / 10.48](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar10_dir0p1_syn10000_main_s2__20261225T115323573928Z-121b4b) | 3 | 26.81 ± 4.70 | 11.73 ± 1.46 | 20.98 ± 12.68 |
| α = 0.1 | CAN | [24.80 / 16.89 / 1.77](results/paper_v2/seed_0/runs/CAN_CIFAR10_Dir0.1_Syn1250_Main_S0/20261217T030919177203Z-0963fc/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.1_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [23.46 / 8.95 / 5.20](results/paper_v2/seed_1/runs/CAN_CIFAR10_Dir0.1_Syn1250_Main_S1/20261224T105631562311Z-293287/CIFAR10_CAN_ResNet18_adam_lr0.001_CAN_CIFAR10_Dir0.1_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 24.13 ± 0.94 | 12.92 ± 5.61 | 3.49 ± 2.42 |
| α = 0.1 | FedDMS | [49.08 / 36.99 / 58.33](results/paper_v2/seed_0/runs/FedDMS_CIFAR10_Dir0.1_M100_Full_S0/20261217T012630901344Z-046b49/CIFAR10_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR10_Dir0.1_M100_Full_S0/global_acc_matrix_post_seen_masked.csv) | [57.54 / 34.93 / 63.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_dir0p1_m100_full_s1__20261217T041950896616Z-29161b) | [53.35 / 41.11 / 44.33](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar10_dir0p1_m100_full_s2__20261217T070906088227Z-c0c10b) | 3 | 53.33 ± 4.23 | 37.68 ± 3.15 | 55.49 ± 10.05 |

### CIFAR-100 · M = 500

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | [49.18 / 39.33 / 21.86](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [51.47 / 39.62 / 22.82](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M500_Main_S1/20261223T132621582056Z-f42a73/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 50.32 ± 1.62 | 39.47 ± 0.21 | 22.34 ± 0.68 |
| IID | FedCBDR | [46.52 / 39.35 / 18.48](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M500_Main_S0/20261218T094315971090Z-848758/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [49.11 / 39.34 / 19.41](results/paper_v2/seed_1/runs/FedCBDR_CIFAR100_IID_M500_Main_S1/20261225T182710091694Z-15ae8a/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 47.82 ± 1.83 | 39.34 ± 0.01 | 18.94 ± 0.66 |
| IID | FEAT-F | [43.11 / 34.10 / 1.42](results/paper_v2/seed_0/runs/FEAT-F_CIFAR100_IID_M500_Main_S0/20261219T093819404101Z-53e005/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [44.76 / 34.89 / 1.24](results/paper_v2/seed_1/runs/FEAT-F_CIFAR100_IID_M500_Main_S1/20261226T200724123350Z-de7251/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 43.94 ± 1.17 | 34.50 ± 0.56 | 1.33 ± 0.13 |
| IID | CLIF | [45.06 / 37.88 / 25.10](results/paper_v2/seed_0/runs/CLIF_CIFAR100_IID_M500_Main_S0/20261220T101907936446Z-74d939/CIFAR100_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 45.06 | 37.88 | 25.10 |
| IID | LANDER | [17.18 / 8.90 / 31.40](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_iid_syn10000_main_s0__20261224T145031363836Z-5a5721) | [15.16 / 6.15 / 24.50](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_iid_syn10000_main_s1__20261225T012123323239Z-3aabc8) | [17.34 / 3.63 / 29.85](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_iid_syn10000_main_s2__20261225T124252732483Z-3f2598) | 3 | 16.56 ± 1.22 | 6.23 ± 2.64 | 28.58 ± 3.62 |
| IID | CAN | [32.91 / 19.83 / 11.16](results/paper_v2/seed_0/runs/CAN_CIFAR100_IID_Syn1250_Main_S0/20261217T053241000534Z-5ca05a/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [33.84 / 17.83 / 21.04](results/paper_v2/seed_1/runs/CAN_CIFAR100_IID_Syn1250_Main_S1/20261224T132955446591Z-74a443/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 33.38 ± 0.66 | 18.83 ± 1.41 | 16.10 ± 6.98 |
| IID | FedDMS | [49.36 / 40.75 / 14.69](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s0__20261216T073727749052Z-7bf250) | [51.65 / 41.29 / 14.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s1__20261216T083649224888Z-2cdacd) | [52.98 / 42.48 / 14.64](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s2__20261216T134400808729Z-2a6050) | 3 | 51.33 ± 1.83 | 41.51 ± 0.89 | 14.63 ± 0.06 |
| α = 0.5 | Uniform replay | [49.09 / 39.58 / 20.31](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_Dir0.5_M500_Main_S0/20261221T140423986107Z-ea9b60/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 49.09 | 39.58 | 20.31 |
| α = 0.5 | FedCBDR | [37.73 / 32.70 / 0.40](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_Dir0.5_M500_Main_S0/20261218T115614704307Z-df6a57/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [39.06 / 33.98 / -0.42](results/paper_v2/seed_1/runs/FedCBDR_CIFAR100_Dir0.5_M500_Main_S1/20261225T203807810982Z-bb5551/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_Dir0.5_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 38.40 ± 0.94 | 33.34 ± 0.91 | -0.01 ± 0.58 |
| α = 0.5 | FEAT-F | [42.17 / 33.66 / 0.75](results/paper_v2/seed_0/runs/FEAT-F_CIFAR100_Dir0.5_M500_Main_S0/20261219T115949446634Z-827a81/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [44.73 / 34.07 / 1.71](results/paper_v2/seed_1/runs/FEAT-F_CIFAR100_Dir0.5_M500_Main_S1/20261226T222940597757Z-f9cc15/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_Dir0.5_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 43.45 ± 1.81 | 33.87 ± 0.29 | 1.23 ± 0.68 |
| α = 0.5 | CLIF | [44.75 / 36.84 / 25.10](results/paper_v2/seed_0/runs/CLIF_CIFAR100_Dir0.5_M500_Main_S0/20261220T122508366663Z-dcb4a3/CIFAR100_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 44.75 | 36.84 | 25.10 |
| α = 0.5 | LANDER | [11.97 / 1.82 / 9.45](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p5_syn10000_main_s0__20261224T154356287458Z-f82c11) | [8.74 / 1.01 / 9.00](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p5_syn10000_main_s1__20261225T021418455715Z-1dfab4) | [12.52 / 1.13 / 10.89](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p5_syn10000_main_s2__20261225T133356704338Z-d4835f) | 3 | 11.08 ± 2.05 | 1.32 ± 0.44 | 9.78 ± 0.99 |
| α = 0.5 | CAN | [27.59 / 13.95 / 6.66](results/paper_v2/seed_0/runs/CAN_CIFAR100_Dir0.5_Syn1250_Main_S0/20261217T081222690568Z-15dd61/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [26.92 / 10.65 / 9.65](results/paper_v2/seed_1/runs/CAN_CIFAR100_Dir0.5_Syn1250_Main_S1/20261224T162646134653Z-7ef6b8/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.5_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 27.25 ± 0.47 | 12.30 ± 2.33 | 8.16 ± 2.11 |
| α = 0.5 | FedDMS | [49.15 / 40.39 / 16.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s0__20261216T053340649897Z-218924) | [50.91 / 41.03 / 15.19](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s1__20261216T093701553153Z-eac352) | [51.12 / 40.45 / 17.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s2__20261216T144503468723Z-b025c0) | 3 | 50.39 ± 1.08 | 40.62 ± 0.35 | 16.53 ± 1.22 |
| α = 0.1 | Uniform replay | [41.64 / 36.46 / 13.94](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_Dir0.1_M500_Main_S0/20261221T182809553039Z-58922c/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 41.64 | 36.46 | 13.94 |
| α = 0.1 | FedCBDR | [17.17 / 9.91 / 4.59](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_Dir0.1_M500_Main_S0/20261218T140858087845Z-813201/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [24.88 / 13.18 / 7.68](results/paper_v2/seed_1/runs/FedCBDR_CIFAR100_Dir0.1_M500_Main_S1/20261225T225005138477Z-641f6a/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_Dir0.1_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 21.03 ± 5.46 | 11.54 ± 2.31 | 6.13 ± 2.18 |
| α = 0.1 | FEAT-F | [34.65 / 30.25 / -1.99](results/paper_v2/seed_0/runs/FEAT-F_CIFAR100_Dir0.1_M500_Main_S0/20261219T142219984586Z-36e692/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [36.50 / 32.17 / -2.92](results/paper_v2/seed_1/runs/FEAT-F_CIFAR100_Dir0.1_M500_Main_S1/20261227T005220610168Z-607fea/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_Dir0.1_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 35.58 ± 1.31 | 31.21 ± 1.36 | -2.46 ± 0.66 |
| α = 0.1 | CLIF | [28.80 / 23.78 / 19.59](results/paper_v2/seed_0/runs/CLIF_CIFAR100_Dir0.1_M500_Main_S0/20261220T143224470599Z-537637/CIFAR100_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 28.80 | 23.78 | 19.59 |
| α = 0.1 | LANDER | [5.68 / 1.00 / 4.06](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p1_syn10000_main_s0__20261224T163741098608Z-4d72c2) | [5.03 / 1.00 / 3.46](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p1_syn10000_main_s1__20261225T030728363964Z-697d2b) | [5.73 / 1.00 / 4.25](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_cifar100_dir0p1_syn10000_main_s2__20261225T142526444702Z-0273c0) | 3 | 5.48 ± 0.39 | 1.00 ± 0.00 | 3.92 ± 0.41 |
| α = 0.1 | CAN | [14.39 / 4.20 / 5.02](results/paper_v2/seed_0/runs/CAN_CIFAR100_Dir0.1_Syn1250_Main_S0/20261217T105524219675Z-e80518/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.1_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [12.99 / 2.88 / 6.00](results/paper_v2/seed_1/runs/CAN_CIFAR100_Dir0.1_Syn1250_Main_S1/20261224T192532085681Z-d01cb2/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_Dir0.1_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 13.69 ± 0.99 | 3.54 ± 0.93 | 5.51 ± 0.69 |
| α = 0.1 | FedDMS | [44.62 / 36.27 / 21.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s0__20261216T063404265091Z-875016) | [46.46 / 37.96 / 19.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s1__20261216T124334793335Z-a77abf) | [46.48 / 36.98 / 21.81](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s2__20261216T154631349316Z-b6993b) | 3 | 45.85 ± 1.07 | 37.07 ± 0.85 | 20.75 ± 1.51 |

### ImageNet-100 · M = 500

| Split | Method | Seed 0 | Seed 1 | Seed 2 | n | AIA ↑ | FAA ↑ | FF ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | Uniform replay | [49.41 / 37.70 / 29.58](results/paper_v2/seed_0/runs/UniformReplay_ImageNet100_IID_M500_Main_S0/20261221T223350536467Z-e37ddb/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_ImageNet100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 49.41 | 37.70 | 29.58 |
| IID | FedCBDR | [46.66 / 39.34 / 25.35](results/paper_v2/seed_0/runs/FedCBDR_ImageNet100_IID_M500_Main_S0/20261218T161800588774Z-9dfcfd/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [44.10 / 39.04 / 24.73](results/paper_v2/seed_1/runs/FedCBDR_ImageNet100_IID_M500_Main_S1/20261226T010103084546Z-a585eb/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 45.38 ± 1.81 | 39.19 ± 0.21 | 25.04 ± 0.44 |
| IID | FEAT-F | [45.49 / 35.34 / 2.22](results/paper_v2/seed_0/runs/FEAT-F_ImageNet100_IID_M500_Main_S0/20261219T164249491467Z-56306e/IMAGENET100_FEAT_ResNet18_adam_lr0.001_FEAT-F_ImageNet100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 45.49 | 35.34 | 2.22 |
| IID | CLIF | [46.60 / 37.16 / 31.33](results/paper_v2/seed_0/runs/CLIF_ImageNet100_IID_M500_Main_S0/20261220T163824989305Z-570196/IMAGENET100_CLIF_ResNet18_adam_lr0.001_CLIF_ImageNet100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 46.60 | 37.16 | 31.33 |
| IID | LANDER | [27.73 / 11.40 / 58.90](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_iid_syn10000_main_s0__20261224T173106691306Z-ce2b1c) | [23.92 / 10.60 / 48.18](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_iid_syn10000_main_s1__20261225T051101225673Z-05e77b) | [27.34 / 11.90 / 56.70](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_iid_syn10000_main_s2__20261225T151700796406Z-1b2ed1) | 3 | 26.33 ± 2.09 | 11.30 ± 0.66 | 54.59 ± 5.66 |
| IID | CAN | [33.09 / 19.64 / 7.77](results/paper_v2/seed_0/runs/CAN_ImageNet100_IID_Syn1250_Main_S0/20261217T134156828709Z-525a48/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_IID_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [30.69 / 17.92 / 7.60](results/paper_v2/seed_1/runs/CAN_ImageNet100_IID_Syn1250_Main_S1/20261224T223020231219Z-11bbbc/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_IID_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 31.89 ± 1.70 | 18.78 ± 1.22 | 7.69 ± 0.12 |
| IID | FedDMS | [51.51 / 40.48 / 21.85](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_iid_m500_full_s0__20261217T080421634029Z-8f422f) | [48.70 / 41.64 / 19.32](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_iid_m500_full_s1__20261217T141925311705Z-540c6f) | [49.94 / 40.90 / 21.02](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_iid_m500_full_s2__20261217T203117021022Z-c3544e) | 3 | 50.05 ± 1.41 | 41.01 ± 0.59 | 20.73 ± 1.29 |
| α = 0.5 | Uniform replay | [49.65 / 40.12 / 23.98](results/paper_v2/seed_0/runs/UniformReplay_ImageNet100_Dir0.5_M500_Main_S0/20261222T104733325627Z-23c783/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_ImageNet100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 49.65 | 40.12 | 23.98 |
| α = 0.5 | FedCBDR | [38.87 / 35.38 / -1.52](results/paper_v2/seed_0/runs/FedCBDR_ImageNet100_Dir0.5_M500_Main_S0/20261218T202235709527Z-1bed5a/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [36.59 / 32.02 / -0.80](results/paper_v2/seed_1/runs/FedCBDR_ImageNet100_Dir0.5_M500_Main_S1/20261226T050457132123Z-04bcb2/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_Dir0.5_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 37.73 ± 1.62 | 33.70 ± 2.38 | -1.16 ± 0.51 |
| α = 0.5 | FEAT-F | [43.52 / 34.98 / 0.73](results/paper_v2/seed_0/runs/FEAT-F_ImageNet100_Dir0.5_M500_Main_S0/20261219T210138735437Z-d3f2df/IMAGENET100_FEAT_ResNet18_adam_lr0.001_FEAT-F_ImageNet100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 43.52 | 34.98 | 0.73 |
| α = 0.5 | CLIF | [45.42 / 38.52 / 25.50](results/paper_v2/seed_0/runs/CLIF_ImageNet100_Dir0.5_M500_Main_S0/20261220T203912471482Z-161f98/IMAGENET100_CLIF_ResNet18_adam_lr0.001_CLIF_ImageNet100_Dir0.5_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 45.42 | 38.52 | 25.50 |
| α = 0.5 | LANDER | [20.68 / 2.88 / 35.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p5_syn10000_main_s0__20261224T191541863218Z-ace28e) | [20.17 / 3.34 / 36.18](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p5_syn10000_main_s1__20261225T064904068752Z-cff261) | [20.65 / 2.50 / 27.88](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p5_syn10000_main_s2__20261226T190818077227Z-af4947) | 3 | 20.50 ± 0.28 | 2.91 ± 0.42 | 33.20 ± 4.62 |
| α = 0.5 | CAN | [27.75 / 15.80 / 3.90](results/paper_v2/seed_0/runs/CAN_ImageNet100_Dir0.5_Syn1250_Main_S0/20261217T183852049775Z-e038ac/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_Dir0.5_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [30.17 / 19.54 / 2.88](results/paper_v2/seed_1/runs/CAN_ImageNet100_Dir0.5_Syn1250_Main_S1/20261225T032359105451Z-0ceb02/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_Dir0.5_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 28.96 ± 1.71 | 17.67 ± 2.64 | 3.39 ± 0.72 |
| α = 0.5 | FedDMS | [49.98 / 40.66 / 21.25](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p5_m500_full_s0__20261217T100820096599Z-68566c) | [46.15 / 39.26 / 20.40](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p5_m500_full_s1__20261217T162252809466Z-e5efec) | [49.62 / 41.16 / 21.45](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p5_m500_full_s2__20261217T223244212826Z-013c60) | 3 | 48.58 ± 2.12 | 40.36 ± 0.98 | 21.03 ± 0.56 |
| α = 0.1 | Uniform replay | [44.86 / 38.32 / 15.28](results/paper_v2/seed_0/runs/UniformReplay_ImageNet100_Dir0.1_M500_Main_S0/20261222T221718015941Z-fe0dd8/IMAGENET100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_ImageNet100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 44.86 | 38.32 | 15.28 |
| α = 0.1 | FedCBDR | [23.51 / 20.20 / 2.05](results/paper_v2/seed_0/runs/FedCBDR_ImageNet100_Dir0.1_M500_Main_S0/20261219T002354109709Z-67ab20/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [25.77 / 22.64 / -1.85](results/paper_v2/seed_1/runs/FedCBDR_ImageNet100_Dir0.1_M500_Main_S1/20261226T090604594634Z-f5c418/IMAGENET100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_ImageNet100_Dir0.1_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 24.64 ± 1.60 | 21.42 ± 1.73 | 0.10 ± 2.76 |
| α = 0.1 | FEAT-F | [35.10 / 30.50 / -0.40](results/paper_v2/seed_0/runs/FEAT-F_ImageNet100_Dir0.1_M500_Main_S0/20261220T011551334344Z-61f095/IMAGENET100_FEAT_ResNet18_adam_lr0.001_FEAT-F_ImageNet100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 35.10 | 30.50 | -0.40 |
| α = 0.1 | CLIF | [31.28 / 25.40 / 25.85](results/paper_v2/seed_0/runs/CLIF_ImageNet100_Dir0.1_M500_Main_S0/20261221T003710289921Z-a64528/IMAGENET100_CLIF_ResNet18_adam_lr0.001_CLIF_ImageNet100_Dir0.1_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 31.28 | 25.40 | 25.85 |
| α = 0.1 | LANDER | [9.20 / 1.14 / 6.88](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p1_syn10000_main_s0__20261224T210036731804Z-387f20) | [8.50 / 1.18 / 6.35](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p1_syn10000_main_s1__20261225T082943043713Z-7ede17) | [6.87 / 1.00 / 5.58](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/lander_imagenet100_dir0p1_syn10000_main_s2__20261226T205022239893Z-e1aaf5) | 3 | 8.19 ± 1.20 | 1.11 ± 0.09 | 6.27 ± 0.65 |
| α = 0.1 | CAN | [11.16 / 2.44 / 5.20](results/paper_v2/seed_0/runs/CAN_ImageNet100_Dir0.1_Syn1250_Main_S0/20261217T234335058035Z-0f5104/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_Dir0.1_Syn1250_Main_S0/global_acc_matrix_post_seen_masked.csv) | [15.15 / 6.12 / 2.80](results/paper_v2/seed_1/runs/CAN_ImageNet100_Dir0.1_Syn1250_Main_S1/20261225T082234087968Z-a49eab/IMAGENET100_CAN_ResNet18_adam_lr0.001_CAN_ImageNet100_Dir0.1_Syn1250_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 13.16 ± 2.82 | 4.28 ± 2.60 | 4.00 ± 1.70 |
| α = 0.1 | FedDMS | [44.56 / 36.70 / 22.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p1_m500_full_s0__20261217T121413692880Z-09067e) | [41.75 / 34.42 / 24.63](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p1_m500_full_s1__20261217T182745812735Z-9f7f3e) | [43.40 / 35.58 / 24.47](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_imagenet100_dir0p1_m500_full_s2__20261218T003602605003Z-67db62) | 3 | 43.24 ± 1.41 | 35.57 ± 1.14 | 23.98 ± 1.00 |

## Ablations

Main paper `tab:exp_ablation`. **CIFAR-100 IID, M = 500.** Each seed cell holds **FAA (%) / FF (pp)**. The uniform control shares the local training procedure with FedDMS. Keep it separate from the uniform replay baseline above.

| ID | Allocation | Old rows | JCR | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Uniform | Ordinary | Off | — | — | — | — | — | — |
| A2 | Random | Ordinary | Off | — | — | — | — | — | — |
| A3 | Conflict-only | Ordinary | Off | — | — | — | — | — | — |
| A4 | Uniform | Selective | Off | [39.99 / 21.70](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-norec_s0__20261218T025402821701Z-ebbda0) | [39.97 / 22.23](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-norec_s1__20261218T095104452819Z-8c1348) | [40.93 / 22.99](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-norec_s2__20261218T201536452819Z-103f04) | 3 | 40.30 ± 0.55 | 22.30 ± 0.65 |
| A5 | Random | Selective | Off | [40.81 / 14.02](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-norec_s0__20261218T045238689429Z-cb70c7) | [40.22 / 14.32](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-norec_s1__20261218T114943279396Z-38666f) | [42.34 / 15.26](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-norec_s2__20261218T234922761042Z-d1aba6) | 3 | 41.12 ± 1.09 | 14.54 ± 0.65 |
| A6 | Conflict-only | Selective | Off | [41.21 / 13.47](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-norec_s0__20261218T065028797205Z-2dad74) | [40.76 / 13.22](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-norec_s1__20261218T134717568754Z-9c42bd) | [42.82 / 14.65](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-norec_s2__20261219T015151789341Z-8c02d9) | 3 | 41.60 ± 1.08 | 13.78 ± 0.76 |
| A7 | Full policy | Selective | Off | [41.26 / 13.62](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_aggaware-gated-norec_s0__20261218T085027880241Z-721c18) | [40.84 / 14.40](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_aggaware-gated-norec_s1__20261218T154918540753Z-034fa8) | [42.45 / 15.09](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_aggaware-gated-norec_s2__20261219T035308404387Z-315ef4) | 3 | 41.52 ± 0.84 | 14.37 ± 0.73 |
| A8 | Uniform | Selective | On | [40.23 / 21.78](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s0__20261218T035250685130Z-1be567) | [39.82 / 22.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s1__20261218T105001165078Z-e5b726) | [40.76 / 23.74](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s2__20261218T222940882902Z-f006bb) | 3 | 40.27 ± 0.47 | 22.51 ± 1.07 |
| A9 | Random | Selective | On | [41.39 / 14.51](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s0__20261218T055101112819Z-45fa48) | [40.66 / 14.30](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s1__20261218T124820101008Z-6ce488) | [42.53 / 14.80](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s2__20261219T005223873575Z-09f819) | 3 | 41.53 ± 0.94 | 14.54 ± 0.25 |
| A10 | Conflict-only | Selective | On | [41.40 / 13.79](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s0__20261218T075001089327Z-c177c1) | [41.22 / 13.76](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s1__20261218T144805749208Z-18ef5e) | [42.04 / 15.64](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s2__20261219T025210148691Z-b50108) | 3 | 41.55 ± 0.43 | 14.40 ± 1.08 |
| A11 | Full policy | Selective | On | [40.75 / 14.69](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s0__20261216T073727749052Z-7bf250) | [41.29 / 14.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s1__20261216T083649224888Z-2cdacd) | [42.48 / 14.64](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s2__20261216T134400808729Z-2a6050) | 3 | 41.51 ± 0.89 | 14.63 ± 0.06 |

### Earlier and current tasks

Main paper `tab:exp_oldnew`. For the four selective aggregation runs with JCR enabled, enter **O₅ / N₅ / H₅** in each seed cell. All three values are percentages.

| ID | Allocation | Seed 0 | Seed 1 | Seed 2 | n | Earlier O₅ | Current N₅ | Harmonic H₅ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A8 | Uniform | [35.51 / 59.10 / 44.37](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s0__20261218T035250685130Z-1be567) | [36.26 / 54.05 / 43.40](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s1__20261218T105001165078Z-e5b726) | [36.32 / 58.50 / 44.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_uniform-gated-rec_s2__20261218T222940882902Z-f006bb) | 3 | 36.03 ± 0.45 | 57.22 ± 2.76 | 44.20 ± 0.72 |
| A9 | Random | [38.06 / 54.70 / 44.89](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s0__20261218T055101112819Z-45fa48) | [38.88 / 47.80 / 42.88](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s1__20261218T124820101008Z-6ce488) | [40.55 / 50.45 / 44.96](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_random-gated-rec_s2__20261219T005223873575Z-09f819) | 3 | 39.16 ± 1.27 | 50.98 ± 3.48 | 44.24 ± 1.18 |
| A10 | Conflict-only | [39.06 / 50.75 / 44.15](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s0__20261218T075001089327Z-c177c1) | [40.10 / 45.70 / 42.72](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s1__20261218T144805749208Z-18ef5e) | [40.45 / 48.40 / 44.07](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_conflict-gated-rec_s2__20261219T025210148691Z-b50108) | 3 | 39.87 ± 0.72 | 48.28 ± 2.53 | 43.64 ± 0.80 |
| A11 | Full policy | [38.35 / 50.35 / 43.54](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s0__20261216T073727749052Z-7bf250) | [39.51 / 48.40 / 43.51](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s1__20261216T083649224888Z-2cdacd) | [40.81 / 49.15 / 44.59](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s2__20261216T134400808729Z-2a6050) | 3 | 39.56 ± 1.23 | 49.30 ± 0.98 | 43.88 ± 0.62 |

## Paired comparisons

Appendix `tab:exp_contrasts`. Subtract FAA values using the ablation IDs above. Report differences in **pp**. For each row, include only seeds that have all terms in the formula.

| Contrast | Calculation per seed | Seed 0 | Seed 1 | Seed 2 | n | Mean ± SD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random − uniform, JCR off | A5 − A4 | 0.82 | 0.25 | 1.41 | 3 | 0.83 ± 0.58 |
| Conflict-only − random, JCR off | A6 − A5 | 0.40 | 0.54 | 0.48 | 3 | 0.47 ± 0.07 |
| Full − conflict-only, JCR off | A7 − A6 | 0.05 | 0.08 | -0.37 | 3 | -0.08 ± 0.25 |
| Aggregation interaction Δint | (A6 − A3) − (A4 − A1) | — | — | — | — | — |
| Full − uniform, JCR off · g₀ | A7 − A4 | 1.27 | 0.87 | 1.52 | 3 | 1.22 ± 0.33 |
| **Full − uniform, JCR on · g₁** | **A11 − A8** | 0.52 | 1.47 | 1.72 | 3 | 1.24 ± 0.63 |
| Change in gap · g₁ − g₀ | (A11 − A8) − (A7 − A4) | -0.75 | 0.60 | 0.20 | 3 | 0.02 ± 0.69 |

A positive g₁ favors full assignment. A positive g₁ − g₀ means the signed gap shifted in favor of full assignment with JCR. Check each policy’s FAA separately to see whether it improved.

### Dirichlet ablations

CIFAR-100, M = 500. IDs follow the IID table. Each seed shows FAA (%) / FF (pp). Only completed seeds contribute. A11 reuses the main runs.

| Split | ID | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dir0.5 | A4 | [38.59 / 24.35](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-norec_s0__20261220T192608382136Z-7eba60) | [38.63 / 23.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-norec_s1__20261221T090205770227Z-8e8c6f) | [39.27 / 25.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-norec_s2__20261221T224950930734Z-241abf) | 3 | 38.83 ± 0.38 | 24.48 ± 1.01 |
| Dir0.5 | A5 | [38.56 / 19.98](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-norec_s0__20261220T231725591419Z-dd68bf) | [39.53 / 18.61](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-norec_s1__20261221T125508147219Z-34193a) | [40.22 / 19.68](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-norec_s2__20261222T024503837693Z-0c1bb5) | 3 | 39.44 ± 0.83 | 19.42 ± 0.72 |
| Dir0.5 | A6 | [40.35 / 15.59](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-norec_s0__20261221T030823003313Z-6ca514) | [41.45 / 14.83](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-norec_s1__20261221T165011443333Z-578cef) | [40.68 / 17.09](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-norec_s2__20261222T063851923834Z-b71bc2) | 3 | 40.83 ± 0.56 | 15.83 ± 1.15 |
| Dir0.5 | A7 | [40.47 / 15.07](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_aggaware-gated-norec_s0__20261221T070401723303Z-84a37f) | [40.99 / 14.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_aggaware-gated-norec_s1__20261221T205017047115Z-d7250c) | [41.17 / 16.81](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_aggaware-gated-norec_s2__20261222T103912959226Z-47dc5d) | 3 | 40.88 ± 0.36 | 15.57 ± 1.08 |
| Dir0.5 | A8 | [38.46 / 24.09](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-rec_s0__20261220T212122295524Z-eeea1f) | [39.35 / 22.91](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-rec_s1__20261221T105743747759Z-b3c67e) | [39.14 / 25.62](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_uniform-gated-rec_s2__20261222T004604289108Z-3e24e4) | 3 | 38.98 ± 0.47 | 24.21 ± 1.36 |
| Dir0.5 | A9 | [38.63 / 19.44](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-rec_s0__20261221T011218995264Z-bcce7d) | [39.72 / 18.31](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-rec_s1__20261221T145152094653Z-8ea3ad) | [39.87 / 19.69](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_random-gated-rec_s2__20261222T044137543702Z-fc795b) | 3 | 39.41 ± 0.68 | 19.15 ± 0.73 |
| Dir0.5 | A10 | [40.84 / 15.44](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-rec_s0__20261221T050541703716Z-3d33e0) | [41.72 / 14.21](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-rec_s1__20261221T184941491665Z-c2584b) | [41.17 / 17.25](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_conflict-gated-rec_s2__20261222T083842095741Z-7d6510) | 3 | 41.24 ± 0.44 | 15.63 ± 1.53 |
| Dir0.5 | A11 | [40.39 / 16.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s0__20261216T053340649897Z-218924) | [41.03 / 15.19](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s1__20261216T093701553153Z-eac352) | [40.45 / 17.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s2__20261216T144503468723Z-b025c0) | 3 | 40.62 ± 0.35 | 16.53 ± 1.22 |
| Dir0.1 | A4 | [34.69 / 26.02](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-norec_s0__20261220T202354835406Z-da4625) | [36.64 / 22.51](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-norec_s1__20261221T095957187152Z-455f7e) | [36.13 / 24.33](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-norec_s2__20261221T234757331524Z-c2298f) | 3 | 35.82 ± 1.01 | 24.29 ± 1.76 |
| Dir0.1 | A5 | [34.44 / 26.47](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-norec_s0__20261221T001452185675Z-a5cc3d) | [37.50 / 22.29](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-norec_s1__20261221T135324951050Z-a077a6) | [36.55 / 23.40](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-norec_s2__20261222T034345654887Z-dedc26) | 3 | 36.16 ± 1.57 | 24.05 ± 2.17 |
| Dir0.1 | A6 | [35.19 / 21.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-norec_s0__20261221T040755395358Z-ad10a3) | [37.91 / 17.58](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-norec_s1__20261221T175008782609Z-56aef0) | [36.67 / 20.73](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-norec_s2__20261222T073924677997Z-c8feb2) | 3 | 36.59 ± 1.36 | 19.95 ± 2.10 |
| Dir0.1 | A7 | [35.70 / 22.35](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_aggaware-gated-norec_s0__20261221T080338871366Z-23a092) | [38.72 / 17.89](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_aggaware-gated-norec_s1__20261221T215034503415Z-d80224) | [36.89 / 20.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_aggaware-gated-norec_s2__20261222T113835267394Z-2941c2) | 3 | 37.10 ± 1.52 | 20.36 ± 2.27 |
| Dir0.1 | A8 | [34.84 / 26.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-rec_s0__20261220T221918823498Z-a3d120) | [36.92 / 23.50](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-rec_s1__20261221T115640999632Z-791d9b) | [36.28 / 24.91](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_uniform-gated-rec_s2__20261222T014516167295Z-a58af3) | 3 | 36.01 ± 1.07 | 24.99 ± 1.53 |
| Dir0.1 | A9 | [34.01 / 27.49](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-rec_s0__20261221T021020911002Z-80f9c2) | [36.52 / 23.24](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-rec_s1__20261221T155049307796Z-600e59) | [35.89 / 25.51](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_random-gated-rec_s2__20261222T054035147007Z-2f8e35) | 3 | 35.47 ± 1.31 | 25.41 ± 2.13 |
| Dir0.1 | A10 | [35.90 / 22.19](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-rec_s0__20261221T060544538572Z-524b6f) | [37.88 / 19.46](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-rec_s1__20261221T195014258706Z-4cd7f3) | [37.94 / 20.32](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_conflict-gated-rec_s2__20261222T093950102990Z-ab49f4) | 3 | 37.24 ± 1.16 | 20.66 ± 1.39 |
| Dir0.1 | A11 | [36.27 / 21.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s0__20261216T063404265091Z-875016) | [37.96 / 19.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s1__20261216T124334793335Z-a77abf) | [36.98 / 21.81](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s2__20261216T154631349316Z-b6993b) | 3 | 37.07 ± 0.85 | 20.75 ± 1.51 |

#### Matched FAA differences

Each cell reports the mean ± sample SD in percentage points over seeds 0, 1 and 2. Differences use the same seed, class order and client partition.

| Split | g₀ · A7 − A4 | g₁ · A11 − A8 | g₁ − g₀ | Seed 0 g₁ | Seed 1 g₁ | Seed 2 g₁ |
| --- | --- | --- | --- | --- | --- | --- |
| Dir0.5 | 2.05 ± 0.27 | 1.64 ± 0.31 | -0.41 ± 0.40 | 1.93 | 1.68 | 1.31 |
| Dir0.1 | 1.28 ± 0.70 | 1.06 ± 0.37 | -0.23 ± 0.74 | 1.43 | 1.04 | 0.70 |

#### Earlier and current tasks with JCR

| Split | ID | n | Earlier O₅ (%) | Current N₅ (%) | Harmonic H₅ (%) |
| --- | --- | --- | --- | --- | --- |
| Dir0.5 | A8 | 3 | 34.21 ± 1.04 | 58.07 ± 2.46 | 43.02 ± 0.39 |
| Dir0.5 | A9 | 3 | 35.73 ± 1.22 | 54.10 ± 1.56 | 43.01 ± 0.45 |
| Dir0.5 | A10 | 3 | 38.34 ± 1.24 | 52.85 ± 2.75 | 44.39 ± 0.15 |
| Dir0.5 | A11 | 3 | 37.63 ± 1.21 | 52.58 ± 3.38 | 43.81 ± 0.38 |
| Dir0.1 | A8 | 3 | 30.91 ± 2.03 | 56.42 ± 3.19 | 39.85 ± 1.00 |
| Dir0.1 | A9 | 3 | 30.15 ± 2.38 | 56.75 ± 3.77 | 39.26 ± 1.31 |
| Dir0.1 | A10 | 3 | 32.76 ± 2.12 | 55.17 ± 3.35 | 41.01 ± 1.03 |
| Dir0.1 | A11 | 3 | 32.75 ± 1.58 | 54.35 ± 2.08 | 40.82 ± 0.63 |

## Memory and sensitivity

### Per-client capacity

Main paper `tab:exp_budget`. **CIFAR-100 IID.** Seed cells hold **FAA (%) / FF (pp)**. Use the same measurement boundary across runs. Slots are occupied examples per client, depth is examples per nonempty client–class pair, and stewards are clients per earlier class.

Memory measured after task 4, before training task 5. Depth is the total number of retained examples divided by the number of occupied client–class pairs.

| M | Method | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Slots | Depth | Stewards |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Uniform replay | [27.33 / 43.79](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M100_Main_S0/20261216T094017457136Z-e74c6b/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | [26.49 / 45.71](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M100_Main_S1/20261223T173021485601Z-79f531/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 26.91 ± 0.59 | 44.75 ± 1.36 | 100.00 ± 0.00 ([Seed 0](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M100_Main_S0/20261216T094017457136Z-e74c6b/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M100_Main_S1/20261223T173021485601Z-79f531/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M100_Main_S1/v2_memory.jsonl)) | 1.25 ± 0.00 | 20.00 ± 0.00 |
| 100 | FedCBDR | [30.57 / 25.29](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M100_Main_S0/20261223T071057436220Z-88f373/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M100_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 30.57 | 25.29 | — | — | — |
| 100 | FedDMS | [33.02 / 32.51](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m100_full_s0__20261220T103531858282Z-d229ee) | [32.53 / 32.42](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m100_full_s1__20261220T132855730820Z-d3c9bf) | [32.29 / 36.05](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m100_full_s2__20261220T162927306104Z-5e2df2) | 3 | 32.61 ± 0.37 | 33.66 ± 2.07 | 100.00 ± 0.00 | 3.83 ± 0.06 | 6.53 ± 0.11 |
| 200 | Uniform replay | [32.25 / 35.44](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M200_Main_S0/20261216T123936057149Z-a5ebad/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S0/global_acc_matrix_post_seen_masked.csv) | [32.36 / 35.62](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M200_Main_S1/20261223T202255927385Z-959d59/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 32.30 ± 0.08 | 35.53 ± 0.13 | 200.00 ± 0.00 ([Seed 0](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M200_Main_S0/20261216T123936057149Z-a5ebad/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M200_Main_S1/20261223T202255927385Z-959d59/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M200_Main_S1/v2_memory.jsonl)) | 2.50 ± 0.00 | 20.00 ± 0.00 |
| 200 | FedCBDR | [34.73 / 24.90](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M200_Main_S0/20261223T085401255608Z-7c88f7/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M200_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 34.73 | 24.90 | — | — | — |
| 200 | FedDMS | [36.68 / 24.78](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m200_full_s0__20261220T113217672031Z-8e3104) | [36.32 / 24.99](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m200_full_s1__20261220T143109271377Z-027667) | [37.69 / 26.14](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m200_full_s2__20261220T172733815228Z-eaacdf) | 3 | 36.90 ± 0.71 | 25.30 ± 0.73 | 200.00 ± 0.00 | 6.56 ± 0.07 | 7.62 ± 0.08 |
| 500 | Uniform replay | [39.33 / 21.86](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [39.62 / 22.82](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M500_Main_S1/20261223T132621582056Z-f42a73/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 39.47 ± 0.21 | 22.34 ± 0.68 | 500.00 ± 0.00 ([Seed 0](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M500_Main_S1/20261223T132621582056Z-f42a73/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S1/v2_memory.jsonl)) | 6.25 ± 0.00 | 20.00 ± 0.00 |
| 500 | FedCBDR | [39.35 / 18.48](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M500_Main_S0/20261218T094315971090Z-848758/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S0/global_acc_matrix_post_seen_masked.csv) | [39.34 / 19.41](results/paper_v2/seed_1/runs/FedCBDR_CIFAR100_IID_M500_Main_S1/20261225T182710091694Z-15ae8a/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 39.34 ± 0.01 | 18.94 ± 0.66 | — | — | — |
| 500 | FedDMS | [40.75 / 14.69](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s0__20261216T073727749052Z-7bf250) | [41.29 / 14.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s1__20261216T083649224888Z-2cdacd) | [42.48 / 14.64](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m500_full_s2__20261216T134400808729Z-2a6050) | 3 | 41.51 ± 0.89 | 14.63 ± 0.06 | 500.00 ± 0.00 | 13.82 ± 0.02 | 9.04 ± 0.01 |
| 1000 | Uniform replay | [43.61 / 13.54](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M1000_Main_S0/20261216T153824214477Z-c82340/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S0/global_acc_matrix_post_seen_masked.csv) | [43.69 / 13.51](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M1000_Main_S1/20261223T231634905824Z-3ceaca/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S1/global_acc_matrix_post_seen_masked.csv) | — | 2 | 43.65 ± 0.06 | 13.53 ± 0.02 | 1000.00 ± 0.00 ([Seed 0](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M1000_Main_S0/20261216T153824214477Z-c82340/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M1000_Main_S1/20261223T231634905824Z-3ceaca/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M1000_Main_S1/v2_memory.jsonl)) | 12.50 ± 0.00 | 20.00 ± 0.00 |
| 1000 | FedCBDR | [43.15 / 13.91](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M1000_Main_S0/20261223T104601997719Z-7b2f2f/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M1000_Main_S0/global_acc_matrix_post_seen_masked.csv) | — | — | 1 | 43.15 | 13.91 | — | — | — |
| 1000 | FedDMS | [43.00 / 11.33](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m1000_full_s0__20261220T122949103659Z-6bfaf2) | [42.69 / 10.24](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m1000_full_s1__20261220T152926139005Z-58a210) | [44.22 / 11.34](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_iid_m1000_full_s2__20261220T182600695056Z-df33c5) | 3 | 43.30 ± 0.81 | 10.97 ± 0.63 | 898.50 ± 1.30 | 22.50 ± 0.00 | 9.98 ± 0.01 |

#### FedDMS memory on CIFAR-100 Dirichlet splits

Seed cells show FAA (%) / FF (pp). All budgets now include seeds 0, 1 and 2. M = 500 reuses the main runs.

| Split | M | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Slots | Depth | Stewards |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dir0.5 | 100 | [29.21 / 37.88](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m100_full_s0__20261223T062251535233Z-3df09e) | [29.56 / 36.94](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m100_full_s1__20261223T121914482180Z-f02b16) | [29.29 / 39.62](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m100_full_s2__20261223T231601022319Z-38e4dc) | 3 | 29.35 ± 0.18 | 38.15 ± 1.36 | 100.00 ± 0.00 | 3.98 ± 0.05 | 6.28 ± 0.08 |
| Dir0.5 | 200 | [34.38 / 28.79](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m200_full_s0__20261223T072138171549Z-bc3139) | [34.59 / 28.05](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m200_full_s1__20261223T131806367779Z-b63d18) | [34.46 / 30.14](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m200_full_s2__20261224T001524326316Z-9c0b84) | 3 | 34.48 ± 0.11 | 28.99 ± 1.06 | 200.00 ± 0.00 | 7.15 ± 0.15 | 6.99 ± 0.15 |
| Dir0.5 | 500 | [40.39 / 16.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s0__20261216T053340649897Z-218924) | [41.03 / 15.19](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s1__20261216T093701553153Z-eac352) | [40.45 / 17.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s2__20261216T144503468723Z-b025c0) | 3 | 40.62 ± 0.35 | 16.53 ± 1.22 | 500.00 ± 0.00 | 15.53 ± 0.13 | 8.05 ± 0.07 |
| Dir0.5 | 1000 | [43.30 / 9.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m1000_full_s0__20261223T082115815711Z-22b142) | [43.85 / 9.66](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m1000_full_s1__20261223T141738455282Z-64456f) | [44.55 / 9.43](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m1000_full_s2__20261224T011457711114Z-1f0f15) | 3 | 43.90 ± 0.63 | 9.55 ± 0.12 | 989.62 ± 3.66 | 28.03 ± 0.06 | 8.82 ± 0.01 |
| Dir0.1 | 100 | [24.57 / 39.78](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m100_full_s0__20261223T092223511121Z-8a135b) | [24.71 / 40.26](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m100_full_s1__20261223T151901326350Z-9cdac3) | [24.89 / 40.73](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m100_full_s2__20261224T021656806942Z-715c20) | 3 | 24.72 ± 0.16 | 40.25 ± 0.48 | 99.95 ± 0.09 | 4.86 ± 0.02 | 5.14 ± 0.02 |
| Dir0.1 | 200 | [29.19 / 33.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m200_full_s0__20261223T102025623753Z-0d0c15) | [31.34 / 30.85](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m200_full_s1__20261223T161708259154Z-2276ea) | [30.28 / 33.06](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m200_full_s2__20261224T031519023325Z-933fc1) | 3 | 30.27 ± 1.08 | 32.44 ± 1.39 | 199.82 ± 0.28 | 9.00 ± 0.08 | 5.55 ± 0.05 |
| Dir0.1 | 500 | [36.27 / 21.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s0__20261216T063404265091Z-875016) | [37.96 / 19.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s1__20261216T124334793335Z-a77abf) | [36.98 / 21.81](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s2__20261216T154631349316Z-b6993b) | 3 | 37.07 ± 0.85 | 20.75 ± 1.51 | 498.95 ± 1.30 | 21.45 ± 0.47 | 5.82 ± 0.11 |
| Dir0.1 | 1000 | [39.81 / 15.85](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m1000_full_s0__20261223T111842531597Z-a42499) | [41.61 / 12.34](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m1000_full_s1__20261223T221444296232Z-e4dd5a) | [40.83 / 14.74](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m1000_full_s2__20261224T041401539522Z-70f7ce) | 3 | 40.75 ± 0.90 | 14.31 ± 1.80 | 974.38 ± 27.10 | 41.62 ± 2.18 | 5.86 ± 0.15 |

### One parameter at a time

Main paper `fig:exp_sensitivity`. **FedDMS, CIFAR-100, α = 0.5, M = 500.** Enter **FAA (%) / FF (pp)** by seed. The first row is the shared default for all three curves. Measure the mean stewards per class and the percentage of earlier classes reaching the requested q.

| ρ | q | J | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Stewards | At least q (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 2 | 10 | [40.39 / 16.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s0__20261216T053340649897Z-218924) | [41.03 / 15.19](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s1__20261216T093701553153Z-eac352) | [40.45 / 17.56](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_s2__20261216T144503468723Z-b025c0) | 3 | 40.62 ± 0.35 | 16.53 ± 1.22 | 8.05 ± 0.07 | 100.00 ± 0.00 |
| 0.25 | 2 | 10 | [40.60 / 10.05](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p25_s0__20261219T054145561526Z-d1d017) | [41.15 / 9.75](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p25_s1__20261219T114836996905Z-e47313) | [41.74 / 9.72](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p25_s2__20261220T083917613883Z-120a72) | 3 | 41.16 ± 0.57 | 9.84 ± 0.18 | 5.00 ± 0.00 | 100.00 ± 0.00 |
| 0.75 | 2 | 10 | [40.40 / 16.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p75_s0__20261219T064158964700Z-e7479e) | [40.90 / 15.67](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p75_s1__20261219T124916017214Z-b6e01b) | [40.77 / 17.50](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_frac0p75_s2__20261220T003106538361Z-610003) | 3 | 40.69 ± 0.26 | 16.57 ± 0.91 | 8.23 ± 0.16 | 100.00 ± 0.00 |
| 0.5 | 1 | 10 | [40.15 / 15.88](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q1_s0__20261219T074257917470Z-15e7de) | [41.31 / 15.47](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q1_s1__20261219T153131069026Z-8ecfc6) | [41.04 / 16.84](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q1_s2__20261220T093709682955Z-0524cb) | 3 | 40.83 ± 0.61 | 16.06 ± 0.70 | 8.05 ± 0.16 | 100.00 ± 0.00 |
| 0.5 | 4 | 10 | [40.58 / 15.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q4_s0__20261219T084417316877Z-0dc249) | [41.02 / 15.49](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q4_s1__20261219T190939283252Z-119b75) | [42.22 / 15.68](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_q4_s2__20261220T013412586912Z-001a82) | 3 | 41.27 ± 0.85 | 15.57 ± 0.10 | 8.14 ± 0.07 | 100.00 ± 0.00 |
| 0.5 | 2 | 5 | [40.04 / 16.00](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter5_s0__20261219T094606165151Z-b20934) | [40.89 / 15.71](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter5_s1__20261219T201057261296Z-83683b) | [41.54 / 16.61](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter5_s2__20261220T023229999733Z-8dabc3) | 3 | 40.82 ± 0.75 | 16.11 ± 0.46 | 8.12 ± 0.09 | 100.00 ± 0.00 |
| 0.5 | 2 | 20 | [41.02 / 16.05](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter20_s0__20261219T104720289278Z-d5e933) | [41.32 / 15.29](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter20_s1__20261219T211225500624Z-791012) | [40.55 / 17.90](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p5_m500_full_reciter20_s2__20261220T033107351491Z-263f6e) | 3 | 40.96 ± 0.39 | 16.41 ± 1.34 | 7.98 ± 0.06 | 100.00 ± 0.00 |

Reuse matching main results for M = 500, A11 and the sensitivity default only if the dataset, partition, seed, training settings and checkpoint match. Use the same run ID wherever a result is reused.

#### CIFAR-100, α = 0.1, M = 500

All seven settings now have three completed seeds. The first row reuses the main run.

| ρ | q | J | Seed 0 | Seed 1 | Seed 2 | n | FAA | FF | Stewards | At least q (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 2 | 10 | [36.27 / 21.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s0__20261216T063404265091Z-875016) | [37.96 / 19.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s1__20261216T124334793335Z-a77abf) | [36.98 / 21.81](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_s2__20261216T154631349316Z-b6993b) | 3 | 37.07 ± 0.85 | 20.75 ± 1.51 | 5.82 ± 0.11 | 100.00 ± 0.00 |
| 0.25 | 2 | 10 | [36.23 / 20.48](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p25_s0__20261222T123723810930Z-3d38d6) | [38.68 / 16.48](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p25_s1__20261222T183120730821Z-1b40d2) | [38.35 / 17.85](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p25_s2__20261223T002623566862Z-4c1966) | 3 | 37.75 ± 1.33 | 18.27 ± 2.03 | 4.80 ± 0.09 | 100.00 ± 0.00 |
| 0.75 | 2 | 10 | [36.27 / 21.41](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p75_s0__20261222T133620835552Z-ecc9af) | [38.43 / 19.20](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p75_s1__20261222T193007571259Z-ebfd11) | [37.33 / 21.69](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_frac0p75_s2__20261223T012520887747Z-829298) | 3 | 37.34 ± 1.08 | 20.77 ± 1.36 | 5.83 ± 0.12 | 100.00 ± 0.00 |
| 0.5 | 1 | 10 | [35.90 / 22.16](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q1_s0__20261222T143507750920Z-43e8ea) | [37.95 / 19.53](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q1_s1__20261222T202854845555Z-1f66b1) | [37.03 / 22.07](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q1_s2__20261223T022459431240Z-815c74) | 3 | 36.96 ± 1.03 | 21.25 ± 1.50 | 5.74 ± 0.16 | 100.00 ± 0.00 |
| 0.5 | 4 | 10 | [36.32 / 21.82](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q4_s0__20261222T153409763725Z-138942) | [38.08 / 19.55](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q4_s1__20261222T212746311692Z-65c878) | [37.59 / 20.46](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_q4_s2__20261223T032407819581Z-ebf4b5) | 3 | 37.33 ± 0.91 | 20.61 ± 1.14 | 5.96 ± 0.11 | 100.00 ± 0.00 |
| 0.5 | 2 | 5 | [35.80 / 22.26](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter5_s0__20261222T163301879449Z-36b737) | [37.93 / 19.01](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter5_s1__20261222T222709415735Z-cf3b2e) | [36.97 / 21.18](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter5_s2__20261223T042320427533Z-3300df) | 3 | 36.90 ± 1.07 | 20.82 ± 1.65 | 5.84 ± 0.09 | 100.00 ± 0.00 |
| 0.5 | 2 | 20 | [35.98 / 22.00](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter20_s0__20261222T173203875226Z-e96deb) | [38.56 / 19.49](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter20_s1__20261222T232712139598Z-710e4c) | [37.31 / 21.99](https://forge.coreweave.com/wandb/jackson2706/FedDMS/runs/feddms_cifar100_dir0p1_m500_full_reciter20_s2__20261223T052302706718Z-6cb4dd) | 3 | 37.28 ± 1.29 | 21.16 ± 1.45 | 5.75 ± 0.14 | 100.00 ± 0.00 |

## Diagnostics

### Memory before task five

Appendix `tab:exp_depth` and `fig:exp_memory`. **CIFAR-100 IID, M = 500.** Save the 20 × 80 matrix of retained counts for each policy and seed. Keep zero counts. Use the same client order, class order and color scale across heatmaps.

Selective aggregation with JCR. The linked logs contain the task-four allocation at zero-based boundary 3. Missing client–class entries count as zero.

| Allocation | n | Slots per client | Depth | Stewards | ≥1 steward (%) | ≥2 stewards (%) | Matrix files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 3 | 500.00 ± 0.00 | 6.25 ± 0.00 | 20.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/20261218T035250685130Z-1be567/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/20261218T105001165078Z-e5b726/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/v2_memory.jsonl), [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/20261218T222940882902Z-f006bb/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/v2_memory.jsonl) |
| Random | 3 | 500.00 ± 0.00 | 12.50 ± 0.00 | 10.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/20261218T055101112819Z-45fa48/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/20261218T124820101008Z-6ce488/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/v2_memory.jsonl), [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/20261219T005223873575Z-09f819/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/v2_memory.jsonl) |
| Conflict-only | 3 | 500.00 ± 0.00 | 14.72 ± 0.05 | 8.49 ± 0.03 | 100.00 ± 0.00 | 100.00 ± 0.00 | [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/20261218T075001089327Z-c177c1/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/v2_memory.jsonl), [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/20261218T144805749208Z-18ef5e/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/v2_memory.jsonl), [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/20261219T025210148691Z-b50108/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/v2_memory.jsonl) |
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

Each seed links to its evaluation log. Values compare pre_rec with the immediately following round evaluation at the same global round.

| Policy | Seed | After task | O before (%) | O after (%) | ΔO (pp) | N before (%) | N after (%) | ΔN (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A8 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/20261218T035250685130Z-1be567/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/v2_global_eval.jsonl) | 2 | 57.10 | 57.10 | 0.00 | 50.30 | 50.20 | -0.10 |
| A8 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/20261218T035250685130Z-1be567/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/v2_global_eval.jsonl) | 3 | 42.18 | 42.33 | 0.15 | 61.55 | 61.40 | -0.15 |
| A8 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/20261218T035250685130Z-1be567/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/v2_global_eval.jsonl) | 4 | 40.50 | 40.57 | 0.07 | 55.10 | 55.10 | 0.00 |
| A8 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/20261218T035250685130Z-1be567/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S0/v2_global_eval.jsonl) | 5 | 35.46 | 35.51 | 0.05 | 59.10 | 59.10 | 0.00 |
| A8 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/20261218T105001165078Z-e5b726/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/v2_global_eval.jsonl) | 2 | 58.40 | 58.40 | 0.00 | 60.75 | 60.70 | -0.05 |
| A8 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/20261218T105001165078Z-e5b726/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/v2_global_eval.jsonl) | 3 | 48.50 | 48.70 | 0.20 | 54.55 | 54.50 | -0.05 |
| A8 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/20261218T105001165078Z-e5b726/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/v2_global_eval.jsonl) | 4 | 41.73 | 41.88 | 0.15 | 54.60 | 54.35 | -0.25 |
| A8 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/20261218T105001165078Z-e5b726/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S1/v2_global_eval.jsonl) | 5 | 36.25 | 36.26 | 0.01 | 54.15 | 54.05 | -0.10 |
| A8 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/20261218T222940882902Z-f006bb/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/v2_global_eval.jsonl) | 2 | 61.00 | 61.00 | 0.00 | 61.50 | 61.40 | -0.10 |
| A8 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/20261218T222940882902Z-f006bb/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/v2_global_eval.jsonl) | 3 | 50.65 | 50.80 | 0.15 | 59.20 | 59.20 | 0.00 |
| A8 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/20261218T222940882902Z-f006bb/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/v2_global_eval.jsonl) | 4 | 43.48 | 43.53 | 0.05 | 55.30 | 55.20 | -0.10 |
| A8 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/20261218T222940882902Z-f006bb/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Uniform-Gated-Rec_S2/v2_global_eval.jsonl) | 5 | 36.24 | 36.32 | 0.09 | 58.60 | 58.50 | -0.10 |
| A9 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/20261218T055101112819Z-45fa48/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/v2_global_eval.jsonl) | 2 | 55.05 | 54.95 | -0.10 | 47.10 | 47.50 | 0.40 |
| A9 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/20261218T055101112819Z-45fa48/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/v2_global_eval.jsonl) | 3 | 45.80 | 45.80 | 0.00 | 53.55 | 53.60 | 0.05 |
| A9 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/20261218T055101112819Z-45fa48/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/v2_global_eval.jsonl) | 4 | 43.20 | 43.15 | -0.05 | 46.75 | 46.75 | 0.00 |
| A9 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/20261218T055101112819Z-45fa48/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S0/v2_global_eval.jsonl) | 5 | 38.02 | 38.06 | 0.04 | 54.70 | 54.70 | 0.00 |
| A9 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/20261218T124820101008Z-6ce488/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/v2_global_eval.jsonl) | 2 | 58.00 | 57.85 | -0.15 | 55.95 | 56.20 | 0.25 |
| A9 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/20261218T124820101008Z-6ce488/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/v2_global_eval.jsonl) | 3 | 51.78 | 51.82 | 0.05 | 47.40 | 47.55 | 0.15 |
| A9 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/20261218T124820101008Z-6ce488/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/v2_global_eval.jsonl) | 4 | 45.05 | 44.93 | -0.12 | 45.25 | 45.40 | 0.15 |
| A9 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/20261218T124820101008Z-6ce488/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S1/v2_global_eval.jsonl) | 5 | 38.88 | 38.88 | 0.00 | 47.80 | 47.80 | 0.00 |
| A9 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/20261219T005223873575Z-09f819/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/v2_global_eval.jsonl) | 2 | 58.35 | 58.30 | -0.05 | 56.25 | 56.75 | 0.50 |
| A9 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/20261219T005223873575Z-09f819/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/v2_global_eval.jsonl) | 3 | 52.62 | 52.62 | 0.00 | 50.95 | 51.20 | 0.25 |
| A9 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/20261219T005223873575Z-09f819/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/v2_global_eval.jsonl) | 4 | 46.07 | 46.03 | -0.03 | 49.05 | 49.00 | -0.05 |
| A9 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/20261219T005223873575Z-09f819/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Random-Gated-Rec_S2/v2_global_eval.jsonl) | 5 | 40.58 | 40.55 | -0.03 | 50.40 | 50.45 | 0.05 |
| A10 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/20261218T075001089327Z-c177c1/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/v2_global_eval.jsonl) | 2 | 53.35 | 53.40 | 0.05 | 47.40 | 48.10 | 0.70 |
| A10 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/20261218T075001089327Z-c177c1/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/v2_global_eval.jsonl) | 3 | 45.75 | 45.70 | -0.05 | 55.75 | 55.80 | 0.05 |
| A10 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/20261218T075001089327Z-c177c1/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/v2_global_eval.jsonl) | 4 | 44.25 | 44.20 | -0.05 | 44.90 | 45.05 | 0.15 |
| A10 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/20261218T075001089327Z-c177c1/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S0/v2_global_eval.jsonl) | 5 | 39.09 | 39.06 | -0.03 | 50.60 | 50.75 | 0.15 |
| A10 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/20261218T144805749208Z-18ef5e/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/v2_global_eval.jsonl) | 2 | 56.05 | 55.90 | -0.15 | 57.55 | 57.75 | 0.20 |
| A10 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/20261218T144805749208Z-18ef5e/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/v2_global_eval.jsonl) | 3 | 51.60 | 51.52 | -0.08 | 48.80 | 48.80 | 0.00 |
| A10 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/20261218T144805749208Z-18ef5e/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/v2_global_eval.jsonl) | 4 | 45.68 | 45.67 | -0.02 | 45.20 | 45.35 | 0.15 |
| A10 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/20261218T144805749208Z-18ef5e/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S1/v2_global_eval.jsonl) | 5 | 40.08 | 40.10 | 0.02 | 45.70 | 45.70 | 0.00 |
| A10 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/20261219T025210148691Z-b50108/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/v2_global_eval.jsonl) | 2 | 57.50 | 57.40 | -0.10 | 57.85 | 58.25 | 0.40 |
| A10 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/20261219T025210148691Z-b50108/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/v2_global_eval.jsonl) | 3 | 52.83 | 52.70 | -0.13 | 53.15 | 53.40 | 0.25 |
| A10 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/20261219T025210148691Z-b50108/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/v2_global_eval.jsonl) | 4 | 46.02 | 46.02 | 0.00 | 48.10 | 48.25 | 0.15 |
| A10 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/20261219T025210148691Z-b50108/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Conflict-Gated-Rec_S2/v2_global_eval.jsonl) | 5 | 40.48 | 40.45 | -0.02 | 48.40 | 48.40 | 0.00 |
| A11 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 2 | 54.05 | 53.75 | -0.30 | 48.45 | 49.10 | 0.65 |
| A11 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 3 | 44.60 | 44.45 | -0.15 | 54.50 | 54.70 | 0.20 |
| A11 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 4 | 43.75 | 43.75 | 0.00 | 45.65 | 45.90 | 0.25 |
| A11 | [0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/v2_global_eval.jsonl) | 5 | 38.42 | 38.35 | -0.07 | 50.35 | 50.35 | 0.00 |
| A11 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 2 | 57.25 | 57.00 | -0.25 | 57.30 | 57.80 | 0.50 |
| A11 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 3 | 51.40 | 51.32 | -0.08 | 48.90 | 48.95 | 0.05 |
| A11 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 4 | 45.43 | 45.28 | -0.15 | 45.85 | 46.00 | 0.15 |
| A11 | [1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/v2_global_eval.jsonl) | 5 | 39.56 | 39.51 | -0.05 | 48.25 | 48.40 | 0.15 |
| A11 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 2 | 58.75 | 58.50 | -0.25 | 57.10 | 57.50 | 0.40 |
| A11 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 3 | 53.25 | 53.23 | -0.02 | 52.40 | 52.55 | 0.15 |
| A11 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 4 | 46.82 | 46.85 | 0.03 | 47.30 | 47.30 | 0.00 |
| A11 | [2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/v2_global_eval.jsonl) | 5 | 40.88 | 40.81 | -0.06 | 48.90 | 49.15 | 0.25 |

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

LANDER resource logs · [Seed 0](results/paper_v2/seed_0/runs/LANDER_CIFAR100_IID_Syn10000_Main_S0/20261224T145031363836Z-5a5721/CIFAR100_LANDER_ResNet18_adam_lr0.001_LANDER_CIFAR100_IID_Syn10000_Main_S0/run_summary.json) · [Seed 1](results/paper_v2/seed_1/runs/LANDER_CIFAR100_IID_Syn10000_Main_S1/20261225T012123323239Z-3aabc8/CIFAR100_LANDER_ResNet18_adam_lr0.001_LANDER_CIFAR100_IID_Syn10000_Main_S1/run_summary.json) · [Seed 2](results/paper_v2/seed_2/runs/LANDER_CIFAR100_IID_Syn10000_Main_S2/20261225T124252732483Z-3f2598/CIFAR100_LANDER_ResNet18_adam_lr0.001_LANDER_CIFAR100_IID_Syn10000_Main_S2/run_summary.json)
Per-seed logs · [Seed 0](results/paper_v2/seed_0/runs/FedDMS_CIFAR100_IID_M500_Full_S0/20261216T073727749052Z-7bf250/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S0/run_summary.json) · [Seed 1](results/paper_v2/seed_1/runs/FedDMS_CIFAR100_IID_M500_Full_S1/20261216T083649224888Z-2cdacd/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S1/run_summary.json) · [Seed 2](results/paper_v2/seed_2/runs/FedDMS_CIFAR100_IID_M500_Full_S2/20261216T134400808729Z-2a6050/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_FedDMS_CIFAR100_IID_M500_Full_S2/run_summary.json)

| Method | n | Exemplars (MiB/client) | Auxiliary (MiB/client) | Peak GPU (MiB) | Traffic (MiB) | Time (h) | FAA (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform replay (seeds [0](results/paper_v2/seed_0/runs/UniformReplay_CIFAR100_IID_M500_Main_S0/20261216T003558777152Z-c34785/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S0/run_summary.json), [1](results/paper_v2/seed_1/runs/UniformReplay_CIFAR100_IID_M500_Main_S1/20261223T132621582056Z-f42a73/CIFAR100_FedDMSv2_ResNet18_adam_lr0.001_UniformReplay_CIFAR100_IID_M500_Main_S1/run_summary.json)) | 2 | — | — | 5395.18 ± 0.53 | — | 6.56 ± 3.54 | 39.47 ± 0.21 |
| FedCBDR (seeds [0](results/paper_v2/seed_0/runs/FedCBDR_CIFAR100_IID_M500_Main_S0/20261218T094315971090Z-848758/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S0/run_summary.json), [1](results/paper_v2/seed_1/runs/FedCBDR_CIFAR100_IID_M500_Main_S1/20261225T182710091694Z-15ae8a/CIFAR100_FedCBDR_ResNet18_adam_lr0.001_FedCBDR_CIFAR100_IID_M500_Main_S1/run_summary.json)) | 2 | — | — | 6320.87 ± 0.00 | — | 2.19 ± 0.02 | 39.34 ± 0.01 |
| FEAT-F (seeds [0](results/paper_v2/seed_0/runs/FEAT-F_CIFAR100_IID_M500_Main_S0/20261219T093819404101Z-53e005/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_IID_M500_Main_S0/run_summary.json), [1](results/paper_v2/seed_1/runs/FEAT-F_CIFAR100_IID_M500_Main_S1/20261226T200724123350Z-de7251/CIFAR100_FEAT_ResNet18_adam_lr0.001_FEAT-F_CIFAR100_IID_M500_Main_S1/run_summary.json)) | 2 | — | — | 6491.01 ± 3.54 | — | 2.36 ± 0.01 | 34.50 ± 0.56 |
| [CLIF](results/paper_v2/seed_0/runs/CLIF_CIFAR100_IID_M500_Main_S0/20261220T101907936446Z-74d939/CIFAR100_CLIF_ResNet18_adam_lr0.001_CLIF_CIFAR100_IID_M500_Main_S0/run_summary.json) | 1 | — | — | 6324.37 | — | 2.09 | 37.88 |
| LANDER | 3 | N/A | — | 6488.28 ± 3.02 | — | 0.87 ± 0.02 | 6.23 ± 2.64 |
| CAN (seeds [0](results/paper_v2/seed_0/runs/CAN_CIFAR100_IID_Syn1250_Main_S0/20261217T053241000534Z-5ca05a/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S0/run_summary.json), [1](results/paper_v2/seed_1/runs/CAN_CIFAR100_IID_Syn1250_Main_S1/20261224T132955446591Z-74a443/CIFAR100_CAN_ResNet18_adam_lr0.001_CAN_CIFAR100_IID_Syn1250_Main_S1/run_summary.json)) | 2 | — | — | 6323.12 ± 5.30 | — | 2.80 ± 0.20 | 18.83 ± 1.41 |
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

**FedDMS** · M = 100 for CIFAR-10 and 500 otherwise. The main tables link to the local matrices or the matching Weights & Biases runs.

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
| ImageNet-100 | α = 0.1 | 0, 1, 2 | 50.10 ± 1.32 | 47.32 ± 2.76 | 43.49 ± 2.02 | 39.72 ± 1.31 | 35.57 ± 1.14 |

**LANDER** · Three completed seeds per split. The main tables link to the source runs.

| Dataset | Split | Seeds used | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | IID | 0, 1, 2 | 73.87 ± 11.05 | 35.10 ± 0.47 | 20.32 ± 4.46 | 15.24 ± 1.82 | 10.79 ± 0.80 |
| CIFAR-10 | α = 0.5 | 0, 1, 2 | 86.55 ± 8.48 | 43.05 ± 4.44 | 29.25 ± 5.99 | 20.68 ± 0.84 | 17.52 ± 2.03 |
| CIFAR-10 | α = 0.1 | 0, 1, 2 | 64.03 ± 24.31 | 27.32 ± 3.38 | 17.39 ± 4.65 | 13.57 ± 2.09 | 11.73 ± 1.46 |
| CIFAR-100 | IID | 0, 1, 2 | 41.93 ± 6.06 | 15.80 ± 4.13 | 10.63 ± 2.80 | 8.20 ± 1.53 | 6.23 ± 2.64 |
| CIFAR-100 | α = 0.5 | 0, 1, 2 | 38.22 ± 8.46 | 10.19 ± 2.55 | 3.47 ± 0.40 | 2.18 ± 1.49 | 1.32 ± 0.44 |
| CIFAR-100 | α = 0.1 | 0, 1, 2 | 20.70 ± 1.65 | 2.79 ± 0.41 | 1.67 ± 0.00 | 1.25 ± 0.00 | 1.00 ± 0.00 |
| ImageNet-100 | IID | 0, 1, 2 | 57.77 ± 2.58 | 27.70 ± 4.49 | 19.53 ± 1.73 | 15.34 ± 1.14 | 11.30 ± 0.66 |
| ImageNet-100 | α = 0.5 | 0, 1, 2 | 51.70 ± 0.96 | 22.75 ± 2.62 | 15.11 ± 1.88 | 10.03 ± 3.79 | 2.91 ± 0.42 |
| ImageNet-100 | α = 0.1 | 0, 1, 2 | 30.60 ± 3.01 | 5.67 ± 2.35 | 2.28 ± 0.53 | 1.32 ± 0.12 | 1.11 ± 0.09 |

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
