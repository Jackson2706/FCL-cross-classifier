# CHECKPOINT 2: Stage 2, instrumented B1 (= A01) baseline

**Gate verdict: FAIL. Old-class global accuracy is not clearly above floor. Per the plan I stop here: the budgets need revisiting before Stage 3.** This run is a baseline-health check only. It is not evidence for or against FedDMS.

Run: `outputs/feddms_v1/stage2/CIFAR100_GenReplay_ResNet18_adam_lr0.001_a01_dir05_diag_s0/` (small records committed). Log: `~/data/logs/stage2_a01_dir05_s0.log`.

## 1. Commit and tree
The run started from commit `c1a724d57e12b391d9fc48e6fc18f885d0163f9a` on a clean tree (`run_manifest.json`: `git_dirty_diff_sha256 = null`). Phase 2 cleanup edits came after launch. They don't touch the A01 code path: the recorded parity digests still pass.

## 2. Environment
- conda env `feddms`: Python 3.12.16, torch 2.6.0+cu124, cuDNN 90100.
- GPU: RTX 3090 (sm_86, 23.68 GiB), driver 550.107.02.
- `requirements.lock` sha256: `5b0392746d2907403576e662921d408c1eb7897aabe0c61cf9a87152fc93ca68`.
- `envs/feddms.environment.lock.yml` sha256 prefix: `f84a69022b46f9fe7322`.

## 3. Protocol
Setting: `cifar100_T5_K20_shared_dir0.5_n450_seed0`.
- class_order: `7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775`
- train_assign: `b54647a89afdc99b2bd521e156fd709e23216600d723ab31d9a13980e7067ed3`

Both match the pins; the startup validator checks them.

## 4. Calibration check
`scripts/feddms_verify_calibration.py`: no problems. Rows 450–499 are unallocated in every protocol, and no client index reaches ≥ 450.

Finding: the official CIFAR-100 contains exact-duplicate images. There are 26 duplicate groups, 14 of them across blocks: 10 train↔test, 4 train↔calibration, and 9 across classes. This is a property of the dataset, not a leak introduced by the split. It is recorded for the paper's data statement.

## 5. Resolved config vs corrected_v1
`resolved_config.json` is in the run dir; config sha256 `f7bb7a0c…`. Budgets are identical to corrected_v1:
- clients: Adam 1e-3, batch 64, 5 local epochs, 1:1 replay;
- generator: g_steps 500, lr 2e-4, clip 10, batch 128, λ = 1 / 1 / 0.1;
- consolidation: 200 samples per class; SGD 1e-3, momentum 0.9, 10 epochs, rebuilt per boundary.

Differences, all required by the plan:

| Item | corrected_v1 | Stage 2 |
|---|---|---|
| Train rows per class | 500 | 450 (calibration holdout) |
| Class order | per client | shared |
| Replay budget rule | floor, set order | `matched`: largest remainder, seeded latents |
| Debug-grid randn at boundaries | drawn | not drawn |
| Reliability / gate / adversarial branch | uniform / closed / fgsm (C0) | absent (A01 has none) |
| Global evaluation | client-matrix only | explicit single-global-model eval, RNG-isolated |
| Data-loader workers | 0 | 4 (not part of the trajectory contract) |

## 6. Global accuracy matrices
Rows are boundaries b; columns are tasks.

Pre-consolidation (FedAvg model at the end of the task):
```
b0  0.4270 0      0      0      0
b1  0.0105 0.4400 0      0      0
b2  0.0000 0.0170 0.5675 0      0
b3  0.0005 0.0030 0.0310 0.5185 0
b4  0.0005 0.0020 0.0260 0.0595 0.5550
```
Post-consolidation (the global model after server-side classifier rebuild):
```
b0  0.4570 0      0      0      0
b1  0.0675 0.4350 0      0      0
b2  0.0050 0.0455 0.5690 0      0
b3  0.0040 0.0165 0.0705 0.5205 0
b4  0.0025 0.0095 0.0485 0.0790 0.5740
```

## 7. Old/new split per boundary (post)
| b | old | new | avg seen | pre old |
|---|---|---|---|---|
| 0 | n/a | 0.4570 | 0.4570 | n/a |
| 1 | 0.0675 | 0.4350 | 0.2512 | 0.0105 |
| 2 | 0.0253 | 0.5690 | 0.2065 | 0.0085 |
| 3 | 0.0303 | 0.5205 | 0.1529 | 0.0115 |
| 4 | 0.0349 | 0.5740 | 0.1427 | 0.0220 |

## 8. Old-class accuracy vs floor
| b | old (post) | chance 1/(20(b+1)) | ratio | z vs chance (binomial, n = 2000·b) |
|---|---|---|---|---|
| 1 | 0.0675 | 0.0250 | 2.7× | 12.2 |
| 2 | 0.0253 | 0.0167 | 1.5× | 4.2 |
| 3 | 0.0303 | 0.0125 | 2.4× | 12.4 |
| 4 | 0.0349 | 0.0100 | 3.5× | 22.4 |

**Verdict: not clearly above floor.**
- The aggregate is statistically above chance, but it is a few points in absolute terms, against 43–57% on new classes.
- The surplus comes almost entirely from the most recent old task. At b = 4, task 0 sits at 0.25% and task 1 at 0.95%, which is at or below the 1% per-class chance level, so retention of those tasks is zero.
- Before consolidation, old accuracy is ≈ 1–2% (zero retention). The server rebuild recovers only 2–6 points.
- The generator-replay path at these budgets therefore does not yet produce a baseline that the T-A experiments can meaningfully improve on, or be compared against.

## 9. Forgetting, final average and the client-based matrix
- Final average accuracy: **0.1427**. Final forgetting: **0.4605**. Average anytime accuracy: 0.2421. BWT: −0.4605.
- The client-based matrix (`metrics_summary.json` → `global`) gives the same final average (0.1427) and forgetting (0.4605). Client test shards union to the full test set under the shared order, so the two evaluations coincide, as designed.
- `local` (personalised) metrics are null: A01 keeps no personalised models.

## 10. Per-round curve (global seen-average, `global_eval.jsonl`)
| Task | Rounds 0 → 4 | Pre | Post |
|---|---|---|---|
| 0 | 0.089, 0.174, 0.311, 0.418, 0.427 | 0.427 | 0.457 |

Tasks 1–4 follow the same shape. Within each task, new-class accuracy climbs to 0.44–0.57 over the 5 rounds, while old-class accuracy collapses to ≈ 1% by round 1 and stays there until consolidation. All 35 rows are in the jsonl file.

## 11. Wall time
- Total: 2,042 s (34 min).
- Server time per boundary (generator + consolidation): 83, 267, 224, 117 and 294 s, 986 s in all (48%).
- Peak CPU RSS: 6.96 GiB. Peak GPU allocated: 6.13 GiB.
- Communication: uplink 21.4 GB, downlink 28.3 GB (simulated). Persistent historical memory: 22.8 MB (generator).

## 12. Snapshot inventory vs schedule
- Schedule: boundaries 0–4 (pre and post) plus rounds (t1, r0), (t1, r3), (t3, r0), (t3, r3), so 14 snapshots expected and **14 written**. `MANIFEST.jsonl` has 14 lines.
- Every snapshot's file sha256 values were re-verified with `load_snapshot(verify=True)`: all pass.

| Snapshot | Size | meta.json sha256 (prefix) |
|---|---|---|
| b0_pre / b0_post | 923M / 65M | 50bee964 / 62fc93bc |
| b1_pre / b1_post | 923M / 65M | a5bc0723 / fa77700b |
| b2_pre / b2_post | 923M / 65M | 53bcb6e9 / ad4bbacd |
| b3_pre / b3_post | 923M / 65M | 7f67ba7d / 8e4c4028 |
| b4_pre / b4_post | 923M / 65M | 59bd324c / 589b32ec |
| t1_r0, t1_r3, t3_r0, t3_r3 | 901M / 901M / 902M / 902M | d67ac105 / a13817d7 / 4a469caf / ca1362a6 |

Total: 8.4 GB.

## 13. Disk and copy-off
- Snapshots: `/home/jackson/data/feddms_snapshots/a01_dir05_diag_s0` (8.4 GB).
- Free space on `/` after the run: **16 GB (99% used)**.
- There is no second disk or mount, so the "copy off immediately" step could not be done; the snapshots exist only on the same NVMe as the repo. Jackson should copy them off-machine, for example with `rsync -a ~/data/feddms_snapshots/ <host>:…`.
- The repo holds only the small run records.

## 14. Failures, warnings, deviations
- **W&B:** no API key (no env var, no netrc entry), so the run fell back to offline. Its run dir is `wandb/offline-run-20261212_121710-cdb9puod`; upload later with `wandb sync`. The manifest recorded the requested mode (online) as `wandb_mode`. Fixed after this run: the manifest key is now `wandb_mode_requested`, and `run_summary.json` gains `wandb_mode_effective`.
- **timm:** two FutureWarning deprecation messages. They are harmless.
- **No NaN/Inf:** every generator step was finite; no skipped steps were logged.
- **Naming:** the config is named `a01_dir05_diag.yaml`, while the plan says `b1_dir05_diag.yaml`. A01 is B1.
- **Copy-off:** not possible on this machine (item 13).
- **Gate:** failed (item 8). Phase 4 (Stage 3) does not start. The Stage 3 pre-registration also needs the design docs r1–r3 (Round 2 §6 and Round 3 §3), which haven't been provided.

## What would revisit the budgets (for Jackson to decide; nothing launched)
I have not chosen or run any of these:
- more generator steps per boundary (g_steps 500 is ≈ 4 generator epochs' worth of 128-sample batches across 20–80 seen classes);
- a larger consolidation set or more classifier epochs;
- B03's KD transfer at consolidation (λ_KD > 0), which is the plan's own next baseline.

Choosing among them is a protocol decision.
