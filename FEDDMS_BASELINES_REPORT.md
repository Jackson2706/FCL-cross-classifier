# CHECKPOINT B: baselines report

Status (2026-12-12): **all buildable baselines are implemented, tested on CPU and smoke-tested on GPU with real CIFAR-100; no result runs launched.** Results in any table must come from the researcher's runs below. Nothing here is a result: smoke runs use 1 round per task, 1 local epoch and shrunken method loops, and only show that a run finishes and writes its evaluation files.

Details per method (paper, choices, deviations, tests): `docs/FedDMS_baseline_registry.md`.

## 1. What exists
| ID | Method | Table | Config | GPU smoke (real data, shrunk budget) |
|---|---|---|---|---|
| B01 | FedAvg | main | matrix override of `a01_dir05_diag.yaml` | clean framework (R-runs) |
| B03 | Uniform replay + KD | main | matrix override | full runs R1/R2 exist (gate failed) |
| B02 | FedLwF | main | `configs/feddms_v1/b02_fedlwf_dir05.yaml` | finishes, 5/5 post rows |
| B04 | AF-FCL | main | `b04_affcl_dir05.yaml` | finishes, 5/5 post rows; **audit flag** (§3) |
| B05 | FedDGR | main | `b05_feddgr_dir05.yaml` | finishes, 5/5 post rows; **audit flag** (§3) |
| B06 | TARGET | main | `b06_target_dir05.yaml` | finishes, 5/5 post rows |
| B07 | LANDER | main | `b07_lander_dir05.yaml` | finishes, 15 rows (323 s at 1 round/task); 5 rounds/task: every task learns (task 1 new 0.098) after the seen-class head fix (§2) |
| B08 | MFCL | main | `b08_mfcl_dir05.yaml` | finishes, 5/5 post rows; **audit flag** (§3) |
| B09 | CAN (adapted) | main | `b09_can_dir05.yaml` | finishes, 15 rows |
| B10 | FeDMRA | reference | `b10_fedmra_dir05.yaml` | finishes, 15 rows (after the size-1 batch fix) |
| B11 | ReSCENE | reference | `b11_rescene_dir05.yaml` | finishes, 15 rows (2,911 s → 326 s after the GPU noise/herding change) |
| B12a/b | PRO / PRO-MAX | reference | `b12a_pro_dir05.yaml`, `b12b_promax_dir05.yaml` | finish, 15 rows each |
| B13 | FedCBDR | reference | `b13_fedcbdr_dir05.yaml` | finishes, 15 rows |

Not added after audit: MAS, GEM/A-GEM, CCVR (reasons in the registry), C²Prompt (pretrained ViT). FedAGC removed from the list (researcher decision). Not implemented: A02–A08 / Ours (Phase 4/6; Stage 3 gate failed).

## 2. Fixes made while connecting the baselines (all in the registry)
- **LANDER (B07):** the repo stub (no generator, no task loop, missing encoder module) was removed and LANDER re-implemented on the clean framework from the paper and the official code. A first version scored exactly 0.0 on every new task (100-way head with task-0 CE over all logits; the official head grows per task); fixed by masking classes not seen yet (`SeenHead`), after which new tasks learn in a 5-round GPU check. Its label-text embeddings come from the CLIP ViT-B/32 text tower, computed once offline and committed with provenance (`assets/lander/`); report that LANDER, unlike the other methods, uses fixed embeddings from a pretrained text model.
- **FedCIL** (outside the 12): generator input width 100 vs 110 → crashed on every device.
- **MFCL:** crash at task 1 (`args.nt` unset) and synthetic labels as raw class ids under a shuffled order.
- **TARGET:** synthetic images written to and deleted from a shared repo folder → per-run folder.
- **FedDGR:** no FedAvg broadcast inside a task (`send_models` commented out) → switch `dgr_round_sync: true` in the config; debug images moved from the repo root into the run folder.
- **AF-FCL:** one batch per "local epoch" → switch `affcl_full_epochs: true`; its own aggregation ignored BN statistics (the global model kept initial running stats and predicted uniformly) → follows `bn_buffer_policy`; evaluator uses `.classifier` (the model has no `forward`).
- **Existing-baseline configs:** A01-only keys leaked into methods reading them through `getattr` (FedDGR `g_steps` 500 instead of 100); removed, historical method values added.
- **FeDMRA:** size-1 PIM batch crashed BatchNorm. **ReSCENE:** perturbation noise on the GPU into one reused copy, herding on the GPU.
- Historical behaviour stays the default behind every switch, so the baseline pins are unchanged.

## 3. Open audit flags for the researcher (before trusting a number)
1. **MFCL:** from task 1 on the smoke never predicts current-task classes (new-task accuracy 0.0). The distillation term is the squared L2 norm summed over the batch and all logits, unnormalised, weight 1, which likely dominates the CE term. Whether the paper averages it was not checked; the code is unchanged.
2. **FedDGR:** the end-of-task server classifier is trained on generator samples only; in the first smoke the global model scored 0.0 on task 0. Restoring the per-round broadcast did not change this: clients reach 10.6% real accuracy on task 0, then the global model collapses to one class after the synthetic-only server step. That step is FedDGR's own design; the code is unchanged. Expect a chance-level FedDGR row unless the method is re-audited.
3. **AF-FCL:** after the two fixes, the global model is still near chance in the smoke (0.051 on task 0, chance 0.05) while clients average 7.8%. One round of one epoch cannot tell a budget effect from a further defect: check the seed-0 run before using AF-FCL in a table. It runs on its own ResNet-18 + CBAM model (part of the method); report as a deviation from the shared ResNet-18.
4. **Protocol choice applied to every method:** BN running statistics are averaged into the single global model (`bn_buffer_policy: fedavg_buffers`). The historical default kept the first upload's statistics.
5. The existing implementations B02 and B04–B08 have not had a line-by-line check against their papers.

## 4. Runbook (researcher)
Prerequisites: `conda activate feddms`; one GPU job at a time; W&B key only through `WANDB_API_KEY` or `wandb login` (offline otherwise). Check disk first (`df -h ~`): each run writes metrics only (TARGET adds ~10 MB of synthetic PNGs per task); no checkpoints.

```bash
cd ~/FCL-cross-classifier && conda activate feddms
python -B -m pytest -q tests/test_no_secrets.py              # before anything leaves the machine
python -B scripts/feddms_run_matrix.py --matrix baselines_seed0 plan     # main table, seed 0 (9 runs)
python -B scripts/feddms_run_matrix.py --matrix baselines_seed0 run
python -B scripts/feddms_run_matrix.py --matrix reference_seed0 plan     # reference table, seed 0 (5 runs)
python -B scripts/feddms_run_matrix.py --matrix reference_seed0 run
# the three-seed runs (main + reference, seeds 0-2, 42 runs); finished runs are skipped:
python -B scripts/feddms_run_matrix.py --matrix baselines_3seed run
```
- Runs are resumable: a run with a `DONE` marker is skipped; a failed run stops the matrix (re-run to resume).
- Outputs: `outputs/feddms_v1/matrices/<matrix>/runs/<run>/` with `global_eval.jsonl`, `global_summary.json` (final accuracy, forgetting, per-boundary old/new), `run_manifest.json`, `run_summary.json` (wall time). `plan` replaces the assumed 4 GPU-h/run with measured times once runs finish.
- Paired statistics:
  `python -B scripts/feddms_stats.py --runs <run dirs> --comparisons '[["B09","B03","cifar100_T5_K20_shared_dir0.5_n450_seed0"]]' --out stats.json`
  (method ids as in §1; the setting is the protocol folder name).
- Single run by hand: `python -B system/main.py --cfp configs/feddms_v1/b09_can_dir05.yaml` (writes to `outputs/feddms_v1/baselines/`).
- PRO warm-up sensitivity row (optional): copy a config, set `ssl_warmup_rounds: 20`, change `note`, run by hand.

## 5. Verification
- CPU: full suite with the slow pins (`FEDDMS_SLOW=1 python -B -m pytest -q -p no:cacheprovider tests`), at the commit before LANDER: **79 passed, 0 failed, 0 skipped** (4 h 26 min). `tests/test_lander.py` was added afterwards and run separately: **7 passed**. Total 86 tests.
- Smoke logs and run folders: job-local, not kept in the repo.
