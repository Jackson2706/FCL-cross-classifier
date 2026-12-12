# Checkpoint 2 recovery: provisional screening criteria (recorded before R1)

Source: the researcher's Checkpoint 2 recovery decision (2026-12-12). These are provisional practical targets. They are not significance thresholds.

## Measurement
- Screening uses the **calibration rows (450–499 of each class)**, evaluated on the post-consolidation global model at the final boundary b = 4. Test rows (500–599) are reported separately and never used to choose a configuration.
- Calibration rows are read only by the evaluation-only diagnostics (`system/flcore/common/diagnostics.py`). They never reach training, assignment, generator optimisation or replay. The only decision they inform is the choice of configuration among R1–R5, which the researcher approved explicitly.
- R0 is the existing A01 run. Its calibration numbers come from its recorded snapshots, offline, with the same code.

## Criteria (all must hold)
| # | Criterion | Operationalisation |
|---|---|---|
| C1 | Final average global accuracy ≥ 25% | mean of the per-task calibration accuracies at b = 4 (post) |
| C2 | Final historical-class accuracy ≥ 20% | calibration accuracy on the 80 old classes at b = 4 (post) |
| C3 | Task-0 and task-1 accuracy each ≥ 10% | calibration per-task accuracy at b = 4 (post) |
| C4 | New-class degradation ≤ 5 pp vs R0 | R0's b = 4 new-task calibration accuracy minus the candidate's, ≤ 0.05 |
| C5 | Meaningfully reduced forgetting | **my operationalisation:** calibration final forgetting (mean over tasks 0–3 of max-ever minus final) at least 0.10 lower than R0's |
| C6 | Enough valid probes and historical knowledge for Stage 3 | **my operationalisation:** at b = 1 and b = 3, (a) the uniform eligible-teacher ensemble scores ≥ 20% on old-class calibration rows, and (b) ≥ 80% of seen classes have generator samples that the teacher ensemble labels correctly at least half the time (`coverage_teacher_agreement_ge_0.5`) |

C5 and C6 are written down here before any new run. The researcher may replace them. If they do, the change is logged as a deviation.

## Run order and selection
1. R1 (B03, 500 / 200 / 10) runs first.
2. Each further run (R2–R5) is chosen from R1's diagnostics, following the decision table below. A configuration is not run once an earlier one has resolved the problem.
3. **Selection:** among configurations that pass C1–C6, the one with the lowest server compute per run. If none passes, no budget is selected; the failure and its diagnosed causes are reported, and the protocol stays unchanged.

| Diagnosis after R1 | Next run |
|---|---|
| Teachers competent on old classes, generator coverage or real-NCM fidelity low | R2 (more generator steps) |
| Generator good, consolidation underfits / bias toward new task remains | R4 (more classifier epochs), then R3 (more samples) |
| Both weak | R5 |
| Teachers themselves have forgotten old classes | Report it: no consolidation budget can transfer knowledge the teachers do not hold. Run R2 only if the generator is also weak |

Fixed for every run: seed 0, the protocol (`cifar100_T5_K20_shared_dir0.5_n450_seed0`, hashes pinned), the class order, ResNet-18 and every hyperparameter not listed in R1–R5. Screening runs do not dump snapshots, only the online diagnostics (a few hundred KB). Full snapshots are taken only for the selected configuration, after a disk check.
