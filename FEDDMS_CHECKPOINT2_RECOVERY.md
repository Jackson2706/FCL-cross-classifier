# Checkpoint 2 recovery report

Status: **FINAL — revised gate FAILS; no budget selected; Stage 3 not started.** All runs: seed 0, `cifar100_T5_K20_shared_dir0.5_n450_seed0` (pinned hashes), ResNet-18, K = 20, T = 5, 5 rounds per task. Criteria were recorded before R1 (`FEDDMS_CHECKPOINT2_CRITERIA.md`, commit 4633ad1). Screening uses calibration rows 450–499; test rows are reported separately.

## 1. Original budget, verified
The resolved config of the Stage 2 A01 run gives:
- g_steps 500, generated_samples_per_class 200, classifier_epochs 10;
- generator lr 2e-4, clip 10, λ_cls / kd / bn = 1 / 1 / 0.1;
- classifier SGD 1e-3, momentum 0.9;
- clients: Adam 1e-3, batch 64, 5 local epochs, 1:1 matched replay.

These match the researcher's assumption.

**One discrepancy.** `generator_batch_size: 128` is never reached. The generator batch is `min(#usable labels, 128)` with one distinct class per sample, so it is 20, 40, 60, 80 and 100 at b = 0–4. This rule is inherited from the historical code and kept by the bit-exact parity anchor. It is unchanged in every R-run.

## 2. Diagnosed causes of the original failure (R0 = Stage 2 A01, from its snapshots)
Evaluation-only diagnostics (`system/flcore/common/diagnostics.py`, `scripts/feddms_diagnose.py`, `outputs/feddms_v1/recovery/r0_diagnostics.json`):

| Check | Finding |
|---|---|
| Label mapping and normalisation | Correct. Real rows go through ToPILImage→ToTensor→Normalize(CIFAR stats). The generator ends in Sigmoid→the same Normalize. The new loader reproduces the recorded global test matrix exactly (b = 1: 0.0675 / 0.4350). |
| **Teacher competence** (final uploads, real calibration rows) | **Teachers have forgotten old classes.** Uniform-ensemble accuracy on the oldest task is 1.1%, 0.0%, 0.0% and 0.0% at b = 1–4. The best single client never exceeds 3.3%. On the current task they reach 50–64%. |
| **Generator fidelity** | Teacher agreement on synthetic samples is **100% for every class and boundary** (coverage 1.0). The post global model also agrees 100%. Measured against real data, though, fidelity decays with task age: nearest-real-class-mean accuracy of oldest-task samples is 65%, 64%, 50% and 21% (b = 1–4), and cosine to the own real class mean is 0.49 for old tasks versus 0.84 for the new task. The synthetic pixel mean is shifted by about −0.2σ per channel. |
| **Classifier bias** | Extreme recency bias. **90–95% of old-class calibration predictions land in the newest task** (unbiased about 1/(b+1)), and old samples put 84–91% of their softmax mass on new classes. Before consolidation it is 95–99%. |
| **Representation** | Largely intact. A ridge probe on frozen penultimate features (fit on calibration, scored on test) recovers old tasks at 19–35%, close to newer tasks (23–42%), and consolidation leaves it unchanged (pre ≈ post). |
| Consolidation dynamics | CE on the synthetic set falls from 0.06 to 0.0016 within 10 epochs. The update norm is 0.3–0.5. The classifier fits synthetic samples almost perfectly without transferring to real old classes. |
| Generator loss | The BN-statistics term dominates: ≈ 85–90 (×0.1). Gradient norms of 33–76 are always clipped at 10. |
| Old/new replay counts | Matched replay at 1:1: each client's synthetic total equals its real batch total, spread over the missing seen classes by largest remainder. Old-class synthetic share per round ≈ 50%. |

**Diagnosis.**
- **Primary cause: teacher forgetting through a synthetic–real gap.** During task b, clients train on real task-b data plus generator replay of old classes. They keep classifying the synthetic old-class samples correctly (100%) while losing old classes on real images (≤ 3%). So replay maintains a synthetic shortcut, not real-class knowledge.
- **Its effect on the generator:** each new generator is trained against these teachers, so it learns samples the teachers accept, and its real fidelity decays with task age.
- **Its effect on consolidation:** consolidation fits these samples and leaves the strong recency bias in place.
- The representation still holds old-class information. The failure is in the decision layer and in the knowledge the teachers carry, not mainly in representation forgetting.

## 3. Runs
| Run | Method | g_steps | samples/class | cls epochs | Config | Commit |
|---|---|---|---|---|---|---|
| R0 | A01 | 500 | 200 | 10 | `configs/feddms_v1/a01_dir05_diag.yaml` | c1a724d |
| R1 | B03 (T = 1, λ_KD = 1, uniform eligible teachers) | 500 | 200 | 10 | `configs/feddms_v1/recovery_r1_b03.yaml` | ba41591 |
| R2 | B03 | 2000 | 200 | 10 | `configs/feddms_v1/recovery_r2_b03.yaml` | 1d17b62 |

The R-configs differ from A01 only in `method_id`, `consolidation_kd_weight`, the three budget keys, output paths, W&B offline, no snapshots, and `recovery_diagnostics: true`. Diagnostics are proven not to change training (`tests/test_feddms_diagnostics.py`). Resolved configs are in each run dir (`resolved_config.json`).

## 4. Results (final boundary b = 4, post-consolidation)
| Run | split | avg | old | task 0 | task 1 | task 2 | task 3 | new (task 4) | forgetting |
|---|---|---|---|---|---|---|---|---|---|
| R0 | calib | 0.1408 | 0.0365 | 0.004 | 0.006 | 0.056 | 0.080 | 0.558 | 0.4552 |
| R0 | test | 0.1427 | 0.0349 | 0.0025 | 0.0095 | 0.0485 | 0.079 | 0.574 | 0.4605 |
| R1 | calib | 0.1200 | 0.0090 | 0.000 | 0.000 | 0.004 | 0.032 | 0.564 | 0.4923 |
| R1 | test | 0.1242 | 0.0086 | 0.000 | 0.000 | 0.0055 | 0.029 | 0.5865 | 0.4954 |
| R2 | calib | 0.1210 | 0.0085 | 0.000 | 0.000 | 0.003 | 0.031 | 0.571 | 0.5080 |
| R2 | test | 0.1261 | 0.0104 | 0.000 | 0.000 | 0.009 | 0.0325 | 0.589 | 0.4945 |

### Criteria (calibration)
| Run | C1 avg ≥ 0.25 | C2 old ≥ 0.20 | C3 task 0, 1 ≥ 0.10 | C4 new drop ≤ 5 pp | C5 forgetting −0.10 | C6 teachers / coverage | Pass |
|---|---|---|---|---|---|---|---|
| R0 | ✗ | ✗ | ✗ | (ref) | (ref) | ✗ | ✗ |
| R1 | ✗ | ✗ | ✗ | ✓ | ✗ (+0.037, worse) | ✗ | ✗ |
| R2 | ✗ | ✗ | ✗ | ✓ | ✗ (+0.053, worse) | ✗ | ✗ |

### Generator and teacher diagnostics, R1 (per boundary b = 1..4)
- **Teacher ensemble, oldest task:** 0.7%, 0.0%, 0.1%, 0.0%. Best client on any old task ≤ 5.1%.
- **Generator:** teacher agreement 100% everywhere. Real-NCM on the oldest task: 78%, 53%, 34%, 28%.
- **Old→new prediction share:** 99.9%, 99.8%, 99.7%, 98.7%, compared with 90–95% in R0.
- **Linear probe, oldest task:** 35%, 28%, 25%, 23% (about R0's level).
- **Consolidation:** CE + KD loss plateaus at 0.04–0.25 (no longer near zero). Update norm 0.27–0.38.

### Generator and teacher diagnostics, R2 (per boundary b = 1..4)
- **Teacher ensemble, oldest task:** 0.7%, 0.0%, 0.0%, 0.0%. Best client on any old task ≤ 7.9%.
- **Generator:** teacher agreement 100% everywhere. Real-NCM on the oldest task: 70%, 40%, 48%, 30% (R1: 77/52/34/28). Middle tasks improve (task 1 at b = 4: 78% vs 58%).
- **Old→new prediction share:** 99.8%, 99.8%, 99.1%, 98.6%.
- **Linear probe, oldest task:** 34%, 27%, 26%, 24% (unchanged).

**R1 interpretation.** The C1 targets come from teachers that hold no real old-class knowledge, so KD reinforces the teachers' recency-biased soft distributions. Old-class accuracy *drops* relative to A01. KD cannot transfer knowledge the teachers do not have.

### Runtime and peak resources
| Run | wall | server s/boundary | peak RSS | peak GPU alloc |
|---|---|---|---|---|
| R0 | 2,042 s | 83 / 267 / 224 / 117 / 294 | 6.96 GiB | 6.13 GiB |
| R1 | 2,650 s (diagnostics included) | 221 / 229 / 240 / 230 / 221 | 4.36 GiB | 6.17 GiB |
| R2 | 5,566 s (diagnostics included) | 707 / 734 / 750 / 791 / 1147 | 4.22 GiB | 6.02 GiB |

**R2 interpretation.** Four times the generator steps make the samples somewhat more faithful to real classes, but every accuracy number is unchanged (within 1 pp of R1) at about 3.6× the server time. The bottleneck is not generator optimisation.

## 5. Selection
**No configuration selected.** Neither R1 nor R2 passes C1–C6; only C4 holds. Following the decision table recorded before R1 (`FEDDMS_CHECKPOINT2_CRITERIA.md`, row "teachers themselves have forgotten old classes"), R3–R5 were **not run**:
- R3 (more samples) and R4 (more classifier epochs) change only consolidation. Consolidation already fits the synthetic set (CE → 0.0016 in R0), and with KD it transfers the teachers' own distributions. Neither can add old-class knowledge that the teachers (≤ 7.9% on any old task) do not hold.
- R5 combines both with more generator steps, which R2 already showed does not help.

The protocol is unchanged. The original budget (500/200/10) stays the reference.

## 6. Updated baseline registry
`docs/FedDMS_baseline_registry.md` (the current statuses are kept there). All five references were found and read; none has official code.
- **CAN:** exemplar-free. Appendix since obtained from the PMLR PDF; being implemented.
- **PRO / PRO-MAX:** class-feature memory. Implemented with unit tests; unspecified values set to recorded choices; the shared warm-up is a protocol switch (off in the main table).
- **FeDMRA and FedCBDR:** store real exemplars, so they don't fit the data-free table.
- **ReSCENE:** uploads real-initialised surrogates, so it doesn't fit the data-free table.

## 7. Design documents
- The original r1–r3 reviews are not available.
- The master prompt is preserved verbatim at `docs/design_records/`.
- The reconstruction with an explicit UNRESOLVED list is `docs/FedDMS_design_reconstructed.md`.
- A Stage 3 pre-registration draft is in `FEDDMS_STAGE3_PREREG_DRAFT.md`.
- Deviation logged: the recovery diagnosis opened the R0 snapshots.

## 8. Remaining blockers
1. **Method-level, not budget-level: client (teacher) forgetting.** During task b, clients trained on real task-b data plus generator replay keep classifying synthetic old samples (100%) but lose real old classes (≤ 8%). This is the cause in R0, R1 and R2. Fixing it changes the method (e.g. the local replay objective or what the teachers are), which is a design decision for the researcher, not a screening choice.
2. **Extreme recency bias** (≥ 98.6% of old-class predictions go to the newest task in B03). It is downstream of 1, but a bias-correction component would be a design change too.
3. Stage 3 criteria still rest on the reconstructed design; the original r1–r3 reviews are unavailable.
4. The 8.4 GB R0 snapshot set has no verified backup (no second disk); it is kept in place. Disk free: about 14 GB.

## 9. Recommendation on Stage 3
**Do not start Stage 3** (or the three-seed runs) on A01/B03 as configured. The revised gate fails, and the diagnosis says more budget will not change that. What the evidence supports next:
1. Treat teacher forgetting as the problem FedDMS has to solve, and decide at design level how (the representation still carries old-class information: a probe recovers 18–37%).
2. Re-run the Stage 2 gate (same protocol, same criteria) on the revised method before opening Stage 3.
3. Meanwhile, the baseline programme continues on CPU/GPU independently of this gate.
