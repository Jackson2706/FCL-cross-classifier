# Stage 3 pre-registration: DRAFT (complete, not yet binding)

First written 2026-12-12; items completed 2026-12-13 from the design records Jackson provided
(`docs/design_records/FedDMS_claude_review_r1.md`–`r3.md` and `FedDMS_implementation_addendum.md`).
Precedence: addendum (execution), then Round 3, then the reconstructed Rounds 2 and 1.

**Why it is not binding:** it must be committed as `FEDDMS_STAGE3_PREREG.md` **before** the snapshots of the
configuration that passes the Stage 2 gate are opened. No configuration has passed
(`FEDDMS_CHECKPOINT2_RECOVERY.md`: R1 and R2 fail, R3–R5 not run per the recorded decision table). The R0 A01
snapshots were already opened for the recovery diagnosis and are not eligible. `scripts/feddms_offline.py`
refuses to run until the binding file is committed.

## Data
- Snapshots of the selected configuration: seed 0, `cifar100_T5_K20_shared_dir0.5_n450_seed0`, dumped on the
  Round 3 Sec. 5 schedule (b{0..4}_pre / _post; within tasks 1 and 3, rounds 0 and 3).
- Probes for boundary b: 10 per class of every task t < b, from the b{t}_post generator (the generator after the
  consolidation training of boundary t), latents keyed by (seed, task, class); targets from the b{t}_pre final
  uploads that saw the class (completion time). S′ from the b{b}_post generator.

## Definitions
- **H:** penultimate features of the pre-consolidation global model G with BN in eval mode, augmented with 1;
  head W = [weight | bias] (Round 2 "Operators").
- **Targets:** softmax computed in fp64, stored fp32, renormalised in fp64. Valid for client k when k saw the
  class in real data and the target is strictly correct with a − b ≥ 1e-6.
- **γ:** γ_{k,i} = clip(ρ log(a/b), 0.01, 5), ρ = 0.5; report how many valid pairs hit the floor.
- **κ:** κ_i = a log(2a/(a+b)) + b log(2b/(a+b)) (Round 1, exact top-1 barrier).
- **(M):** min ½‖W − W_g‖²_F s.t. (w_c − w_j)ᵀh_i ≥ γ_i for all j ≠ c; centrally γ_i = max over valid clients;
  constraint generation from the top m = 5 competitors.
- **(K):** same objective, KL(T̄_i ‖ softmax(W h_i)) ≤ ρ κ_i with T̄_i = mean of the valid clients' targets
  (forward-KL barycenter, Round 3 Sec. 2.2); a probe whose T̄_i is not strictly correct is dropped and logged.
  **K-sep** ablation: one constraint per (client, probe); its Phase-I outcome measures target conflict.
- **Phase-I (M):** bounded domain ‖Δ‖_F ≤ R, R = 10‖W_g‖_F (fixed now; if R = 0 report the degenerate case);
  labels FEASIBLE / INFEASIBLE_WITHIN_R (fp64 bound b′ᵀy − R‖Aᵀy‖₂ > τ = 1e-6) / NUMERICALLY_INFEASIBLE /
  UNKNOWN; (K) only NUMERICALLY_INFEASIBLE or UNKNOWN. The bounded certificate is numerical unless rounding rigour
  is established. Solver failure is never evidence of conflict.
- **Tolerances (fp64 verifier):** margin violation ≤ 1e-8, KL violation ≤ 1e-10, normalised stationarity ≤ 1e-6,
  relative gap and complementarity ≤ 1e-8. More than 1% UNKNOWN fails that variant (pauses interpretation).

## T-A experiment (Round 3 Sec. 3)
- Variants T0, T-probe, T-A1, T-A1K, T-A2u, T-A2r, T-reference; arms fixed-backbone and full-model.
- Same G, same X = P ∪ S′ with |X| = S (the run's consolidation pool size), same batch-order seed, 10 epochs,
  SGD 1e-3 momentum 0.9, BN eval, CE + KD with T = 1, λ_KD = 1; rows without a teacher of the variant use the T0
  teacher set, every fallback counted.
- T-A2r: seeded min-cost flow (addendum objective Σ_k (load_k − N/K_eligible)² + tie-breaks < 1/(100 max(1, N))).
- Boundaries b = 1 and b = 3 (200 and 600 probes).

## Endpoints
- **Primary:** global real-test accuracy on old classes (test rows 500–599).
- **Secondary:** new-class and average accuracy; probe-to-real gap; teacher competence (fraction argmax q_y = y);
  fallback count; wall time; persistent memory beyond the baseline; feature spectrum (effective rank at relative
  thresholds 1e-3 and 1e-6); gradient-interaction cosine (old-class probes vs current-class calibration rows,
  diagnostic only); linear-probe recoverability (fit on calibration rows 450–499, scored on test rows; never used
  in training).
- Calibration rows for selection only; test rows for reporting only.

## Screening criteria (Round 2 "Screening", Round 3 Q5)
Round 2 survives only as a reconstruction, so the original numbering "1–7" is not available. The criteria
it records, numbered here in the order written:
1. **Old-class gain:** ≥ 1 pp final global old-class accuracy over the comparator (screening target, not a guarantee).
2. **New-class cost:** ≤ 1 pp new-class accuracy loss.
3. **Component value:** an optimizer (A2-C over A2-R) or KL (K over M) gain below 0.5 pp suggests simplification unless
   another material benefit is shown.
4. **Centralised match:** if centralised controls (T-probe / T-A1) match distributed retention (T-A2*) across the
   diagnostics, simplify or abandon the distributed mechanism. At a fixed backbone the right comparator for A2 is
   T-probe (Round 3 Sec. 2.1); a fixed-backbone A2 advantage is reported but is not the headline.
5. **Probe validity:** probe-real correlation ≤ 0.3 → investigate (not an automatic rejection).
6. **Numerical gate:** UNKNOWN rate > 1% fails that variant; verifier maxima reported.
7. **Decisiveness:** a single seed, or a three-seed CI crossing zero, is not decisive.

## Seeds, statistics
- One diagnostic seed (0); three paired exploratory seeds 0, 1, 2 (mean, sample SD, paired differences); no strong
  significance claims (minimum sign-flip p with 3 seeds = 2/8 = 0.25). Holm correction if more than one A2 variant or
  comparator goes to confirmation; the confirmatory comparison is pre-selected before any confirmatory run.

## Still open (researcher decision)
- Which configuration passes the Stage 2 gate (none so far). The recovery diagnosis found that teachers lose old classes
  on real data while still classifying synthetic samples, and recommended treating teacher forgetting as the problem
  FedDMS must address at design level. Whether the criteria above should change in light of that is for Jackson.
