# RESULTS — fedrua_corrected_v1 (living document)

Evidence classes are kept separate: (1) submitted aggregate claims, not re-examined here; (2) recovered historical
runs: **none recoverable** from this checkout; (3) pilots/fixtures, listed separately and never pooled;
(4) new corrected scientific runs: protocol `fedrua_corrected_v1` (CONFIGS.md), seeds declared 0–4.

Generated tables (do not edit by hand): `rebuttal/iclr2027/generated/results.md` (+ .csv/.json), produced by
`python -B Source/scripts/report_iclr2027.py --runs-root Source/outputs/iclr2027_runs/w1 --runs-root .../w2 --runs-root .../w3 --runs-root Source/outputs/iclr2027_pilot_runs2 --out rebuttal/iclr2027/generated`.
Units: accuracy in %, forgetting in percentage points; both converted from the stored fractions.

## Status (2026-11-10T23:00Z): matrix complete
100 of 100 planned scientific runs COMPLETED, 0 failed (5/5 seeds for every cell). Interrupted and failed attempts
(OOM at 3–4 concurrent jobs; container restart 2026-11-09T16:31Z) are preserved under `Source/outputs/_aborted_*`,
`_failed/` and `_interrupted_*` and are not evidence. All numbers come from `generated/results.md` (source of truth).

References (5 seeds): IID accuracy 26.98 ± 0.60%, forgetting −2.52 pp; Dirichlet α=0.1 accuracy 10.37 ± 0.97%,
forgetting −2.23 pp.

### Paired accuracy differences vs full_reference (pp; 5 paired seeds; 95% t-CI; exact two-sided sign-flip p, min 0.0625)
| Family | Variant | Mean | 95% t-CI | p | Pairs > 0 |
|---|---|---|---|---|---|
| CORE_IID | uniform_all_reliability | −0.07 | [−1.95, +1.81] | 1.00 | 4/5 |
| CORE_IID | uniform_multi_only | −0.19 | [−1.98, +1.60] | 1.00 | 4/5 |
| CORE_IID | singleton_neutral | −0.12 | [−0.47, +0.22] | 1.00 | 0/5 |
| CORE_IID | gate_always_open | −0.05 | [−0.29, +0.18] | 0.56 | 1/5 |
| CORE_IID | gate_always_closed | +1.69 | [+0.64, +2.74] | 0.0625 | 5/5 |
| CORE_IID | random_predictive_teachers | −1.97 | [−3.02, −0.91] | 0.0625 | 0/5 |
| CORE_DIR01 | uniform_all_reliability | +1.96 | [+0.06, +3.86] | 0.0625 | 5/5 |
| CORE_DIR01 | uniform_multi_only | +2.46 | [+1.14, +3.78] | 0.0625 | 5/5 |
| CORE_DIR01 | singleton_neutral | −0.32 | [−1.21, +0.57] | 0.44 | 2/5 |
| CORE_DIR01 | gate_always_open | −0.40 | [−1.14, +0.33] | 0.31 | 1/5 |
| CORE_DIR01 | gate_always_closed | +1.92 | [+1.17, +2.67] | 0.0625 | 5/5 |
| CORE_DIR01 | random_predictive_teachers | −4.37 | [−5.75, −2.99] | 0.0625 | 0/5 |
| ATTRIB_IID | local_replay_off | −3.61 | [−4.36, −2.87] | 0.0625 | 0/5 |
| ATTRIB_IID | server_replay_off | +1.96 | [+0.40, +3.52] | 0.0625 | 5/5 |
| ATTRIB_IID | both_replay_off | +1.26 | [−0.41, +2.92] | 0.125 | 4/5 |
| P3_IID | mean_weight_matched | +0.59 | [+0.12, +1.06] | 0.0625 | 5/5 |
| P3_IID | admission_matched_random_gate | +0.19 | [−0.13, +0.50] | 0.25 | 4/5 |
| P3_IID | gated_extra_clean | +1.69 | [+1.24, +2.14] | 0.0625 | 5/5 |

### What the records support (fedrua_corrected_v1 only; not the submitted protocol)
- With n=5, the exact sign-flip test cannot go below 0.0625, so no contrast passes p<0.05 on the predeclared test.
  Eleven contrasts show the same sign in 5/5 paired seeds, with t-intervals that exclude zero. They are reported as
  consistent directions, not significance.
- Eligibility-based teacher selection beats matched random selection in every pair (−1.97 pp IID, −4.37 pp α=0.1).
- Local generative replay matters in this protocol: switching it off lowers accuracy in every pair (−3.61 pp).
- The server-side stage does not help as specified. Removing the gated adversarial term (gate_always_closed), removing
  server classifier replay (server_replay_off), and replacing adversarial CE by extra clean CE (gated_extra_clean)
  each give higher accuracy in all 5 pairs. Opening the gate fully has no measurable effect.
- JS reliability weighting does not help: uniform weights are equal under IID and higher in all 5 pairs under α=0.1.
- Not tested here: verified external baselines, ImageNet, longer horizons, backbones (blocked; see PLAN.md).

### Resources
Session 1: ≈21.4 GPU-h. Session 2: 2026-11-08T06:40Z → 2026-11-10T≈22:00Z with an 8 h gap after a container
restart. Total GPU occupancy ≈ 76 GPU-h on 1× RTX 2080 Ti; monetary cost unknown. Runs take 55–93 min each with 2
concurrent jobs.
