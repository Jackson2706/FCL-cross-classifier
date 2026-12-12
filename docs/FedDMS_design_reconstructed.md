# FedDMS research design, reconstructed from the available records

**Status:** reconstruction, 2026-12-12. Nothing here is new design. Every item cites its source. Items the records do not settle are listed as UNRESOLVED and must not be filled in by implementation choices.

## Sources
| Record | Available | Location |
|---|---|---|
| `FedDMS_claude_review_r1.md`, `_r2.md`, `_r3.md` (the agreed design; Round 3 wins) | **no**: never provided to this session and not on disk | — |
| `FedDMS_helpers_draft.patch` | no | — |
| FedDMS master implementation prompt (12 Dec 2026), which summarises r1–r3 plus Jackson's two amendments | yes | `docs/design_records/FedDMS_master_prompt_2026-12-12.md` (verbatim) |
| Checkpoint 2 recovery decision (researcher, 12 Dec 2026) | yes (pasted in session) | summarised in `FEDDMS_CHECKPOINT2_CRITERIA.md`, `FEDDMS_CHECKPOINT2_RECOVERY.md` |

The original review texts can't be preserved because they aren't available. The master prompt is preserved verbatim instead.

## Agreed elements (all from the master prompt)

**Setting.**
- FCIL with a single global model. CIFAR-100, ResNet-18, K = 20, T = 5, 20 classes per task, shared class order, Dir 0.5 / 0.1 / IID, full participation.
- n_train = 450. Rows 450–499 form the calibration pool and rows 500–599 the test rows.
- Data-free: no real exemplars.

**Common baselines.**
- **B1 / A01:** FedAvg plus a boundary generator. The generator objective is CE + KL(teacher‖global) + λ_BN·BN-statistics, with uniform weights over the eligible teachers (class ∈ classes_so_far). The global classifier is consolidated by CE on a fixed synthetic set. Clients use matched replay and ordinary sync.
- **B2 / B03:** B1 plus the C1 transfer CE + λ_KD·KL(q_y‖p_g), with T = 1, λ_KD = 1, q_y the uniform mean softmax of the eligible final uploads, and a logged T0 fallback.

**FedDMS mechanisms** (from the method table):
- **Frozen probes** come from the saved generator version with fixed seeds, 10 per class. The frozen completion-time targets T_{k,i} come from the final uploads, eligibility-masked.
- **Probe validity:** strictly correct, with margin a − b ≥ 1e-6 after the fp32 cast.
- **Projection (M):** one margin constraint per (probe i, class j), with γ_i = max over valid clients and γ = clip(ρ·log(a/b), 0.01, 5), ρ = 0.5. Constraint generation adds the top m = 5 violated constraints. The bounded domain is ‖Δ‖_F ≤ R = 10·‖W_g‖_F, with τ = 1e-6.
- **Projection (K):** barycenter targets T̄_i, constraint KL ≤ ρκ_i. A K-sep ablation goes with it.
- **Phase-I labels:** FEASIBLE / INFEASIBLE_WITHIN_R (rigorous fp64 bound) / NUMERICALLY_INFEASIBLE / UNKNOWN.
- **Verification:** an fp64 verifier runs on every solve. Online, the torch dual solver for (M) is the only solver allowed.
- **Stewardship:**
  - A2-U (every eligible client protects all of its valid probes);
  - A2-R (seeded min-cost flow with a convex penalty above the eligible-holder mean load and tiny seeded tie-breaks);
  - A2-C (minimises the Σ‖δ_k‖² proxy on frozen features; max‖δ_k‖ as an ablation).
- **Personalized synchronization:** client k receives W_g + δ_k at ordinary syncs r < R−1 and at boundaries. Replay is assignment-proportional matched replay. C1 uses the steward heads as teachers.
- **FedDMS** = A2-C + personalized sync + assignment-proportional replay + C1 from steward heads, with (M) as the operator.
- **Internal controls** A02–A08 and the factorial F00–F11 (F01 = A08, F10 = A06, F11 = FedDMS, F00 = B03; the same assignment in all cells) follow the master-prompt mapping.

**Stage 3 (offline T-A experiment).**
- Variants: T0, T-probe, T-A1, T-A1K, T-A2u, T-A2r, T-reference.
- Arms: fixed backbone and full model.
- Shared settings: the same G; the same example set X = P ∪ S′ with |X| = S; the same batch order; 10 epochs; SGD 1e-3, momentum 0.9; BN eval; T = 1; λ_KD = 1; the same fallback.
- Boundaries b = 1 and b = 3.
- Diagnostics: a linear probe (fit on calibration rows, scored on test rows), gradient-interaction cosines, probe-validity correlation (criterion 7), and the price of joint retention (‖δ‖, new-class damage, probe-to-real gap).
- An UNKNOWN solver rate above 1% fails a variant.
- Holm correction if more than one variant goes to confirmation.

**Stage 4 gate.**
- Stop if any decisive pre-registered criterion fails: the numerical gate, probe validity, or no price of joint retention at this scale.
- If the gate passes: seed-0 comparisons, then 3-seed exploratory runs.
- Confirmatory 8–10-seed runs need Jackson's go-ahead.

**Statistics.** Paired differences, paired 95% CIs, the exact sign-flip test, Holm correction (`scripts/feddms_stats.py`, implemented).

## UNRESOLVED (needs the original reviews or a researcher decision)
1. **Abandonment criteria 1–7** (Round 2 §6, as amended in Round 3). Only some are named in the prompt:
   - criterion 7 is the probe-validity correlation;
   - criterion 4 involves "the optimizer";
   - the decisive group is the numerical gate, probe validity, and price of joint retention.

   Their thresholds and exact definitions are **not available**, and the Stage 3 pre-registration cannot be finalised without them.
2. **Round 3 §3: exact T-A definitions.** For each variant: which teacher, on which part of X, and how S′ is drawn. For the fixed-backbone arm: which layers are trainable. And what "T-reference" is.
3. **Round 3 §1: the replay-share rule.** How assignment shares map onto the per-client matched-replay weights, and how unassigned or unprotected probes are treated.
4. **The κ_i definition** in the (K) constraint, and the barycenter definition (arithmetic or geometric mean).
5. **The H matrix** whose spectrum is reported: which features and constraint rows.
6. **The A2-C degree constraints and budgets** ("the same eligibility and degree constraints, with the same budgets"): the values are not stated.
7. **The seeds** for Stage 3 probes and assignments: "the seeds" is not enumerated.
8. **Endpoints** of the T-A experiment: named only as "every endpoint".
9. **Interaction with the Checkpoint 2 recovery.** Stage 3 was designed on top of an A01 baseline with meaningful retention. The R0 diagnosis shows the teachers have lost real old-class knowledge, so frozen targets T_{k,i} from those uploads may encode synthetic-only shortcuts. This is scientifically relevant to probe validity (criterion 7) and must be weighed when the criteria are finalised.

## Recorded deviation
The Checkpoint 2 recovery diagnosis (requested by the researcher) loaded the Stage 2 A01 snapshots, `~/data/feddms_snapshots/a01_dir05_diag_s0`, before any Stage 3 pre-registration existed. Its results include a calibration-fit linear probe, which is also a Stage 3 diagnostic. To keep Stage 3 confirmatory, its analysis should run on snapshots of the **selected recovery configuration**, which do not exist yet. Their pre-registration is drafted in `FEDDMS_STAGE3_PREREG_DRAFT.md`.
