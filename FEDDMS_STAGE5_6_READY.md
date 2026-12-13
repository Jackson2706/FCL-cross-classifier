# Checkpoint 6: FedDMS Stages 5–6 code ready (no online runs launched)

Status (2026-12-13): **the code for every FedDMS control (A02–A08), FedDMS itself and the 2×2 factorial is
implemented and tested on CPU, and smoke-tested on GPU with real CIFAR-100. No result runs are launched.**
The Stage 2 recovery gate still fails (`FEDDMS_CHECKPOINT2_RECOVERY.md`), so per the addendum scientific execution
stops here: no Stage 3 snapshot analysis, no screening runs. The researcher runs the three-seed experiments.

Design sources: `docs/design_records/` (Round 1–3 records and the implementation addendum; precedence addendum →
Round 3 → reconstructed Rounds 2/1).

## 1. What exists

| Piece | File | Tests |
|---|---|---|
| Frozen probes, completion-time targets, validity, γ, κ, barycenter | `system/flcore/feddms/probes.py` | `tests/test_feddms_projection.py` |
| (M) margin projection: exact dual block coordinate ascent (Crammer–Singer blocks), primal-dual active-set polish, top-5 working set + constraint generation; (K) KL projection: primal-dual Newton (MINRES); fp64 verifiers; spectrum; fp32 coverage | `system/flcore/feddms/projection.py` (online: torch/numpy/scipy only) | known answers, torch vs Clarabel |
| cvxpy/Clarabel reference for (M), (K), K-sep; bounded Phase-I certificate (FEASIBLE / INFEASIBLE_WITHIN_R / NUMERICALLY_INFEASIBLE / UNKNOWN) | `system/flcore/feddms/projection_offline.py` (offline only; import guard test) | certificate on a feasible and a provably infeasible case |
| Stewardship: uniform; seeded convex min-cost flow; conflict-aware search; partitioned replay shares | `system/flcore/feddms/stewardship.py` | flow = brute-force optimum, balance, determinism, cap, UNKNOWN rejection |
| Online variants and lifecycle | `system/flcore/servers/server_feddms.py`, `system/flcore/feddms/consolidation.py` | `tests/test_feddms_variants.py`: every variant end to end; all-off = A01 bit-exact (`tests/test_feddms_methods.py`) |
| Offline T-A experiment (T0 … T-reference × fixed/full) + gradient cosine + probe-real correlation | `system/flcore/feddms/offline.py`, `scripts/feddms_offline.py` (refuses to run without a committed binding pre-registration) | `tests/test_feddms_offline.py` (random tiny models; no snapshot read) |
| Run matrices | `scripts/feddms_run_matrix.py`: `screening_seed0` (B01, B03, A02, A03, A05, A07, A08, A06, Ours), `factorial_3seed` (F00 = B03, F01 = A08, F10 = A06, F11 = Ours), `exploratory_3seed`, `confirmatory` (queued, never launched without Jackson) | configs validate with the explicit-switch rule |
| Statistics | `scripts/feddms_stats.py` (existing: paired CIs, sign-flip, Holm) | `tests/test_feddms_stats.py` |
| Pre-registration | `FEDDMS_STAGE3_PREREG_DRAFT.md`, now complete from the design records; still a draft (no configuration has passed the gate) | — |

Switches (all explicit in every FedDMS config): `feddms_assignment` none/uniform/random/conflict,
`feddms_projection` none/margin/kl, `feddms_projection_scope` personalized/global, `feddms_replay`
uniform/partitioned, `feddms_transfer` uploads/probe/projected_global/steward. Constants:
10 probes per class, ρ = 0.5, γ ∈ [0.01, 5], top-m 5, conflict search ≤ 5 passes with a candidate cap of 2000
evaluations per boundary (logged).

## 2. GPU smoke (real CIFAR-100, seed 0, 2 rounds/task, 1 local epoch, g_steps 50, 30 samples/class, 1 classifier epoch)
Not a result: it shows that runs finish and how much the FedDMS machinery costs.

**FedDMS (Ours):** rc 0, 1,534 s.
- Probes per boundary: 200 frozen, 150–182 with at least one valid holder. Unprotected probes accumulate: 18 → 161 out of 800.
- Every personalized (M) solve was FEASIBLE: 20 clients × (ordinary + boundary + teacher) at every task. Effective rank of H reaches 512–513 of 513 from boundary 2 on.
- Conflict search hit the candidate cap at every boundary (1,815–3,553 solves) and lowered the total correction cost by 7–35% (0.0125 → 0.0094, 0.0222 → 0.0144, 0.046 → 0.041, 0.064 → 0.048).
- Server seconds per boundary: 96, 205, 303, 545, 28 (no assignment after the last task). Almost all of it is the conflict search.
- Steward teachers covered 600/1200 … 2190/3000 consolidation rows; the rest (current-task classes) fall back to uploads, as specified.
- Old-task accuracy is 0 after each boundary: the same forgetting the Stage 2 gate documented for A01/B03 at the corrected budget, here at a far smaller budget. This says nothing about FedDMS.

**A03 (centralized margin projection, global head):** rc 0, 626 s in total.
- Central (M) problems had 182, 349, 507, 653 and 839 probes (the valid probes of all completed tasks). Every solve was FEASIBLE, at the teacher, boundary and ordinary-sync corrections alike.
- fp64 verifier maxima over all solves: margin violation 3.0e-14, stationarity 1.1e-15, complementarity 1.2e-15, gap 6.3e-15.
- 26–84 probes per solve hit the γ floor.
- Server seconds per boundary: 28, 49, 61, 50, 76. The central (M) solve is cheap at these sizes.

**A04 (centralized KL projection, global head): impractical. Run stopped.**
- First smoke (before the barycenter fix): every central (K) problem had only 10 probes, because of the barycenter bug below. Even so, its two solves at boundary 0 (teacher and boundary corrections) took 2,822 s of server time, about 20 min per 10-probe solve. Both were FEASIBLE and verified (KL violation 7.7e-16, stationarity 3.9e-14).
- Second smoke (after the fix): the first central (K) problem has 182 probes. It produced no result after 59 min (09:41 → 10:40), so I stopped it per the 1-hour rule.
- For comparison, A03's central (M) solves of 182–839 probes take seconds (above).

**Barycenter bug found by this smoke and fixed in `36c118c`.**
- `ProbeBank.barycenter` renormalised the all-zero target rows of ineligible clients (0/0 = NaN) before masking them out. So every probe that at least one client was ineligible for was dropped: 10 of 182 survived.
- Affected: A02 (probe targets), A04, and the offline T-probe and T-A1K variants. None had been run for results. The (M)-based variants (A03, A05–A08, Ours) never use the barycenter.
- The test now requires ok = covered. It fails on the old code and passes on the fixed code.

## 3. Choices where the design records are silent (each is a switch or a constant; change if you meant otherwise)
1. **Corrections are computed server-side.** The server holds probes, targets and the assignment (Round 3 Sec. 2.1), computes Δ_k against the global eval features and adds it to client k's head in place, so Adam state is kept. The downlink is accounted as one head per corrected client. There is no `client_feddms.py`: replay weights go through the existing client.
2. **X = P ∪ S′ online.** Every FedDMS variant consolidates on all frozen probes of each usable label plus generated samples up to `generated_samples_per_class`, so |X| matches B03. The probes of the task just completed are included at the boundary where they are frozen, scored by the uploads that also teach them.
3. **Steward teachers.** For C1, the teachers of class y are the clients holding assigned probes of y whose (M) solve was FEASIBLE. Each uses the shared pre-consolidation backbone with its own projected head (Round 3 Sec. 3 T-A2 rows). Classes without a steward (the current task) use the eligible uploads; with neither, the row gets CE only.
4. **Correction schedule.** After ordinary syncs of rounds r < R − 1 and after boundary broadcasts. Personalized corrections are skipped at the final boundary, since no training follows. The A03/A04 global-head correction is kept at the final boundary because it changes the delivered model.
5. **Probe eligibility.** A client is eligible for class c if c is in its `classes_so_far` at completion. Tasks are disjoint, so this means it trained on c in real data during that task.
6. **Newly frozen probes** get stewards only at the assignment that follows their boundary. The steward teachers at boundary t use the assignment from boundary t − 1.
7. **Conflict search** runs first-improvement over probes in index order, holders in id order, single moves before swaps per holder. The candidate cap is 2000 evaluations per boundary, and the smoke above hit it every time (see Sec. 4).
8. **Replay budget rounding.** The existing matched rule `floor(n_real · synth/real)` is kept. The addendum's half-up rule gives the same value at the protocol ratio 1:1.
9. **Offline T-A data mapping.** Probes for task t < b come from the b{t}_post generator and the b{t}_pre uploads, S′ from b{b}_post (`FEDDMS_STAGE3_PREREG_DRAFT.md`).

## 4. Known limitations / decisions for Jackson
- **A04 (centralized K): solver cost.** See the A04 numbers above. The KL problem has no closed-form block structure. The torch primal-dual Newton/MINRES solver is exact (verified to ~1e-15 against Clarabel on small cases) but slow. Options: (a) accept long boundaries for A04; (b) let A04 alone use Clarabel online, an exception to the "torch solver only online" rule (which the master prompt states for (M)); (c) drop A04, which is not a critical control (registry).
- **Conflict-search cap.** With 2000 evaluations per boundary the search always stops at the cap, so A06/A08/FedDMS use a partially optimised assignment, logged with its stop reason. Raising the cap raises server time roughly linearly (about 0.15 s per solve at these sizes).
- **Unprotected probes** (no valid holder) grow to about 20% by the last boundary in the smoke. They are logged, never protected, and not invented.
- **Scientific gate.** The Stage 2 gate fails (teachers forget old classes on real data). FedDMS corrects heads toward the completion-time teachers' probe targets. Whether that addresses the diagnosed failure is the open design question in `FEDDMS_CHECKPOINT2_RECOVERY.md` §9, and it remains open.

## 5. GPU-hour estimate
Per-run time at the full budget is not measured. The matrix runner records measured runtimes and uses `--hours-per-run`
until then. FedDMS adds about 2–9 min of server time per boundary at the current cap (Sec. 2), on top of the B03 cost.

## 6. Verification
- **Readiness check (2026-12-13):**
  - All 23 methods (B01–B13, A01–A08, Ours) resolve and validate with the explicit-switch rule in all 690 configurations (3 settings × seeds 0–9).
  - Every protocol folder exists, and CIFAR-100 is at `~/data/cifar100-classes`.
  - Free disk: 58 GB.
- **FedDMS tests:** projection, stewardship, variants, offline, methods (all-off = A01) and the online import guard: **42 passed in 222 s**.
- **Full suite (`FEDDMS_SLOW=1`):** last complete pass 79/79 at Checkpoint B (`5c353ea`). The re-run after the FedDMS commits was stopped at Jackson's request after 16 passed with no failures. Re-run it before the benchmark: `FEDDMS_SLOW=1 python -B -m pytest -q tests` (about 4.5 h).
- **GPU smoke on real data:** every variant except A04 finishes, all with return code 0.
  - Ours (alone 1,534 s; in a group of 3, 1,615 s), A02 504 s, A03 626 s, A05 537 s, A06 1,634 s, A07 482 s, A08 1,573 s (A02 and A05 ran 2 at a time; A06, A08 and Ours ran 3 at a time).
  - A07: all 240 personalized (M) solves were FEASIBLE.
  - A04 was stopped, as above.
- **Several runs on the GPU at once (`--jobs`):**
  - Each run keeps 20 client ResNet-18s plus optimizer state on the GPU, about 4 GB, and peaks at about 7.7 GB while synthesizing replay (`replay.synthesize`).
  - On the 24 GB RTX 3090, 3 concurrent runs fit (total peak 23.96 GB). With 4 or 6 runs, some or all crashed with CUDA out-of-memory.
  - Ours run 3 at a time gave **bit-identical** per-task accuracies to Ours run alone, so concurrency does not change results.
  - Recommended: `--jobs 3`.
  - Replay synthesis is not chunked to save memory: the generator's batch normalization would make smaller batches give different images.
