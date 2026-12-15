# FedDMS v2 strict: novelty and limitations

## Candidate contribution (conditional)

1. **Distributed historical memory specialization.** Irreversible, class-level stewardship of real exemplars across
   clients under per-client budgets. Assignment is lexicographic: exact coverage first, then exact redundancy
   deficit, then a utility/conflict objective [M1.6]–[M1.8].
2. **Steward-gated aggregation of classifier rows.** Historical rows are averaged over accepted stewards only,
   weighted by retained counts [A.2].
3. **Joint global classifier reconstruction.** After aggregation, the clients' private memory and current data
   define one class-balanced, seen-softmax CE objective over the shared head, with a frozen common encoder. Its exact
   gradient is the sum of client terms (test 46/47), and it is minimized by full-gradient descent with a certified
   monotone step [R.3]–[R.6].

Novelty is **conditional** on a literature check that this implementation step has not done. Check at least:
- Coordinated Replay Sample Selection (coordinated exemplar choice);
- FedCBDR (global coordination of exemplar sampling);
- Re-Fed;
- FeDMRA (server-side budget allocation across clients);
- class-wise aggregation methods (FedSSA and similar);
- FedRS (restricted softmax for missing classes);
- federated classifier re-training or calibration after aggregation (for example, methods that retrain the head
  from client feature statistics).

FeDMRA already allocates budgets and FedCBDR already coordinates selection. The difference to argue is complementary
class *responsibility* (coverage, redundancy, irreversibility) coupled to the aggregation rule, not budget allocation
as such. The reconstruction is a plain distributed gradient method; its novelty, if any, is only in what it is coupled to.

## Not claimed as novel

Exemplar replay; replay-only KD; active-set masked CE (cf. FedRS); class-wise or selective aggregation; minimum-norm QP
projections (cf. GEM); the KL flip barrier (elementary derivation, formulation [Q.10]).

## Claims explicitly not made

- Coverage-then-utility assignment is **not** optimal for retention. It is exact (enumeration or MILP) only for its own
  surrogate; the heuristic solver reaches a neighbourhood optimum of Phase II with Phase I pinned (test 11).
- A negative gradient cosine does not imply harmful interference after training, and a positive one does not imply
  safety.
- Concentration does not necessarily help. Under the fill rule, total exemplars per class across the federation can
  match uniform, and concentration may hurt.
- Reconstruction minimizes a CE surrogate on stored and current rows at a frozen encoder. It does not guarantee
  higher test accuracy, and with μ = 0.01 and J_rec ≤ 20 it may barely move the head (formulation I6). This is
  logged, not hidden.
- Averaging independent per-client projections does not preserve the union of constraints (test 68), and a mean-KL
  budget is not a per-example guarantee (test 70). Neither the global margin-QP nor the KL barrier is used in training.
- **No formal privacy.** Raw images stay on clients, but models and the summaries the server needs are shared:
  per-class counts, competence/alignment scalars, interference matrices, and reconstruction gradients/statistics of
  the head. Gradients of the head are computed from private features. No DP or secure aggregation is used.
- FedDMS v2 is not exemplar-free and is not a memory-matched comparison with generator or feature-memory methods on
  exemplar counts alone (spec §19).

## Limitations of the implementation

1. **Solvers.** `exact` enumerates assignments; use it only on small instances (tests, sanity checks). The production
   default is the seeded local search (add / drop / swap / two-client exchange), which can miss the Phase II optimum; a stop at the move budget is labelled `HEURISTIC_MOVE_CAP`.
2. **Geometry at the boundary only.** Competence, interference and alignment are computed once per boundary from the
   candidates under the boundary model. Features change afterwards.
3. **Pairwise surrogate.** The interference penalty is pairwise; the coupled dual-QP cost (FedDMS-v2-QP) is optional,
   uses ρ_r = 0.1 a priori, and costs more CPU at each boundary.
4. **Cohorts.** Stage I averages only clients that took a successful optimizer step; reconstruction uses every client
   with a finite upload, including memory-only clients. A reconstruction with any failure or descent violation is not
   committed (Stage I head kept) and makes the run invalid for screening (launcher check).
5. **Reconstruction scope.** Only the linear head moves; the encoder and BN are frozen. Seen classes without
   reconstruction data are frozen by default (ablation: competitor-only update). Reconstruction uses the test
   transform on training rows, never calibration or test rows.
6. **Selection.** Seeded random prefixes, identical across cells; herding is not implemented.
7. **Gate matching.** On CUDA an AMP overflow skips an optimizer step; paired gate cells (G10 vs G11) can then
   differ in successful steps even with matched batches. Compare `batches`, `steps` and accepted ids in
   `v2_rounds.jsonl` before claiming matched updates. The replay gate does not share a task-0 checkpoint across runs; task-0 equality relies on
   seeding and RNG isolation and must be checked from the matrices.
8. **No mid-run resume.** A failed run restarts. Memory serialization exists and is tested (test 56), but no run-level
   resume uses it. `--resume` relaunches failed keys from the start and never overwrites completed attempts.
9. **v1 launcher.** Commit `a9eda65` removed `configs/feddms_v1/`, so the v1 launcher's resolve path (and five tests
   in `tests/test_feddms_launcher.py`) fail with FileNotFoundError. v2 does not depend on it: v2 reads the
   materialized A01 configs. Not repaired here, to avoid changing v1.
10. **Validation coverage.** The 15-cell screen dry-runs on CIFAR-10 IID, Dir 0.5 and Dir 0.1 (seed 0); CIFAR-100 and
   ImageNet-100 have not been exercised. No training run has been made with this code.
