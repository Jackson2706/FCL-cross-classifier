# FedDMS v2: novelty and limitations

## What is (tentatively) new

The candidate contribution is **distributed historical memory specialization**: irreversible, class-level stewardship assignment across clients under per-client budgets, chosen by a lexicographic coverage-then-conflict criterion, combined with stewardship-aware aggregation of classifier rows.

Novelty is **conditional** on a literature check that has not been done in this implementation step. It must be checked at least against:
- Coordinated Replay Sample Selection;
- FedCBDR's global coordination of exemplar sampling;
- Re-Fed;
- FeDMRA's server-side budget allocation;
- class-wise aggregation methods (FedSSA and similar).

FeDMRA already allocates exemplar budgets across clients from the server. FedCBDR already coordinates selection globally. The difference to argue is *complementary class responsibility* with irreversibility and redundancy, not budget allocation as such.

## Not novel, and not claimed

None of these is claimed as individually novel:
- exemplar replay;
- knowledge distillation (replay-scoped KD);
- absent-class logit masking (cf. FedRS);
- class-wise or selective aggregation;
- minimum-norm quadratic-programming projections (cf. GEM-style projections);
- the KL flip barrier. Its derivation is elementary (formulation §5.1).

## Claims explicitly not made

- Global retention does **not** follow from local projection. Test 22 gives counterexamples under both FedAvg and steward-gated aggregation.
- A negative gradient cosine does not imply globally optimal separation.
- Memory concentration does not necessarily improve retention. At matched budgets the federation-wide exemplar count per class is identical under U and R/O, and concentration may hurt.
- LEX-DPCR is not globally optimal for retention. It is exact (MILP, gap 0) only for its surrogate: lexicographic coverage/redundancy/balance, then unary plus pairwise restricted-QP costs.
- Private exemplar storage gives no formal privacy guarantee. Models, O-policy cost summaries (scalars derived from private exemplars) and diagnostic counts are shared, and no DP or secure-aggregation mechanism is used.
- FedDMS v2 is not the first class-wise aggregation method.
- FedDMS v2 is not exemplar-free. It stores raw training images on clients.

## Limitations of the implementation

1. **The pairwise surrogate in Phase II** is exact only for |S_k| ≤ 2; beyond that its fidelity to the coupled cost is unknown. The costs come from 10 candidate exemplars per class at the boundary model, and features change after the boundary.
2. **The projection** is linear-margin only. Exact-KL exists as a reference solver (cvxpy); linearised KL is not implemented. γ = 1.0 is fixed a priori. The certificate holds only at receipt, for the retained exemplars and the current features.
3. **Gradient diagnostics** are computed on the first replay batch of round 0 of each task only (to bound cost). They are a sample, not an average.
4. **Local evaluation** uses up to 200 test images per class, not the full test set (cost bound). Global evaluation uses the full test set.
5. **Herding is not implemented.** Seeded random selection is used for every policy.
6. **No mid-run checkpoint resume.** A failed run restarts from the start. Memory state serialization exists and is tested, but it is not wired into a run-level resume.
7. **The synthetic controls (E00/E10) turn off A01's server-side classifier consolidation**, so E00 is not bit-identical to the existing A01 run. That is deliberate (matched cells) and documented.
8. **E11 and V2-A00 are expected to be numerically identical.** Masking is a no-op under U.
9. **WA leaves biases unchanged.** The original WA head has no bias. The cosine head is implemented as a switch but used by no prepared cell, and the projection rejects it.
10. **The O policy's client cost summaries add CPU work at each boundary** (about 3.7 s per client in a CPU benchmark with 512-d artificial features and 55 problems, so roughly 75 s per boundary for 20 clients). They also add an uplink of |C|(|C|+1)/2 floats per client.
11. **Only the CIFAR-10 IID protocol has been statically validated end-to-end** (dry run). The CIFAR-10 Dir0.5/0.1 configs resolve and validate as well; CIFAR-100 / ImageNet-100 have not been exercised.
