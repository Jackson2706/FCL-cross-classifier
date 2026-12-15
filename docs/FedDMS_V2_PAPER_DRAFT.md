# FedDMS v2 — paper draft (skeleton; no results yet)

> Status: method and analysis sections are drafted from the implemented formulation. **No experiment has run with
> this code.** Every result statement below is a placeholder `[RESULT: …]` and stays one until a validated run fills it.
> References are `[CITE: name]` placeholders; bibliographic details are filled only from sources actually read
> (see `FedDMS_V2_BASELINE_REGISTRY.md`). Nothing here asserts a publication status.

## Title (working)

Distributed Memory Stewardship for Federated Class-Incremental Learning

## Abstract (draft)

In federated class-incremental learning, each client can keep only a small private buffer of past examples, while
the server must keep one classifier that separates every class seen so far. We study how a fixed federation-wide
memory should be distributed. FedDMS v2 assigns each historical class to a few *steward* clients, under per-client
budgets and an irreversible-eviction constraint. Assignment is lexicographic: cover every class, then meet a
redundancy target, then optimize a utility and gradient-interference objective. Steward-gated aggregation averages
historical classifier rows only over clients that retain those classes. A joint reconstruction step then refits the
global head on the union of private memories with a frozen encoder, using an exact distributed gradient.
[RESULT: summary of CIFAR-10 findings, including negative findings].

## 1. Introduction (outline)

- Problem: FCIL with private real exemplars; the local-to-global retention gap; synthetic replay was ineffective in
  our earlier setting [RESULT: replay gate].
- Question: given M exemplars per client, *who* should remember *which* class?
- Contributions (conditional on the novelty check in `FedDMS_V2_NOVELTY_AND_LIMITATIONS.md`):
  1. exact lexicographic coverage/redundancy assignment with irreversible memory;
  2. steward-gated historical row aggregation;
  3. joint global head reconstruction with an exact distributed gradient and a certified descent step;
  4. controlled factorials that separate each mechanism, including a true-FedAvg control.

## 2. Related work (to write after the literature check)

Exemplar replay in FCIL [CITE: Re-Fed], [CITE: GLFC], [CITE: FedCBDR]; coordinated exemplar selection
[CITE: Coordinated Replay Sample Selection]; server-side budget allocation [CITE: FeDMRA]; restricted softmax
[CITE: FedRS]; class-wise aggregation [CITE: FedSSA]; gradient-projection memories [CITE: GEM]; post-hoc
classifier calibration in FL [CITE: to identify].

## 3. Setting

Zero-based tasks t = 0..T−1 with disjoint class sets C_new^t. C_seen^t = ∪_{s≤t} C_new^s and C_old^t = C_seen^t \ C_new^t.
Client k holds private rows of the current task plus a buffer B_k with Σ_c m_{k,c} ≤ M_k. Model = encoder φ +
linear head W̄ (augmented with bias). Evaluation uses argmax over all outputs (comparable to baselines) and over
C_seen (secondary).

## 4. Method

### 4.1 Memory stewardship (formulation [M1.1]–[M1.8])

Candidates at a boundary are the retained buffer and the current-task rows only. Retained subsets are prefixes of a
seeded permutation, so eviction is irreversible. Client capacity is B̃_k = min(B_k, ⌊M_k/m_min⌋) classes, and
allocation follows a deterministic fill rule. With s_c = #stewards of class c:

- Phase I: minimize the uncovered count ζ = Σ_c [s_c = 0], then the redundancy deficit D = Σ_c max(0, q − s_c),
  both exactly (MILP).
- Phase II: with (ζ, D) pinned, maximize Σ_k [Σ_{c∈S_k} U_{k,c} f(m_{k,c}) − λ_I Σ_{c<d∈S_k} I_{k,c,d}] with f(m) = log(1+m)/log(1+M_k), where U
  is competence or aggregation-aware utility and I is the clipped negative class-gradient cosine on the boundary model.
- Policies: uniform (every eligible class), random (seeded random-objective MILP), conflict-aware, aggregation-aware.

### 4.2 Local learning ([L.1]–[L.6])

CE masked to the active set A_k = (retained classes) ∪ (current classes). Separate means for new and replay batches.
One replay sample per current sample, drawn by cycling through the buffer. Optional replay-only KD from the previous
global model.

### 4.3 Steward-gated aggregation ([A.1]–[A.5])

Encoder and BN: FedAvg over clients that took a local step. New-class rows: weighted by current per-class counts. Historical row c: averaged over the
accepted stewards of c with weights β_{k,c} = m_{k,c}/Σ m; the previous row is kept if no steward is accepted.
Unseen rows keep their previous weight and bias.

### 4.4 Joint reconstruction ([R.1]–[R.8])

With φ frozen and over all clients holding data (including memory-only clients), minimize
F(W̄) = Σ_{c∈C_rec} ω_c (1/N_c) Σ_{(x,c)} ℓ_CE(W̄ φ̄(x), c; C_seen) + (μ/2)‖W̄ − W̄_0‖²_free.
The gradient is Σ_k ∇F_k plus the proximal term, added once. A step η = s/L̂ with s ∈ (0, 2) and L̂ = ½ Σ_{c∈C_rec} (ω_c/N_c) Σ_{x of class c} ‖φ̄(x)‖² + μ (an upper bound on the Lipschitz constant of ∇F, using λ_max(diag p − ppᵀ) ≤ ½)
guarantees monotone decrease; for s ≤ 1, F decreases by at least (η/2)‖∇F‖². The reconstructed head becomes the
global model only if every step succeeds (atomic commit).

### 4.5 Optional constraint-based extension ([Q.1]–[Q.10])

A coupled dual-QP assignment cost replaces the pairwise penalty (FedDMS-v2-QP). Margin-QP, bounded Phase I and the
KL barrier are offline analysis tools with certificates. They are not part of training.

## 5. Analysis (statements proved in the formulation and checked numerically)

- Exactness of the distributed gradient (Prop., [R.4]); smoothness bound and descent ([R.6]).
- Two-objective QP law valid only for positive residuals; general case by active-set enumeration ([Q.3]).
- Counterexamples: averaging projections breaks the joint constraints; a mean-KL budget is not a per-example
  certificate ([Q.9], [Q.10]).

## 6. Experiments

Setting as in `FedDMS_V2_EXPERIMENT_PROTOCOL.md`.
- 6.1 Replay sanity gate — [RESULT: T1].
- 6.2 Memory × aggregation — [RESULT: T2].
- 6.3 Reconstruction — [RESULT: T3].
- 6.4 Ablations and sensitivity — [RESULT: T5, T6].
- 6.5 Non-IID and resources — [RESULT: T7, T8].

## 7. Limitations

See `FedDMS_V2_NOVELTY_AND_LIMITATIONS.md`. In particular: no formal privacy, exemplar-based (not exemplar-free),
surrogate-optimal assignment only, frozen-encoder reconstruction.
