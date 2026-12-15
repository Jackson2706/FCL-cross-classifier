# FedDMS v2 — Mathematical Formulation (strict revision)

Status: **Phase-0 specification, revised after Codex review round 1** (`docs/FedDMS_V2_CODEX_REVIEW.md`). It supersedes the bdc1d2c formulation. Statements about code describe the target; `docs/FedDMS_V2_MATH_CODE_TRACEABILITY.md` records what is implemented and tested.

Every implemented equation carries an ID (`[M1.x]`, `[G.x]`, `[L.x]`, `[A.x]`, `[R.x]`, `[Q.x]`, `[E.x]`). These IDs are used in code comments and in `docs/FedDMS_V2_MATH_CODE_TRACEABILITY.md`.

Section §0 lists the places where this document deliberately departs from, or sharpens, the request text, with the counterexample or reason for each.

## 0. Issues found in the requested formulation, and resolutions

| # | Issue | Evidence | Resolution |
|---|---|---|---|
| I1 | A single linear deficit Σν_cξ_c with q_c=2 does **not** prefer coverage over redundancy: stewards {0,2} and {1,1} both give deficit 2, so Phase I may leave a class with no steward. | Enumerated (artificial). | Phase I becomes two lexicographic tiers: (a) uncovered weight Σν_cζ_c with Σ_k a_{k,c}+ζ_c ≥ 1, then (b) redundancy deficit Σν_cξ_c with Σ_k a_{k,c}+ξ_c ≥ q_c. Both are linear, solved exactly by MILP; this is still "coverage first" [M1.6]. |
| I2 | The closed-form two-objective cost in spec §9.3 is valid only for r_1, r_2 > 0. With r_1 < 0 its first case returns ½u_1² although δ=0 is feasible (true cost 0). | u=(−1,−0.5), ρ=0.3. | The general cost is computed by exact active-set enumeration of the 2-constraint QP. The closed form is used only as a test oracle on the positive-residual domain [Q.3]. |
| I3 | Evaluation protocol: the repository's global accuracy is argmax over **all C outputs** (`global_eval.py:58`); the spec requires argmax over **seen** classes. Seen-restricted accuracy is never lower than all-output accuracy. Reporting v2 seen-restricted against baselines' all-output numbers would bias the comparison toward v2. | Synthetic: 0.104 (all) vs 0.264 (seen). | v2 logs **both**. Tables compare like with like: the protocol metric (all outputs) against existing baselines, and the seen-restricted metric only between v2 variants, unless baselines are re-evaluated [E.1]. |
| I4 | Masked-CE "full CE" control: the original implementation's CE uses all C outputs, including unseen future rows, which contradicts spec §3.1 ("unseen future classes must not participate"). | `client_genreplay.py` uses `nn.CrossEntropyLoss` on all outputs. | Three loss modes: `active` (A_k, default), `seen` (C_seen, the "full CE" ablation) and `all` (legacy; used only to prove parity with the original loss, test 24) [L.1]. |
| I5 | Phase II with m_{k,c} as free integers and f concave is a nonlinear integer program. When U<0, m=m_min is optimal and capacity goes unused, which would confound the uniform-vs-concentrated comparisons (unequal occupancy). | — | m_{k,c} is not a Phase-II decision variable. It is the deterministic **fill rule** [M1.4] (equal split of M_k over S_k, capped by availability, leftover re-spread), so occupancy is maximal and equal across policies whenever availability permits. Phase II optimizes a only. Exact reference: enumeration on small instances. Scalable: seeded local search over a with Phase-I value pinned [M1.8]. |
| I6 | Reconstruction step size 1/L_F with the conservative Hessian bound and μ=0.01 is safe, but may move the classifier very little in J ≤ 20 iterations. | Condition number ≈ L_CE/μ. | Specified as requested (`v2_rec_lr_scale=1.0`, η=1/L̂_F). Objective, gradient norm, step and the conditioning bound κ ≤ (L̂_CE+μ)/μ are logged, so a near-no-op is visible. Scales in (0,2) still guarantee descent, and scales in (0,1] the η/2 bound [R.6]. |
| I7 | Reconstruction on augmented inputs would make F stochastic. | Train transform is random crop/flip. | Reconstruction features use the deterministic test transform on private training rows/memory [R.1]. |
| I8 | Global margin-QP (spec §13) needs a distributed solver whose messages (A_kᵀλ_k, weighted feature sums) leak more than class-level gradients, and whose finite iterates may violate constraints. | — | Centralized solver: artificial-tensor reference only. A distributed dual projected-gradient solver is specified as an off-line reference, tested against the centralized one on artificial tensors. It is **not wired into training**. Documented blocker: message privacy, finite iterates may violate constraints, and new-class protection is not designed [Q.6–Q.9]. FedDMS-v2-QP therefore means "dual-QP assignment cost" (§9 of the spec), not global margin projection. |
| I9 | Uniform allocation cannot satisfy Σ_c a_{k,c} ≤ B_k with B_k = ⌈C_old/2⌉. | — | Uniform is defined with B_k = |avail_k| (every available class). Only the concentrated policies use B_k = max(1, ⌈C_old/2⌉) [M1.5]. |
| I10 | The common new-class rule coincides with FedAvg on new rows **iff** n_{k,c}^new / n_k^new is constant across accepted clients. The pinned IID split (`make_fcl_protocol.py`, per-class `array_split`, shared order) has this up to ±1 image; Dirichlet splits do not. | Codex R1 #7. | The separate true-FedAvg control (`v2_aggregation=fedavg`) is kept as required, and the doc states the IID coincidence. |

## 1. Notation

- Clients 𝒦 = {1..K}, tasks t = 0..T−1, classes per task C_new^t, C_old^t = ∪_{τ<t} C_new^τ, C_seen^t = C_old^t ∪ C_new^t.
- Model θ = (φ, W, b): h_φ(x) ∈ ℝ^512 (ResNet-18 avg-pool output, `models.py:10`), W ∈ ℝ^{C×512}, b ∈ ℝ^C, C = num_classes (fixed width, row c ↔ class id c).
- Augmented quantities: h̄ = [h; 1], W̄ = [W b] ∈ ℝ^{C×513}, z = W̄ h̄.
- M_k: memory capacity (exemplars). H_k: Gram matrix (never the memory).
- ℓ_CE(z, y; S) = −z_y + log Σ_{c∈S} exp z_c, for y ∈ S.

## 2. M1 — Distributed memory stewardship

**[M1.1] Memory state.** B_{k,c}^t ⊆ private training rows of client k with label c. m_{k,c} = |B_{k,c}| and Σ_c m_{k,c} ≤ M_k. Manifest entry per sample: (sample_id = (class, global_row), label, acquisition_task, retained_through_task, evicted_at_task | null).

**[M1.2] Candidates at the boundary closing task t.** P_{k,c} = B_{k,c}^t for c ∈ C_old^t, and D_{k,c}^t (current-task rows) for c ∈ C_new^t. Nothing else; in particular no reloading of past tasks, no transfer between clients, and no calibration or test rows. Availability n^avail_{k,c} = |P_{k,c}|.

**[M1.3] Irreversibility.** For a class without renewed exposure, B_{k,c}^{t+1} ⊆ B_{k,c}^t, so m^{t+1} ≤ m^t. Retained subsets are **prefixes** of a fixed seeded permutation of P_{k,c} (`perm = rng([seed, 7919, k, c, t_acq])`), so shrinking keeps nested subsets. An evicted id can never re-enter (`ResurrectionError`).

**[M1.4] Fill rule** m(S_k): split M_k equally over S_k by largest remainder (ties by class id), cap each class at n^avail_{k,c}, re-spread the leftover over uncapped classes, and repeat until no capacity can be placed. Requires m_{k,c} ≥ m_min for c ∈ S_k. S_k = ∅ gives m = 0. Occupancy = min(M_k, Σ_{c∈S_k} n^avail_{k,c}), so equal occupancy across policies needs the selected classes to support it.

**[M1.5] Constraints.** a_{k,c} ∈ {0,1}; a_{k,c} = 0 unless n^avail_{k,c} ≥ m_min (eligibility); Σ_c a_{k,c} ≤ B_k; m_min·a ≤ m ≤ n^avail·a.
- Effective cap B̃_k = min(B_k, ⌊M_k/m_min⌋) (Codex R1 #3). It is enforced in both MILP tiers, the enumeration, the random objective and every local-search move.
- Concentrated policies: B_k = max(1, ⌈|C_old^{t+1}|/2⌉).
- Uniform: B_k = #eligible classes.
- Stewards: E_c = {k : a_{k,c} = 1, m_{k,c} > 0}.

**[M1.6] Phase I (exact, MILP), lexicographic.**
1. ζ* = min Σ_c ν_c ζ_c s.t. Σ_k a_{k,c} + ζ_c ≥ 1, ζ_c ≥ 0.
2. D* = min Σ_c ν_c ξ_c s.t. Σ_k a_{k,c} + ξ_c ≥ q_c, ξ_c ≥ 0, Σ ν ζ = ζ*.

Defaults: ν_c = 1, q_c = 2. Necessary (not sufficient) condition for zero deficit: Σ_k B_k ≥ Σ_c q_c. Feasibility report: uncovered classes (ζ_c > 0), below-redundancy classes, and the necessary-condition check.

**[M1.7] Phase II objective** (maximised over a with Phase-I values pinned):
J(a) = Σ_{k,c} a_{k,c} U_{k,c} f(m_{k,c}(S_k)) − λ_I Σ_k Σ_{c<d} a_{k,c} a_{k,d} I_{k,c,d}, with f(m) = log(1+m)/log(1+M_k).
- Conflict-aware: U = Q.
- Aggregation-aware: U = αQ + βU^align.

**[M1.8] Solvers.**
- `exact`: Phase I by MILP; Phase II by enumeration over all a with the pinned Phase-I values (small instances only; refuses above a size limit).
- `heuristic`: Phase I by MILP. Phase II by seeded local search (moves: add, drop or swap one class at one client, **and the two-client exchange** k:c→d, j:d→c, which single-client moves cannot reach (Codex R1 #5)). A move is accepted only if it (i) keeps every constraint of [M1.5], including B̃_k, (ii) keeps both Phase-I values exactly, and (iii) strictly increases J; first improvement, in a seeded order. The result is a **neighbourhood optimum** and is reported as such (`HEURISTIC_NEIGHBOURHOOD_OPTIMUM`); a stop at the 10,000-move budget is reported separately as `HEURISTIC_MOVE_CAP` and carries no optimality claim (Codex R4 #9). Reported: status, ζ*, D*, J, accepted moves, runtime, seed. The exact gap is reported where enumeration is possible.
- `random`: seeded **random-objective** optimisation. u_{k,c} ~ U(0,1) i.i.d. (fp64, `rng([seed, 31337, boundary])`) is maximised by MILP over the pinned Phase-I optimum set, respecting B̃_k. The result is feasible and reproducible but **not** uniform over the optimum set (Codex R1 #4 gives a biased example), and is described that way.
- `uniform`: a_{k,c} = eligibility.

**[M1.9] Concentration statistics (descriptive only).** χ = C_old/B and q̄ = KB/C_old. Reported per boundary: occupancy, per-class totals Σ_k m_{k,c}, redundancy |E_c|, evicted counts, permanently unavailable classes.

## 3. Retention geometry (G)

The common state at the boundary closing task t is the aggregated (and, if enabled, reconstructed) **global** model, with the encoder in eval mode and features from the deterministic test transform. All seen-class logits are used, S = C_seen^t.

**[G.1]** R_{k,c}(W̄) = (1/n_{k,c}) Σ_{x∈P_{k,c}} ℓ_CE(W̄h̄(x), c; C_seen).

**[G.2]** g_{k,c} = vec ∇_{W̄} R_{k,c} = vec[(1/n) Σ (p − e_c) h̄ᵀ], restricted to the rows in C_seen (unseen rows have zero gradient by construction). Computed in fp64.

**[G.3]** s_{k,c,d} = g_{k,c}ᵀ g_{k,d} / (‖g_{k,c}‖‖g_{k,d}‖). It is **undefined** if either norm is < τ_g = 1e−10; undefined pairs are counted and logged, and the fallback is I = 0 (recorded, not silent). I_{k,c,d} = max(0, −s_{k,c,d}).

**[G.4]** H_k = G_kᵀ G_k (symmetric PSD in exact arithmetic; the eigenvalue floor is checked in the tests).

**[G.5] Competence.** Q_{k,c} = (1/n_{k,c}) Σ 1[argmax_{j∈C_seen} z_j = c] ∈ [0,1]. This is in-memory competence, not held-out accuracy.

**[G.6] Leave-one-client-out reference.**
- Per-class pooled gradient without k: Ḡ_c^{(−k)} = Σ_{j≠k} n_{j,c} g_{j,c} / Σ_{j≠k} n_{j,c}.
- G_ref^{(−k)} = Σ_{c∈C_ref^{(−k)}} ω_c^{(−k)} Ḡ_c^{(−k)}, with ω^{(−k)} uniform over C_ref^{(−k)} = {c : Σ_{j≠k} n_{j,c} > 0}.
- Classes lost by leaving k out are logged as `missing_reference`; ω is renormalised over the remainder. This is the documented fallback; the reference is then a different objective, recorded.

Empty conventions (Codex R1 #6): geometry is computed only for classes with n_{k,c} > 0. If C_ref^{(−k)} = ∅, then G_ref^{(−k)} := 0 and U^align is undefined (logged).

**[G.7]** U^align_{k,c} = ⟨G_ref^{(−k)}, g_{k,c}⟩ / (‖G_ref^{(−k)}‖‖g_{k,c}‖); undefined under the same threshold rule (U^align := 0, logged).

**[G.8] Information transmitted** (per client per boundary):
- Conflict-aware: n and Q (2|C| scalars) plus the cosine and interference triangles (2·|C|(|C|−1)/2 scalars).
- Aggregation-aware: additionally g_{k,c} ∈ ℝ^{|C_seen|×513} per candidate class.
- Dual-QP cost: additionally the Gram H_k (|C|²) and residuals r_k (|C|).
- Accounting (`upload_bytes.assignment`) counts these fields as computed, in fp64: a simulator payload, not an optimized wire format.

Raw images and individual features are never sent. Gradients can leak information: **no privacy claim is made.**

## 4. M2 — Local learning (L)

**[L.1] Active set.** A_k = S_k ∪ C_new,k, where C_new,k = current classes with n_{k,c}^new > 0. The loss mode `active` uses A_k, `seen` uses C_seen^t, and `all` uses all C rows (legacy parity). Every target label must lie in the set, otherwise a `ValueError` is raised.

**[L.2] Masked CE.** ℓ_mask(z, y; A) = logsumexp_{c∈A} z_c − z_y, computed by setting inactive logits to −∞ before `cross_entropy`. Hence ∂ℓ/∂z_c = 0 for c ∉ A (direct gradient only; Adam moments, other losses and backbone drift can still move those rows).

**[L.3]** L_new = mean over the current batch; L_replay = mean over the replay batch (separate means). L_k = L_new + λ_r L_replay, with λ_r = 1. A term whose part of the batch is empty (task 0, no retained memory, or a batch with no replay item) is omitted, never divided by zero. KD likewise.

**[L.4] Replay exposure.** Each step draws |B_replay| = |B_new| memory samples by cycling seeded permutations of B_k; repeats are counted and logged. The exposure ratio is defined on processed examples.

**[L.5] Optional KD** (off in the core): L_KD = (T_d²/|B_replay|) Σ_{x∈B_replay} KL(p_T ‖ q_T), with p_T = softmax(z_teacher,old/T_d) and q_T = softmax(z_student,old/T_d) over **all** C_old classes. The teacher is the frozen global model at the end of the previous task. Replay inputs only.

**[L.6] Optional strict row freezing.** Rows ∉ A_k (and their bias, plus Adam exp_avg / exp_avg_sq) are restored after each step. Off by default.

## 5. M3 Stage I — Aggregation (A)

Accepted set 𝒦_r = `uploaded_ids` after the drop/time/finite filters (`serverbase.py:522`).

**[A.1] Backbone and BN.** α_k = n_k^new / Σ_{j∈𝒦_r} n_j^new (= `len(train_data)`). φ_g = Σ α_k φ_k. Float BN buffers use the same α, and `num_batches_tracked` keeps the first upload's value (existing `fedavg_buffers` policy). A zero denominator raises. **Stage I cohort** 𝒦_r: accepted uploads (framework filters, finite parameters and float buffers) that took at least one successful optimizer step; a client with no step (e.g. an empty Dir 0.1 shard) would upload the unchanged global model and is excluded (Codex R3 #1, R4 #4). Participation depends on current data only (a current batch of size < 2 is skipped whatever the replay source), so the real and synthetic gate cells take the same steps.

**[A.2] Historical row c** (aggregation `steward`): E_{c,r} = {k ∈ 𝒦_r : a_{k,c} = 1, m_{k,c} > 0}, β_{k,c} = m_{k,c}/Σ_{E} m, w̄_{g,c} = Σ β w̄_{k,c} (the weight and bias share β). If E_{c,r} = ∅, the previous global row and bias are kept and the fallback is logged.

**[A.3] New row c:** weights n_{k,c}^new over E_{c,r}^new = {k ∈ 𝒦_r : n_{k,c}^new > 0}. If the set is empty, the previous row is kept.

**[A.4] Ordinary historical rows** (aggregation `ordinary`): α_k over 𝒦_r, with new rows as [A.3] and unseen rows kept. **True FedAvg** (`fedavg`): every parameter α-averaged (`serverbase.aggregate_parameters`).

**[A.5] Unseen-future rows** (c ∉ C_seen) are kept from the previous global model under `steward` and `ordinary`.

## 6. M3 Stage II — Joint global reconstruction (R)

**[R.1] Common encoder.** The broadcast (φ_g, W̄_g^{(0)}) is frozen. Each reconstruction client computes h̄_i = h̄_{φ_g}(x_i) in eval mode (global BN buffers) from the deterministic test transform, under `torch.no_grad`. Encoder parameters and buffers are checked unchanged.

**[R.2] Data.** Q_{k,c} = B_{k,c} (assigned retained memory) for c ∈ C_old^t, and D_{k,c}^t for c ∈ C_new^t. N_c = Σ_{k∈𝒦_rec} |Q_{k,c}|, and C_rec = {c ∈ C_seen : N_c > 0}. **Stage II cohort** 𝒦_rec: every selected client with a finite upload, **including memory-only clients that took no local step** (their retained memory is valid data). 𝒦_rec ⊇ 𝒦_r.

**[R.3] Objective.**
F(W̄) = Σ_{c∈C_rec} ω_c R_c(W̄) + (μ/2)‖W̄_S − W̄_S^{(0)}‖_F², where:
- R_c = (1/N_c) Σ_k Σ_{x∈Q_{k,c}} ℓ_CE(W̄h̄, c; C_seen), i.e. all seen classes in the softmax, with no masking;
- ω_c = 1/|C_rec| (class-balanced) or N_c/Σ N (`sample`);
- S is the set of optimised rows: C_seen, minus C_seen \ C_rec when `v2_rec_freeze_missing` (default true); unseen-future rows are never optimised or used.

μ = 0.01 (provisional), and μ > 0 is required. F is μ-strongly convex in the free coordinates, so it has a unique minimiser. If C_rec = ∅, or no free row remains, reconstruction is **skipped** and logged (Codex R1 #1). The cohort 𝒦_rec, the examples and ω stay fixed for the whole solve. A client failure mid-solve aborts the solve (the global model stays at W̄^{(0)}, logged); there is no silent re-weighting.

**[R.4] Distributed gradient.**
F_k(W̄) = Σ_c (ω_c/N_c) Σ_{x∈Q_{k,c}} ℓ_CE. Then ∇F = Σ_k ∇F_k + μ(W̄ − W̄^{(0)}) on free rows.
- Clients receive N_c and ω_c (scalars) and return ∇F_k at the common W̄^{(j)}.
- The server **sums** them with no additional weighting and adds the proximal term once.
- Each client gradient is computed analytically: ∇F_k = Σ_c (ω_c/N_c) Σ (p − e_c) h̄ᵀ [R.5].

**[R.5] Per-example gradient.** ∇_{W̄} ℓ_CE = (p − e_y) h̄ᵀ, with p = softmax over C_seen.

**[R.6] Smoothness and step size.**
- The per-example Hessian (diag p − ppᵀ) ⊗ h̄h̄ᵀ has norm ≤ ½‖h̄‖², because λ_max(diag p − ppᵀ) ≤ ½ (checked numerically over 2000 random p: max 0.4999995).
- L̂_F = ½ Σ_c (ω_c/N_c) Σ_k Σ_{x∈Q_{k,c}} ‖h̄‖² + μ. Clients send per-class Σ‖h̄‖² (scalars).
- η = v2_rec_lr_scale / L̂_F, with scale ∈ (0,2) (validated). Full-gradient descent runs for J_rec iterations. By the descent lemma, F(W̄^{(j+1)}) ≤ F(W̄^{(j)}) − η(1 − ηL̂_F/2)‖∇F‖², which is at least (η/2)‖∇F‖² for scale ≤ 1 (checked in the tests). The returned iterate is W̄^{(j_stop)}; with a finite budget it is not the exact minimiser.
- Logged per iteration: F, ‖∇F‖ and η, plus the stop reason (`iterations` | `grad_tol`).

**[R.7] Schedule.** `v2_reconstruction ∈ {off, round, boundary, every_J}`; for `every_J`, reconstruction runs when (r+1) % J == 0, and the last round of each task is always included. J_rec ∈ {1, 5, 10, 20} (config only, never swept automatically).

**[R.8]** The reconstructed (φ_g, W̄^{(j_stop)}) is the global model: it is evaluated and broadcast. The pre-reconstruction global accuracy is also logged, so Δ_rec,old and Δ_rec,new can be computed [E.4].

**Communication** (per reconstruction): per client and per objective evaluation (iterations + 1, counted as `evaluations`), the full head down and (F_k, ∇F_k) up, plus one statistics message of 2 scalars per class the client holds. Accounting uses fp64 as exchanged in the simulator (`bytes_up`, `bytes_down`); a compact fp32 free-row protocol would send |free|·513 values instead.

## 7. Optional extensions (Q) — off by default

**[Q.1] Linearised loss-QP.** C(S) = min ½‖δ‖² s.t. G_Sᵀδ ≤ −r_S, with r_c = R_c − ε_c (no clipping) and ε_c = (1 − ρ_r) R_c (provisional ρ_r = 0.1).

**[Q.2] Dual.** max_{μ≥0} μᵀr_S − ½μᵀH_Sμ, with H_S = G_SᵀG_S and δ* = −G_Sμ*. KKT residuals are verified (primal, dual, stationarity, complementarity, gap). An infeasible primal (detected by an LP) gives cost +∞ with status INFEASIBLE.

**[Q.3] Two-objective law** (r > 0, |ρ| < 1): spec §9.3 closed form, used as the oracle. General residual signs use active-set enumeration, with zero gradients screened first (g = 0: feasible iff r ≤ 0). Parallel (ρ = 1): C = ½ max(0, u_1, u_2)². Antiparallel (ρ = −1): v = ĝ_1ᵀδ must satisfy u_2 ≤ v ≤ −u_1, so C = ½ dist(0, [u_2, −u_1])², and INFEASIBLE if u_2 > −u_1.

**[Q.4] Restricted geometry.** With δ = P_S v, H_S^restricted = G_Sᵀ P_S P_Sᵀ G_S, computed directly from the masked gradients and never as a principal submatrix of the unrestricted H.

**[Q.5] Dual-QP assignment cost.** The interference term λ_I Σ a a I is replaced by λ_I Σ_k C(S_k) (option `v2_interference=dualqp`, heuristic solver only).

**[Q.6] Margin constraints.** (w̄_{y_i} − w̄_j)ᵀ h̄_i ≥ γ_i for j ∈ C_seen \ {y_i}.
- γ_i = min(γ_max, ρ_m d_i^ref) for d_i^ref > 0. The reference is the frozen completion-time global model, with the margin taken over its seen support; a tie d_i^ref = 0 counts as not correct. A misclassified reference sample gets **no constraint** (excluded and logged).
- Competitors that are new relative to the reference model use the same γ_i.
- Then A_{(i,j)} has +h̄_i in block y_i and −h̄_i in block j, and b_{i,j} = γ_i − (w̄_{y_i}^{(0)} − w̄_j^{(0)})ᵀ h̄_i.

**[Q.7] Margin-QP.** min ½‖Δ‖² s.t. AΔ ≥ b. Dual max_{λ≥0} λᵀb − ½λᵀAAᵀλ, with Δ* = Aᵀλ*.

**[Q.8] Bounded Phase I.** min s s.t. AΔ + s1 ≥ b, ‖Δ‖ ≤ R, s ≥ 0. For y ≥ 0 with 1ᵀy ≤ 1, the lower bound is bᵀy − R‖Aᵀy‖.
- A verified positive bound gives INFEASIBLE_WITHIN_BOUND.
- Slack variant: min ½‖Δ‖² + λ_s Σξ s.t. AΔ + ξ ≥ b, **ξ ≥ 0, λ_s > 0** (Codex R1 #8); positive slack is labelled `slack_violation`.
- Statuses: FEASIBLE / INFEASIBLE / INFEASIBLE_WITHIN_BOUND / NUMERICAL_FAILURE / UNKNOWN.

**[Q.9] Distributed dual** (off-line reference only): λ_k ← [λ_k + η(b_k − A_k Δ)]₊ with Δ = Σ_k A_kᵀλ_k, and 0 < η < 2/‖AAᵀ‖₂ for the **global** stacked A. A = 0 is handled separately (Δ = 0, feasible iff b ≤ 0). Finite iterates *may* violate the constraints. Status UNKNOWN unless KKT residuals fall below tolerance within the budget. **Not wired into training** (I8).

**[Q.10] KL barrier.** κ(p, c) = a log(2a/(a+b)) + b log(2b/(a+b)), with a = p_c > b = max_{j≠c} p_j and 0·log 0 = 0. If KL(p‖q) ≤ ρ_KL κ with 0 < ρ_KL < 1, then q_c > q_j for all j ≠ c. This is a per-example statement on a common support. L_KL ≤ ½ mean ‖h̄‖².

## 8. Evaluation (E)

**[E.1]** A_{t,j}: accuracy on task j after task t, under argmax over all C outputs (protocol, comparable to baselines) **and** over C_seen^t (spec §3.1). Both matrices are logged.

Tasks are indexed from 0. **[E.2]** AA_t = (1/(t+1)) Σ_{j=0}^{t} A_{t,j} (task average), plus sample-weighted accuracy over the pooled seen test set. These coincide on balanced CIFAR-10 test sets; both are reported.

**[E.3]** For t ≥ 1, F_t = (1/t) Σ_{j=0}^{t−1} (max_{s∈{j..t−1}} A_{s,j} − A_{t,j}), **not clipped**, so negative values are kept.

**[E.4]** A_old, A_new, and H = 2 A_old A_new / (A_old + A_new) (H = 0 when the denominator is 0). A_old and A_new are pooled over the test samples of C_old^t and C_new^t respectively. At t = 0, forgetting, A_old, H and Δ_rec,old are `null`. Δ_rec uses the same prediction mask before and after reconstruction. Also Δ_rec,old and Δ_rec,new (observed changes, not causal effects).

**[E.5]** Seeds: mean and sample s.d. (n − 1); paired seed differences.
