# FedDMS reconciliation, round 3 (Claude Code)

**Reviewer:** Claude Code (Opus 5.5) · **Date:** 2026-12-12 · **Code reference:** commit `d852c18c3ad94b25958755153dffca9a7e24fad0`, unchanged. This is read-only reconciliation, not implementation approval.
**Input:** ChatGPT's Round 3 response, as relayed by Jackson.

**Summary.** I accept ChatGPT's two corrections to round 2: A1 is not proven to dominate A2 on accuracy, and the rank argument has a multi-target exception. I accept the four-cell factorial control, five tasks for the diagnostic, and the screening (not decisive) status of the thresholds. I found no new fundamental flaw in the design. I did find two concrete Stage-1 issues that must be fixed before any run (Section 4, items S1 and S2):
- **S1:** the existing test loader shuffles with the global torch RNG, so an added global evaluation would silently change the baseline's training trajectory.
- **S2:** the held-out calibration split for the representation diagnostic has to be built into the protocol files at Stage 1. It costs no code: generate with `--n-train 450`.

**Recommendation: READY FOR DIAGNOSTIC IMPLEMENTATION, Stages 1–2,** once Jackson approves.

---

## 1. Verdicts on ChatGPT's six answers

| # | ChatGPT's position | Verdict | Note |
|---|---|---|---|
| Q1 | A2's main case is consolidation and online representation learning. A1's minimum-distance optimality does not prove accuracy dominance. Hypothesis restated as "coordinated complementary retention reduces destructive interference in federated representation learning" | **ACCEPT** | Round 2's "A2 cannot beat A1" was too strong. Corrected statement in Section 2. |
| Q2 | The rank argument fails for multiple client-specific targets on the same probe. Conflict = price of joint retention. For margins, combine obligations by the strongest margin | **ACCEPT** | The combination rule is fixed in Section 2.2. |
| Q3 | Margin QP primary, KL as comparison; ρ = 0.5, γ ∈ [0.01, 5]; Clarabel via CVXPY (needs approval); labels FEASIBLE / NUMERICALLY_INFEASIBLE / UNKNOWN | **ACCEPT** | The certificate correction is right. Section 2.3 gives a bounded-domain version that is rigorous. Document how many probes the γ_min floor affects. |
| Q4 | C1 with T = 1, λ = 1, uniform averaging; T-oracle renamed T-reference; match information, compute and storage; split fixed-backbone and full-model transfer; one shared fallback | **ACCEPT** | Section 3 gives an exactly matched design: every variant uses the same student example set and only the target source changes. |
| Q5 | 1.0 / 0.5 pp are screening targets; 3 seeds are exploratory; pre-select the confirmatory comparison | **ACCEPT** | One addition: if more than one A2 variant or comparator goes to confirmation, use a Holm correction. With 3 paired seeds the minimum sign-flip p is 2/8 = 0.25, as ChatGPT says. |
| Q6 | 3 tasks for smoke, 5 for the diagnostic; snapshots at later boundaries | **ACCEPT** | The manifest and disk estimate are in Section 5. |
| — | Four-cell factorial (replay partition × personalized projection) | **ACCEPT** | This is an online (Stage 5) experiment, because replay cannot vary offline. Keep A1 and A1-probe as centralized arms beside the 2×2. |
| — | Random stewardship as eligibility-constrained, soft-balanced assignment; probe-level vs class-level responsibilities kept separate | **ACCEPT**, with a concrete rule | Seeded min-cost flow. Each valid probe goes to exactly one client for which it is valid, with a convex penalty on load above the eligible-holder mean and tiny seeded random costs to break ties. Log loads, bottlenecks and unprotected probes (probes valid for no client). For Stage 5 replay, set client k's replay share of class c in proportion to the fraction of c's assigned probes that k holds. Probe and replay budgets are then tied explicitly and never assumed interchangeable. |
| — | Linear-probe diagnostic on a separate held-out calibration split; gradient-interaction measurements | **ACCEPT** | The split is solved at protocol generation (S2). Gradient-interaction measurements (cosines between old-class and current-class backbone gradients on probes) are a diagnostic only. |

---

## 2. Corrected rank argument and A1 vs A2

### 2.1 What is and is not established
- **Established (fixed backbone):** A2 adds no representable capacity to the final single head. It also has no information that A1 and T-probe lack: everything a steward knows is computed from the global features H, the frozen targets and the assignment, all of which the server holds.
- **Not established:** that A1 gives better real-test accuracy. A1 minimizes ‖W − W_g‖ subject to constraints, and accuracy is a different objective. A2 followed by distillation solves a different problem. A mixture of steward softmaxes, mean_k softmax(W_k h), is not a single softmax, so it can give the student non-representable targets that regularize differently.
- **Consequence:** at a fixed backbone, the right competitor for A2 is **T-probe** (same targets, used directly), not A1 alone. If fixed-backbone A2 beats T-probe, the advantage comes from target shaping or regularization. That is a weaker and more fragile claim than the representation-learning one. Report it, but do not make it the headline.

### 2.2 How A1 combines multiple client targets
- **(M) margin, primary:** for each distinct probe i, set γ_i = max over clients k for which i is valid of γ_{k,i}. That gives one constraint per (i, j). The rank argument then applies exactly: if rank(H) = N, A1 (M) is feasible.
- **(K) KL, comparison:** use one aggregated target per probe, T̄_i = the arithmetic mean of T_{k,i} over valid clients. This is the minimizer of Σ_k KL(T_{k,i} ‖ q) over q, so it is the natural forward-KL barycenter. κ_i and validity are computed from T̄_i. If T̄_i is not strictly correct, the probe is dropped and logged.
- **Ablation (K-sep):** separate constraints for every client target. This is where *target conflict* can occur despite full rank, as ChatGPT notes. Record its Phase-I outcome as the measure of target conflict.
- A2 stewards hold only their own targets, so there is no target conflict inside a steward.

### 2.3 Rigorous infeasibility for (M)
Shift the origin to W_g (Δ = W − W_g) and add a bounded domain ‖Δ‖_F ≤ R. Take R = 10·‖W_g‖_F and fix it before Stage 3. Phase-I is then:

min t s.t. A·vec(Δ) + t·1 ≥ b′, t ≥ 0, ‖Δ‖_F ≤ R.

For any y ≥ 0 with 1ᵀy ≤ 1, weak duality gives **t\*_R ≥ b′ᵀy − R·‖Aᵀy‖₂**. Compute this independently in fp64, using the solver's y only as a candidate. If the bound exceeds τ = 1e-6, report **INFEASIBLE_WITHIN_R**. That is a rigorous statement, and it is also the scientifically relevant notion, since an unbounded correction is a "price" anyway. If the solver reports infeasibility but the bound is ≤ τ, report NUMERICALLY_INFEASIBLE. Report UNKNOWN otherwise. For (K), use only NUMERICALLY_INFEASIBLE or UNKNOWN unless a similar bounded-domain bound is derived. Solver failure is never evidence of conflict.

---

## 3. Information- and compute-matched transfer experiment (T-A, offline)

**Fixed for every variant:**
- the same starting global G at the chosen boundary (pre-consolidation, task b);
- the same frozen generator version and **the same student example set** X = P ∪ S′, where P is all N_p frozen probes and S′ is a seeded synthetic pool of size S − N_p, so |X| = S, the paper_v1 pool size;
- the same batch order seed, epochs (10), optimizer (SGD 1e-3, momentum 0.9), BN in eval, CE + KD with T = 1 and λ_KD = 1;
- the same fallback: if S_y is empty, use the T0 teacher set, and log every fallback.

**Only the target source varies:**

| Variant | KD target on P | KD target on S′ | Teacher passes on S′ | Persistent memory beyond baseline |
|---|---|---|---|---|
| T0 | final uploads (class-eligible) | same | uploads | 0 |
| T-probe | **frozen targets** T̄ | uploads | uploads | targets (≤ 6.4 MB) |
| T-A1 | projected global (M) | same | 1 model | γ values and labels (≈ 16 KB) |
| T-A1K | projected global (K) | same | 1 model | targets |
| T-A2u | all eligible personalized heads | same | shared backbone + K heads | K × 205 KB of heads |
| T-A2r | random-partition stewards | same | shared backbone + stewards' heads | stewards' heads |
| T-reference | frozen completion-time full models | same | K full models | K × 44.9 MB per task (not memory-matched) |

Because the student example set and step count are identical, **student compute is matched exactly**. Teacher forward passes and memory differ by construction and are reported in the table's columns, not hidden. Personalized-head teachers share the backbone, so their cost is one backbone pass plus K head matmuls per batch.

**Two arms per variant:** fixed-backbone (head-only optimization) and full-model.

**Endpoints:**
- global real-test accuracy on old classes (primary), then new classes and average;
- probe-to-real gap;
- teacher competence (fraction where argmax q_y = y), fallback count, wall time.

Run at boundaries b = 1 and b = 3 (200 and 600 probes).

---

## 4. Finalized Stage 1–2 checklist

All work happens on a new branch (`feddms/stage1`). Nothing is pushed to `main`, and FedRUA code and configs stay untouched except for the one hook.

| # | Item | Detail |
|---|---|---|
| 1 | Protocol files | `make_fcl_protocol.py --order shared --n-train 450` for Dir 0.5, Dir 0.1 and IID, seeds 0–9, K = 20, T = 5, plus smoke K = 2, T = 3. Commit the npy files (train_assign is 100×450 int64, about 360 KB) with protocol.json and hashes under `outputs/feddms_v1_protocols/`. |
| 2 | **S2: calibration split** | With `--n-train 450`, rows 450–499 of each class are never allocated, because the loader takes `pool = data[:500]` and indexes it with `train_assign` (`data_utils.py:90, 94–96`). Those 50 images per class become an evaluation-only calibration pool, separate from the test rows 500–599. No code change. Clients get 450 images per class, the same for every rerun baseline. |
| 3 | `requirements.lock` | pip freeze of the run environment, committed. |
| 4 | `server_ourv2.py` | The only baseline edit: line 733 `self.send_models()` becomes `self._ordinary_broadcast(task, i)`, whose default body calls `send_models()`. |
| 5 | `server_feddms.py` | `FedDMSServer(OursV2)`: `set_clients` override; `evaluate_global`; snapshot dumper (Section 5); startup asserts (shared order and hashes, normalized data mode, `fedavg_buffers`, sync full participation, `nz`, C0 control values, `n_train = 450`). With `feddms.mode: off` it is a passthrough apart from evaluation and dumps. |
| 6 | **S1: RNG isolation** | `load_test_data` uses `shuffle=True` (`clientbase.py:216`), which draws from the global torch RNG. Any added or reordered evaluation pass therefore shifts every later DataLoader shuffle and changes training. `evaluate_global` and the dumper must run inside `torch.random.fork_rng` and also save and restore NumPy and Python RNG state, or use a dedicated `torch.Generator` with `shuffle=False`. |
| 7 | `main.py` | Register `algorithm: FedDMS` (same head split as Ours_v2). |
| 8 | Configs | `feddms_v1_dir05_diag.yaml` and `feddms_v1_smoke.yaml`, with every C0 control explicit and YAML `num_clients` matching the protocol's K. |
| 9 | Equivalence test | CPU, deterministic, smoke protocol. FedDMS-off vs OursV2 must match **bit-exactly** in: (a) all parameter and buffer tensors after every round and boundary; (b) every client's Adam state tensors; (c) torch, NumPy and Python RNG states at the end of each round; (d) the accuracy matrix and per-round accuracies. (d) holds because the global model equals the clients right after a send. |
| 10 | Other tests | `evaluate_global` equals client eval right after send; RNG isolation (the extra eval leaves RNG state unchanged); snapshot round-trip (loaded tensors identical, hashes recorded); calibration rows are never loaded by any client; asserts fire on a mismatched protocol or K. |
| 11 | Runs | Full existing suite, then smoke, then **one** 5-task shared Dir 0.5 seed-0 run with the Section 5 dump schedule. Copy outputs off-box immediately: `RUNNING.md` says `/workspace` is not persistent. |
| 12 | Stage-2 report | Global accuracy matrix, old/new split, whether old-class accuracy is above floor, wall time, snapshot hashes, disk used. |

---

## 5. Snapshot manifest and disk estimate

Sizes (fp32 state_dicts): ResNet18-100 44.9 MB; AdvancedGenerator 22.8 MB; 20 uploads 898 MB. R = 5, so R−2 = 3.

| Point | Contents | Size |
|---|---|---|
| Boundary b ∈ {0,1,2,3,4}, before consolidation | 20 final uploads (r = R−1) with classes_so_far/task_dict; aggregated G; generator before training (version b) | 0.97 GB |
| Same boundary, after consolidation | G\*_b; generator after training (version b+1) | 0.07 GB |
| Within task t ∈ {1, 3}, rounds 0 and 3 | 20 uploads + aggregated G | 2 × 0.94 GB per task |
| Every point | config_resolved, protocol hashes, RNG states, round/task ids, environment hash, sha256 of every tensor file | < 1 MB |

**Total:** 5 × 1.04 GB + 2 × 1.88 GB ≈ **8.9 GB** in fp32. Excluded: client Adam states (not needed offline; adding them would raise the total to about 18 GB) and critic or generator optimizer states. Probes and synthetic pools are not stored; Stage 3 regenerates them from the saved generators with fixed seeds and records their hashes. The container overlay quota is 32 GB, so this fits, but the snapshots must be copied off before the lease ends.

---

## 6. Stage 1–2 vs deferred work

| Stages 1–2 (after Jackson's approval) | Deferred (separate approval each) |
|---|---|
| Shared-order protocols with calibration holdout; lock file | CVXPY/Clarabel install (Stage 3) |
| `_ordinary_broadcast` hook | `probes.py`, `projection.py` ((M), (K), Phase-I, verifier) |
| `FedDMSServer` (off mode), `evaluate_global` with RNG isolation, dumper, asserts | `transfer.py` (C1) and `feddms_offline.py` (T-A) |
| `main.py` registration, configs | `clientfeddms.py` (matched replay, partitioned replay, personalized heads) |
| Equivalence and isolation tests | Random stewardship flow; conflict-aware assignment |
| One instrumented 5-task baseline run | Online factorial (Stage 5); full baselines and confirmatory seeds (Stage 6) |

---

## 7. Remaining blockers for Stage 3

1. **Approval to install** cvxpy and clarabel, in a separate `requirements-diagnostic.txt`, offline use only.
2. **Stage-2 outcome:** old-class global accuracy must be clearly above floor. If it is not, revisit budgets before any offline analysis.
3. **Pre-registered Stage-3 analysis plan:** the T-A variants and arms from Section 3, boundaries b = 1 and b = 3, endpoints, the screening thresholds, ρ, γ bounds and R. This must be written before the snapshots are opened.
4. **Full-text novelty audit** of ReSCENE, PRO/PRO-MAX, FeDMRA, MAS, FedAGC, CAN, GEM/A-GEM and CCVR. It is not needed to *run* Stage 3, but it is required before the Stage 4 decision. FeDMRA and CAN come first.

None of these blocks Stages 1–2.

---

## 8. Final recommendation

**READY FOR DIAGNOSTIC IMPLEMENTATION: Stages 1–2 only**, once Jackson explicitly approves. S1 (RNG isolation) and S2 (`--n-train 450` calibration holdout) are part of that scope. Stages 3–6 stay **NOT APPROVED** until the Section 7 items are closed. I have no further design objections and see no reason for another full theory round before Stage 2 evidence exists.
