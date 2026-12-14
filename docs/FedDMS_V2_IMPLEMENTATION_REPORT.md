# FedDMS v2: implementation report

**Branch.** `feddms/v2`, in worktree `.claude/worktrees/v2`. It was created from `feddms/diagnostics` at `ed4db72`. Commits are local only; nothing was pushed.

No training, GPU smoke run, diagnostic inference, fitting or projection experiment was launched. Only CPU tests on artificial tensors and launcher dry runs were run.

## New and modified files

New:
- `system/flcore/feddms_v2/{__init__,memory,assignment,projection,losses,aggregation,diagnostics}.py`
- `system/flcore/clients/client_feddms_v2.py`
- `system/flcore/servers/server_feddms_v2.py`
- `scripts/feddms_v2_launch.py`
- `configs/feddms_v2/{base,methods}.yaml`
- `configs/experiments_v2/cifar10/iid/*.yaml` (16 materialized reference configs, seed 0, M = 50)
- `tests/test_feddms_v2.py`
- `docs/FedDMS_V2_*.md` (8 documents)

Modified, all additive (v1 behaviour unchanged, see "v1 compatibility"):
- `system/main.py`: registers `FedDMSv2`; its switches and numeric keys must be explicit in the config.
- `scripts/feddms_launch.py`: `launch(..., resolver=None)` uses `resolve` by default, and the attempt name now comes from `cfg["note"]`, which equals `run_name(...)` for every v1 config. One help line points to v2.
- `run.sh`: v2 routing (see the manual run guide).
- `.gitignore`: `outputs/feddms_v2_runs/`, `outputs/feddms_v2_smoke/`.

## Variants

| Stage | Cells |
|---|---|
| Stage 0 | E00, E01, E10, E11 |
| Stage 1 | V2-A00, V2-A01, V2-A10, V2-A11, V2-A20, V2-A21 |
| Stage 2 | V2-B00 (= base run), V2-B01, V2-B02, V2-B03; ablations V2-M0, V2-M2, V2-K0 |

Budgets 20/50/100/200 and concentration fractions 0.25/0.5/0.75/1.0 are available through launcher flags. Switches are listed in `bash run.sh --list`.

## Implemented mathematics and solver exactness

The full statement is in `FedDMS_V2_MATHEMATICAL_FORMULATION.md`.

**Assignment (Phase I and Phase II):** exact MILP via HiGHS with `mip_rel_gap = 0`, plus the exact sign-based linearisation of the pairwise products.
- On 55 random small instances it equals brute-force enumeration (tests and development check).
- At CIFAR-10 scale (K = 20, |C_old| = 8, B = 4, pairwise costs) it solves in 0.8 s, gap 0, on CPU.
- It is exact for the *surrogate* (pairwise-expanded restricted-QP costs), not for true retention.
- The heuristic is labelled `HEURISTIC`.

**Restricted QP:** explicit restricted constraint matrix, LP feasibility, exact least-distance NNLS, and a fp64 KKT check.
- It matches cvxpy to within about 1e-14 relative cost on random instances, and δ = Aᵀμ holds.
- Statuses: FEASIBLE, INFEASIBLE_WITHIN_R, NUMERICALLY_INFEASIBLE, UNKNOWN. Failure is never treated as zero cost.

**KL barrier:** the exact formula, proved in §5.1.
- An exact nonlinear KL reference solver exists (cvxpy, small instances).
- Linearised KL: not implemented.

## Unit tests

`tests/test_feddms_v2.py` has 27 tests: spec items 1–26 (items 15 and 17 share one test) plus 2 CPU integration tests.
- The first integration test covers the full client step with replay, KD, masking, freezing and projection, and the boundary memory update with O summaries, the exact solver and irreversible application.
- The second covers server per-round logging, retention verification, local and calibration evaluation and the summary.

Results (CPU, `CUDA_VISIBLE_DEVICES=""`, `python -B -m pytest -q -p no:cacheprovider <file>`):

- `tests/test_feddms_v2.py`: 27 passed.
- 18 existing files, all passed: can 5, common 19, datasets 4, diagnostics 3, forensics 17, launcher 8, methods 9, offline 2, online_imports 1, parity 2, projection 13, stats 4, stewardship 6, variants 11, lander 7, no_secrets 1, pro 6, reference_baselines 7.
- `tests/test_legacy_protocol.py`: FedLwF passed. **The FedDGR case hangs** (more than 15 min). It hangs identically on the unmodified starting commit `ed4db72`, so it is pre-existing and not caused by v2. The remaining 3 cases of that file were not reached.
- `tests/test_baseline_pinning.py`: did not finish in about 2 h. It drives the same legacy baselines through `main.run`, presumably stalling on the same FedDGR path. Not re-verified.

## Configuration validation

`bash run.sh ... --dry-run` resolves each config from the verified A01 CIFAR-10 config plus the v2 overrides. It then:
1. runs main.py's protocol validation (pinned protocol hashes, shared order, full participation, `fedavg_buffers`, calibration holdout) and the v2 consistency check;
2. refuses any change to the optimizer, lr, batch, epochs, rounds, model, replay ratio, loss reduction or BN policy.

All 10 screening cells, the 6 Stage 2 cells, 16 sensitivity cells and 12 non-IID cells validate.

## Deviations from the specification, and choices to review

1. **KD class set defaults to all historical classes,** not the locally retained ones. With the retained set, KD vanishes when a client keeps one class (B = 1 at boundary 0 for f = 0.5). This was found by the integration test. `v2_kd_classes: retained` is available.
2. **Masking is on in all Stage 1 cells** (the spec requires identical masking; we chose "on"). It is off in Stage 0, so E11 ≡ V2-A00 numerically, since masking is a no-op under U.
3. **E00/E10 turn off A01's server classifier consolidation** so the four Stage 0 cells are matched, and the generator is RNG-isolated. E00 is therefore not identical to the completed A01 run.
4. **The Phase-I balance tier** (a third lexicographic tier) was added to make R and O comparable at identical Phase-I values; documented.
5. **The O policy uses unary plus pairwise restricted-QP costs** from 10 candidate exemplars per class: a surrogate.
6. **Projection** uses a fixed margin γ = 1.0 at receipt, every round from task 1; it is off in Stage 1.
7. **WA leaves biases unchanged.** The cosine head is implemented but unused.
8. **Herding** is not implemented. **Run-level resume** is not implemented (`--resume` restarts).
9. **`./run.sh --status`** keeps showing v1 runs, as before. v2 status is `./run.sh --v2 --status`.
10. **Stage 2 `stage2_base`** is a placeholder (V2-A21) until the Stage 1 review, which must be done on calibration metrics. These are now logged at every boundary.
