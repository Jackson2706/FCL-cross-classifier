# FedDMS v2 strict: implementation report

**Branch.** `feddms/v2-strict`, worktree `.claude/worktrees/v2s`, created from `feddms/main` at `a9eda65`.
Local commits only; nothing pushed.

**Nothing was trained.** No training, GPU smoke run, diagnostic inference, fitting or projection experiment on real
checkpoints was launched. What was run: CPU unit tests on artificial tensors, small synthetic numerical checks,
import checks, `bash -n`, and launcher dry runs (resolve + validate only). The three CIFAR-10 seed-0 protocols were
regenerated with the repository's script and match the pinned sha256 hashes.

## Files

New (v2 is a separate, identifiable method `FedDMSv2`; no v1 file is overwritten):

| Path | Content | IDs |
|---|---|---|
| `system/flcore/feddms_v2/memory.py` | private exemplar memory, provenance manifest, irreversible prefixes, per-batch draws | M1.1–M1.3, L.4 |
| `system/flcore/feddms_v2/assignment.py` | fill rule, exact Phase I (MILP), Phase II objective, policies, local search, enumeration, verifier | M1.4–M1.8 |
| `system/flcore/feddms_v2/geometry.py` | seen-softmax CE gradients, cosines, Gram, competence, leave-one-out alignment | G.1–G.7 |
| `system/flcore/feddms_v2/losses.py` | masked CE, separate means, replay-only KD, strict row freezing | L.1–L.6 |
| `system/flcore/feddms_v2/aggregation.py` | steward / ordinary / FedAvg historical rows; new and unseen rows | A.2–A.5 |
| `system/flcore/feddms_v2/reconstruction.py` | joint head reconstruction: private client terms, setup, objective, certified GD, centralized reference | R.1–R.8 |
| `system/flcore/feddms_v2/projection.py` | optional loss-QP, margin-QP, bounded Phase I, slack QP, distributed dual, KL barrier (offline tools) | Q.1–Q.10 |
| `system/flcore/feddms_v2/diagnostics.py` | all-output and seen-restricted evaluation, AA, unclipped forgetting, H | E.1–E.5 |
| `system/flcore/clients/client_feddms_v2.py` | client: data guard, replay, training, summaries, reconstruction handle | — |
| `system/flcore/servers/server_feddms_v2.py` | server: `check_v2`, accepted cohort, Stage I + reconstruction, memory boundary, logs | — |
| `scripts/feddms_v2_launch.py` | v2 launcher (inherits materialized A01 configs; manifests; checks) | — |
| `configs/feddms_v2/{base,methods}.yaml` | defaults (`config_version: v2s-2`) and 31 cells, 6 suites | — |
| `tests/test_feddms_v2.py` | 78 numbered tests of spec §21 + 2 regression tests | — |
| `docs/FedDMS_V2_*.md` | the 12 required documents | — |

Modified (additive; v1 behaviour unchanged):
- `system/main.py`: registers `FedDMSv2` and requires its switches and numeric keys to be explicit; when training
  raises, the W&B run is finished with exit code 1 before re-raising (`flcore/tracking/wandb_logger.py`: `finish(exit_code=0)`).
- `scripts/feddms_launch.py`: `launch(..., resolver=None)` defaults to the v1 `resolve`. The attempt name is read from
  `cfg["note"]`, which every v1 config sets to `run_name(...)`.
- `run.sh`: routes v2 arguments to `scripts/feddms_v2_launch.py`; no v1 method name matches the patterns.
- `.gitignore`: `outputs/feddms_v1_protocols/`, `outputs/feddms_v2_runs/`, `outputs/feddms_v2_smoke/`.

No dependency on removed FedRUA code; no new package dependency (numpy, scipy, cvxpy and torch were already installed).

## Development record

| Commit | Step |
|---|---|
| `106fde6` | Phase 0: audit, formulation, carried v2 code |
| `c5bbd55`, `075235d` | Codex math review R1 and plan review R2, reconciled (20 findings, all accepted) |
| `b2c4381` → `e52223c` | modules, client, server; tests 1–73, 78 |
| `eabe315` | configs, launcher, routing; tests 74–77 |
| `7a25c7b` | documents |
| `ebafd94`, `8e94e9c` | Codex code review R3 (12 findings, all accepted and fixed, each with a regression test) |
| `91306ca` | Codex final audit R4 (verdict BLOCKED; 9 findings, all accepted and fixed) |
| `c489ccd` | Codex verification R5 (verdict BLOCKED on one HIGH; 6 findings, fixed or documented) |
| next commit | Codex verification R6 (verdict READY_WITH_DOCUMENTED_LIMITATIONS; 3 non-blocking items fixed) |

Bugs found by the tests (not by review):
1. Stage I historical rows were written into the head that FedAvg then replaced, so steward aggregation had no effect.
   Fixed by reading the head after `super().aggregate_parameters()` (test 39).
2. Cosines were computed in float32. Now fp64 (test 14).

## Tests

`CUDA_VISIBLE_DEVICES="" python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2.py` → **85 passed** (with `test_no_secrets.py` and `test_feddms_online_imports.py`) (~45 s,
CPU). Mapping to formula IDs: `FedDMS_V2_MATH_CODE_TRACEABILITY.md`.

Other suites: `test_no_secrets.py` and `test_feddms_online_imports.py` pass. Five tests in `test_feddms_launcher.py`
fail with `FileNotFoundError: configs/feddms_v1/a01_dir05_diag.yaml`; the cause is commit `a9eda65` (removal of
`configs/feddms_v1/`), not this branch. `test_baseline_pinning.py` ran longer than 10 minutes and was stopped, so it
is unverified here.

## Dry runs

All six suites resolve and validate at M = 50, seed 0: replay gate 4, memory factorial 7, reconstruction factorial 7
(4 new), screen 15, projection ablation 2, ablations 8. The 15-cell screen validates on IID, Dir 0.5 and Dir 0.1. Each check runs `main.py`'s protocol and switch validation, `check_v2`, the
inherited-settings check and the uniform-capacity check. Aliases deduplicate to their target's run key.

## Design decisions to know before reading results

1. **Empty and tiny shards (Dir 0.1).** A current batch of size < 2 is skipped whatever the replay source (BatchNorm,
   and matched participation across gate cells). A client with no successful optimizer step is excluded from Stage I.
   Shards with 2–63 rows still train: the v2 loader does not drop the last batch, matching the GenReplay loader.
2. **Reconstruction cohort** = every selected client with a finite upload, including memory-only clients. A failed
   reconstruction (client error, non-finite value, any descent violation) keeps the Stage I head and logs `failed`;
   the launcher then marks the run FAILED for screening.
3. **Replay gate.** All four cells use seen-class CE and true FedAvg. G00 and G10 turn off the generator's server
   classifier consolidation so that the cells are matched; they are therefore not bit-identical to the A01 runs.
4. **Global margin-QP and KL barrier** are offline tools, not used in training (`mechanisms.global_margin_qp: false`).
5. **Communication numbers** are simulator payloads (fp64 as computed and exchanged in process), not an optimized
   wire format.
6. **Settings are untuned.** M = 50, f = 0.5, q = 2, λ_I = 1, μ = 0.01, J_rec = 10, ρ_r = 0.1 are provisional.

## Open items

- Literature check before any novelty claim (`FedDMS_V2_NOVELTY_AND_LIMITATIONS.md`).
- External baselines are not yet configured for a matched-memory table (`FedDMS_V2_BASELINE_REGISTRY.md`).
- The v1 launcher remains broken by the removal of `configs/feddms_v1/` (not repaired, to leave v1 untouched).
