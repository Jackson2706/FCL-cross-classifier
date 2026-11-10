# PLAN — deduplicated matrix, priorities, measured costs, budget

## Effective limits (first session)
- Wall-clock cap: 24 h from 2026-11-07T03:33Z; 30 min shutdown reserve, so launches stop by 2026-11-08T02:30Z (any job
  that cannot finish by ~03:00Z is not started).
- GPU-hour cap: 24 (one RTX 2080 Ti). The hourly price was not supplied, so monetary cost is **unknown**.
- Concurrency: up to 3 training jobs on the one GPU. Peak VRAM measured at 5.5 GB per job (component profile), out of 22.5 GB.
  Occupancy accounting = GPU wall-clock hours while ≥1 job runs.
- Disk: 32 GB overlay, ~25 GB free; each run writes <0.2 GB (final checkpoint ≈ 90 MB).

## Measured costs (component profile, fedrua_corrected_v1, warm, 1 job)
| Phase | Measured | Per run |
|---|---|---|
| Local train, 1 client, task 0 (500 real × 5 ep), 6 loader workers | 1.87 s | ≈ 28 min for 25 rounds × 20 clients (replay doubles samples after stage 0) |
| Per-round eval / boundary eval_task | 8.1 s / 5.3 s | ≈ 4 min |
| Generator step (vectorized), boundary 0 and final eligibility | 0.57 s | g_steps 500 ⇒ ≈ 24 min |
| Classifier pre-pass (b0 … final) / replay epoch | 10–36 s / ≈ 11 s | 10 epochs ⇒ ≈ 11 min |
| **Total (estimate)** | | **≈ 65–70 min alone**; to be re-measured under 3-way concurrency |

The manuscript's 50 replay epochs and the released 2,000 generator steps would cost about 3 h per run, about 7 runs in
the remaining budget. The frozen reference therefore uses `g_steps: 500` and `paper_classifier_epochs: 10`. These are
newly specified budgets, chosen on cost alone before any outcome was seen (CONFIGS.md).

## Matrix (configs/iclr2027_core.yaml, strict keys, seeds [0..4] declared)
| Priority | Family | Variants | Reviewer refs | Runs (target) |
|---|---|---|---|---|
| P1 | CORE_IID | full_reference, uniform_all_reliability, uniform_multi_only, singleton_neutral, gate_always_open, gate_always_closed, random_predictive_teachers | qjzy W5; jUJM W1/Q2; xHuE W2/W3 | 35 |
| P1 | CORE_DIR01 (Dirichlet α=0.1) | same 7 | + qjzy W4 | 35 |
| P2 | ATTRIB_IID | local_replay_off, server_replay_off, both_replay_off (reference reused from CORE_IID) | xHuE W4 | 15 |
| P3 | P3_IID | mean_weight_matched, admission_matched_random_gate, gated_extra_clean | xHuE W2/W3 | 15 |
Under IID with client-specific orders, singletons arise only when a task group is the first group of exactly one
client: measured 0 at every boundary for seed 0, and 20 classes at boundary 0 (0 afterwards) for seed 1. On CORE_IID,
`singleton_neutral` and `uniform_multi_only` therefore differ from their counterparts only through that boundary-0
branch, and are bit-identical to them when it is empty (seed 0, executed). CORE_DIR01 is where they can act
substantially (27 singleton classes at boundary 0 in the pilot).

## Launch queue (seed-major, paired cells interleaved)
Two workers (three exceeded GPU memory at ≈8 GB per process; RUN_LOG 04:44–04:57). Each runs
`run_rebuttal_experiments.py --only CORE_IID --only CORE_DIR01 --seeds <s>`, so one seed's 14 cells finish together:
w1 → seed 0, then 3; w2 → seed 1, then 4. Measured ≈ 90 min per run with 2 concurrent jobs, so seeds 0–1 (28 runs)
finish around 2026-11-08T01:45Z. Seed 2, ATTRIB_IID and P3_IID are not yet scheduled; they stay queued for a later
session (resume commands in HANDOFF.md).

## Blocked (dependencies)
| Family | Blocker |
|---|---|
| ImageNet-1K 64×64 paired (P1) | dataset absent; ~150 GB raw cannot fit the 32 GB quota; no download licence configured |
| Verified DGR-FCL / CAN / TARGET / FedCIL baselines (P2 non-IID, horizons, backbones) | official sources not pinned/mapped; the local DGR adapter is a conditional-CNN replay and carries the same stale-optimizer defect |
| 10/20-task horizons, MobileNetV2/pretrained backbones | need the verified baselines; FedRUA-only cells are possible but the comparison is not |
| Communication table for FedCIL/TARGET | adapter identity unverified; FedRUA logical payload derivable from recorded events |
