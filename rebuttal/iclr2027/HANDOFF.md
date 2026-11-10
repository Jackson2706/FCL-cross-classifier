# HANDOFF — current state for a new Claude or Codex session

Read this, then verify live state (`ps aux | grep run_rebuttal_experiments`, `nvidia-smi`, the runner lock
`Source/outputs/iclr2027_runs/.runner.lock`) **before** acting. Never relaunch a run whose status.json says
`running` without first confirming that its PID is dead.

## Identity and roots
- Coordinator: Claude Code lead (this host). Codex peer: **blocked** (no shell under its sandbox here; see RUNNING.md).
- Project root `/workspace/FCL-cross-classifier`; shared root `rebuttal/iclr2027/` (REBUTTAL_SHARED_ROOT).
- Base commit `b9f92e8` + uncommitted working-tree changes (nothing committed or pushed). Each launch executes an
  immutable read-only snapshot under `/workspace/snapshots/<UTC>/Source`; `LATEST` names the current one. Each run
  records the snapshot path, a sha256 of `system/`, and `dirty.patch`.
- Review: `Submissions/ICLR'27/Review_ICRL2027.md`. LaTeX: `Submissions/ICLR'27/main.tex` + `Sections/`.
- Data: `/workspace/fedrua_data` (CIFAR-100 class files, protocols). Not a persistent volume; copy off-box.

## Accepted checks (self-run; no peer acceptance possible)
- P0 optimizer defect: executed reproduction + regression tests (`tests/test_classifier_optimizer_binding.py`).
- Section 8 fixtures 1–4, 6–8 (`tests/test_fedrua_paper_v1.py`); suite 165 passed.
- End-to-end pilot (aggregation → generator → nonzero classifier replay → broadcast → eval): COMPLETED.

## State at 2026-11-08T02:40Z
No live jobs. 28/100 scientific runs completed (CORE_IID, CORE_DIR01 × 7 variants × seeds 0–1), 0 failed.
Report: `cd Source && python -B scripts/report_iclr2027.py --runs-root outputs/iclr2027_runs/w1 --runs-root outputs/iclr2027_runs/w2 --out ../rebuttal/iclr2027/generated`.
Next: run the resume queue below, then the Humanizer pass and a peer fact check of RESULTS/REVIEWER_EVIDENCE (Codex still blocked here).

## Known limits
- Resume restarts an interrupted run from round 0. Only final checkpoints are written; no stage-boundary resume yet.
- ImageNet-1K, verified DGR-FCL/CAN/TARGET/FedCIL adapters: blocked (see PLAN.md).

## Resume queue (as of 2026-11-07T20:40Z)
Pending after the seed-0/1 jobs: CORE_IID + CORE_DIR01 seeds 2, 3, 4 (42 runs); ATTRIB_IID seeds 0–4 (15); P3_IID seeds 0–4 (15).
Resume with two workers (≈90 min per run each; ≈8 GB peak per process, so do not run 3):
```bash
cd /workspace/FCL-cross-classifier/Source
SNAP=/workspace/snapshots/20261107T044636; export MATRIX=${SNAP}_frozen/iclr2027_core.yaml
setsid nohup scripts/iclr2027_queue.sh w1 $SNAP/Source "CORE_IID,CORE_DIR01:2;CORE_IID,CORE_DIR01:4;ATTRIB_IID:0,1,2,3,4" >/dev/null 2>&1 < /dev/null &
setsid nohup scripts/iclr2027_queue.sh w2 $SNAP/Source "CORE_IID,CORE_DIR01:3;P3_IID:0,1,2,3,4" >/dev/null 2>&1 < /dev/null &
```
`--resume` skips completed runs; using the same snapshot keeps every run on code tree sha recorded in the manifests.


## State at 2026-11-10T23:00Z
All 100 matrix runs complete (0 failed). No live jobs; GPU logger stopped. Next: Humanizer pass + independent fact check of RESULTS.md/REVIEWER_EVIDENCE.md (Codex still blocked on this host); revise manuscript claims; blocked families (ImageNet, verified baselines) need data/source decisions from the authors.
