# CHECKPOINT 1b: FedRUA removal

**Status: PASS.** Plan: `FEDDMS_CLEANUP_PLAN.md`. Everything removed stays at tag `fedrua-final-d852c18`.

## Removed
- **Servers and clients:** `server_ourv2.py`, `client_ourv2.py`, `fedrua_paper_v1.py`, `servers/ours.py`, `clients/ours.py`.
- **Packages:** `flcore/reliability/`, `flcore/boundary/`, `flcore/experts/`, `flcore/robustness/`, `flcore/hetero/aggregator.py`.
- **`main.py`:** the `Ours` / `OursV2` imports, the `Ours_v2` branch, its W&B run-name branch, and four OursV2-only CLI flags (`--simulate_bad_clients`, `--use_filter`, `--filter_threshold`, `--replay_ratio`). DGR and Coplay read `dgr_replay_ratio`, not `--replay_ratio`.
- **`serverbase.py`** (−133 lines): reliability / singleton / boundary / robustness config resolution, their summary sections, `_singleton_accuracy_split` and its `eval_task` hook. The generic task-boundary W&B metrics stay.
- **Tracking:**
  - the default project is now `feddms-ijcai2027`;
  - the reliability / robustness / boundary-attack forwarders are gone;
  - the allow-list gains the FedDMS switches, protocol hashes and run hashes. `git_commit`, `config_sha256` and the other run hashes are flattened onto `args` so W&B carries them.
- **Framework wording:**
  - `replay_mode: oursv2_compat` → `legacy_floor`;
  - docstrings point to the README History note;
  - the live OursV2 parity test was replaced by the recorded-digest test plus a negative control (`test_legacy_switches_are_needed`);
  - `c0_args` was removed.
- **README:** rewritten for FedDMS, with a History section naming the tag.

## Verification
| Check | Result |
|---|---|
| `grep -rniE "fedrua\|ours_?v2\|OursV2\|paper_v1\|singleton_reliab\|reliability_mode\|gate_control" system scripts configs tests README*` (excluding the restored baseline hparams fixtures) | one hit, the README History note (required) |
| Import of all 96 `system/flcore/**/*.py` modules | 96/96 |
| Baseline pins (`FEDDMS_SLOW=1`, all 17 including MFCL), compared with the pre-refactor recording | 17/17 identical |
| Recorded C0 parity (A01 + legacy switches) | bit-exact |
| Online path imports no cvxpy / clarabel / osqp (`tests/test_feddms_online_imports.py`, new) | pass |
| Full suite | 53 passed (the full run reported 52 + 1 failure; the failure, below, was re-run alone after the fix and passes) |

The one failure was in `test_no_secrets`, and it was a false positive. Its pattern for an API-key environment assignment matched the grep pattern inside `scripts/check_no_secrets.sh`. The test now exempts both scanner files, as it already exempted itself. No key is present anywhere.

## Kept on purpose
The scheduler, async, heterogeneity (`hetero/model_factory.py`, `hetero/metrics.py`) and metrics code is generic and used by retained baselines; none of it matches the FedRUA patterns.
