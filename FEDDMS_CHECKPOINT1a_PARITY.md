# CHECKPOINT 1a: clean baseline parity (FedRUA still present)

Branch `feddms/main`; base tag `fedrua-final-d852c18` (= d852c18). Environment `feddms` (torch 2.6.0+cu124, Python 3.12, see `envs/ENVIRONMENT.md`). All tests run on CPU (`CUDA_VISIBLE_DEVICES=""`).

## Gates

| Gate | Result |
|---|---|
| Parity: A01 (`replay_mode: oursv2_compat`, `compat_visualization_draw: true`) vs unmodified OursV2 under C0 | **PASS, bit-exact** at all 12 checkpoints (8 rounds + 4 boundaries) of a K = 2, T = 4, R = 2 run |
| FedDMS-off equivalence: `FedDMSServer` with every switch off vs A01 (matched replay), global eval + snapshot dumps on | **PASS, bit-exact** |
| Old suite | **Not applicable.** Jackson's commit `6c99842 "clean the code"` removed `tests/` (and `scripts/`, `configs/`, `outputs/`) before this work started, so the 170-test suite no longer exists on the branch. It is still in the tag. |
| New tests | **35 passed** (`python -B -m pytest -q -p no:cacheprovider tests`) |

### What parity covers
After every ordinary round (`Server.eval`) and after every boundary (`Server.eval_task`), the test compares digests of: the global model (parameters and buffers), every client model, every client's Adam state, the generator and its Adam state, the Python / NumPy / Torch RNG states, and the client-based accuracy matrix. A01 runs with its RNG-isolated global evaluation and with snapshot dumps (4 boundaries pre/post + 3 round points) switched on, so the same test shows that evaluation and dumping leave training untouched.

**The test can fail.** Two mutations were checked by hand:
- `compat_visualization_draw: false` diverges at boundary 0 in `rng.torch`;
- `replay_mode: matched` diverges in task 1, round 2, in the client and global models.

### Documented differences between A01-compat and OursV2-C0 (none affects parity)
1. **The historical visualization draw.** At each boundary OursV2 called `visualize_synthetic_data`, which draws `torch.randn(len(seen), nz)` from the global RNG to save a debug PNG. That draw belongs to no training mechanism, but it shifts every later random number. A01 replays it only under `compat_visualization_draw: true`. New runs leave it off.
2. **The Critic.** OursV2 builds a WGAN critic that the C0 path never uses. Its initialisation draws RNG, but `Client.__init__` calls `torch.manual_seed(seed)` for every client right afterwards, so dropping it changes nothing. A01 has no critic.
3. **Removed C0 dead weight.** These were dropped and change nothing: teacher BN passes and gate statistics in the classifier stage (`always_closed` means they never touch the loss), the per-sample BN distances and reliability weights (all ones under `uniform_all`), the update-deviation factors, the expert cache (`current_only` returns the uploads as-is), the robustness scenario, the task scheduler (synchronous), and the per-round deep copies of non-final uploads (A01 copies uploads only when they are needed: at the last round of a task and at snapshot rounds).
4. **Replay rule.** `oursv2_compat` keeps the historical floor rule and set-iteration order. `matched` (all new runs) splits the total synthetic budget `floor(n_real · synth/real)` over the missing classes in sorted order by largest remainder, using a private seeded latent stream. With 1:1, matched replay uses the whole budget, while the floor rule dropped up to `m − 1` images.

The OursV2 reference is also recorded in `tests/fixtures/parity_c0_digests.json`. `test_a01_compat_matches_recorded_c0_digests` keeps checking A01-compat against it after OursV2 is deleted. The digests depend on CPU numerics, so they are tied to this environment (torch 2.6.0 CPU).

## New components
- `system/flcore/common/`:
  - `generators.py`: copied verbatim from `server_ourv2.py`;
  - `generator_training.py`: standard objective CE + KL(teacher‖global) + λ_BN·BN-stat, uniform over eligible teachers;
  - `consolidation.py`: fixed synthetic set, BN eval, per-boundary SGD, optional C1 KD;
  - `replay.py`: compat and matched modes;
  - `global_eval.py`: union of test shards per task slot, count asserted, RNG/BN-invariant, writes `global_eval.jsonl`, `global_acc_matrix_{pre,post}.csv` and `global_summary.json`;
  - `snapshots.py`: atomic dumps, `meta.json`, `rng.pt`, `MANIFEST.jsonl`;
  - `rng.py`;
  - `protocol.py`: startup checks plus run hashes.
- `system/flcore/servers/server_genreplay.py` (B01 / A01 / B03) and `clients/client_genreplay.py`.
- `system/flcore/servers/server_feddms.py`: switch skeleton. Every switch off is exactly A01. Any active mechanism raises `NotImplementedError` until Phase 6.
- `main.py`: `algorithm: GenReplay`, `protocol_dir` → class order and partition paths, `data_dir`, protocol validation and run hashes for FedDMS algorithms.
- `utils/data_utils.py`: `set_cifar100_data_dir` (default unchanged) and a lazy `wilds` import.
- Scripts: `feddms_verify_calibration.py`, `feddms_run_matrix.py`, `feddms_stats.py`, `feddms_profile_npy_dataset.py`, `check_no_secrets.sh` (pre-commit).

## Tests (35)
- **Parity (2):** live comparison with OursV2; the recorded-digest version.
- **Methods (9):**
  - B01 never calls generator or consolidation code;
  - B03 with λ_KD = 0 equals A01;
  - B03 with λ_KD = 1 changes consolidation, and its targets are distributions with no fallback;
  - FedDMS with every switch off equals A01;
  - W&B `disabled` and `offline` leave training bit-identical;
  - global eval equals the summed client eval right after a send;
  - global eval leaves the RNG, BN buffers and train/eval mode unchanged;
  - global eval rejects a wrong test count.
- **Common (17):**
  - replay budgets;
  - calibration rows (≥ n_train) never loaded, for IID and Dirichlet protocols, using pixel-encoded synthetic data;
  - every training row loaded exactly once, and every test row;
  - protocol checks accept a good config and reject each of: wrong K, wrong T, n_train ≠ required, a wrong or missing hash pin, legacy data mode, `params_only` BN, partial participation, nz mismatch, a missing method switch, client-specific order;
  - `isolated_rng`, `preserved_module_mode`, snapshot round trip with sha256 tamper detection.
- **Stats (4):** sign-flip (3 seeds gives minimum p = 2/8), Holm, paired CI.
- **Secrets (1):** no key-shaped strings in tracked files.

## Deviations and open items
- The smoke protocol is K = 2, **T = 4** (cpt 25). T = 3 is impossible because 100 % 3 ≠ 0.
- The old suite is gone (see above). Its baseline-specific tests (scheduler, hetero, metrics, …) are in the tag only.
- The Codex plugin could not run: the system Node is v12.22.9, and the plugin needs ≥ 14. There was no independent Codex review of this diff. The mutation-checked parity test is the evidence.
- The real-data smoke run belongs to Phase 3.
