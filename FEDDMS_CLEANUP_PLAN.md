# FedDMS Phase 2: FedRUA removal plan

Precondition: CHECKPOINT 1a passed (`FEDDMS_CHECKPOINT1a_PARITY.md`). Everything removed here stays reproducible from the tag `fedrua-final-d852c18`.

## Already removed before this work
Jackson's commit `6c99842` ("clean the code") removed the FedRUA configs (`configs/fedrua_*`, `iclr2027_*`, `rebuttal_*`, `journal_*`, `legacy_code.yaml`, `schema.yaml`), the launch scripts, the whole `tests/` directory (including the FedRUA tests and `_paper_v1_loop_reference.py`), `hparams/` and the historical run outputs. Commit `7dd10c7` had already removed `Submissions/` and `rebuttal/iclr2027`. Nothing is left to do for those.

## Files to delete (importers from `grep -rn`)

| File / package | Importers outside FedRUA itself | Action |
|---|---|---|
| `flcore/servers/server_ourv2.py` | `main.py` (import + `Ours_v2` branch + W&B run-name branch). `flcore/common/generators.py` mentions it in a docstring only | delete; edit `main.py` |
| `flcore/clients/client_ourv2.py` | `server_ourv2.py` | delete |
| `flcore/servers/fedrua_paper_v1.py` | `server_ourv2.py` | delete |
| `flcore/servers/ours.py`, `flcore/clients/ours.py` (pre-v2 method; its registration was already commented out in `main.py`) | `main.py` (import only) | delete; edit `main.py` |
| `flcore/reliability/` | `serverbase.py` (config defaults, singleton owners), `server_ourv2.py`, `boundary/generator_diagnostics.py`, `hetero/aggregator.py` | delete; edit `serverbase.py` |
| `flcore/boundary/` | `serverbase.py` (config defaults), `server_ourv2.py` | delete; edit `serverbase.py` |
| `flcore/experts/` | `server_ourv2.py` | delete |
| `flcore/robustness/` | `serverbase.py` (config defaults), `server_ourv2.py` | delete; edit `serverbase.py` |
| `flcore/hetero/aggregator.py` (distillation aggregation for heterogeneous FedRUA runs) | `server_ourv2.py` | delete. `hetero/model_factory.py` and `hetero/metrics.py` stay, because `serverbase` uses them for `model_heterogeneity` (default off) |

## Shared-code edits (behind the baseline pins)
- **`serverbase.py`:** drop the reliability / singleton / boundary / robustness config resolution and the code that uses it: the `_resolved_config` extras, the `_build_metrics_summary` reliability / singleton / boundary / robustness sections, `_singleton_accuracy_split` and its `eval_task` hook (`record_singleton_accuracy_split`). Scheduler, async and heterogeneity code stays. It matches none of the FedRUA patterns, it's generic, and other code paths use it.
- **`flcore/tracking`:** the default W&B project `FEDRUA-Journal` becomes `feddms-ijcai2027`. The config allow-list loses `reliability_mode`, `boundary_mode`, `robustness_mode` and gains the FedDMS switches.
- **`main.py`:** remove the `Ours` / `OursV2` imports, the `Ours_v2` branch and its W&B name branch.
- **The framework's own wording:** `replay_mode: oursv2_compat` becomes `legacy_floor`. Docstrings that name the old method point to the README History note instead. The live parity test is replaced by the recorded-digest test (`tests/fixtures/parity_c0_digests.json`), which keeps checking `legacy_floor` + `compat_visualization_draw` against the recorded OursV2 trajectory.

## Guards
1. `tests/test_baseline_pinning.py`: 17 retained baselines run through `main.run` on the synthetic world. Pins were recorded **before** any edit (`tests/fixtures/baseline_pins.json`) and are compared after. Baselines that already fail on this world are pinned as their error type:
   - AFFCL (`PreciseFCL`): RuntimeError;
   - Coplay: AttributeError;
   - FedCIL: RuntimeError;
   - FedWeIT: UnboundLocalError;
   - MFCL: TypeError, after its hard-coded 100 generator epochs (about 20 minutes on CPU; this pin is opt-in with `FEDDMS_SLOW=1`).

   These are pre-existing failures in the tiny harness. They are audited in the baseline programme, not here.
2. `tests/test_feddms_parity.py::test_a01_compat_matches_recorded_c0_digests`: A01 is unchanged.
3. The verification grep from the prompt.
