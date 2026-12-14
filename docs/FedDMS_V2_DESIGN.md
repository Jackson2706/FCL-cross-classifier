# FedDMS v2: design

FedDMS v2 is Federated Distributed Memory Stewardship. The working title is *Learning Together, Remembering Differently: Distributed Historical Retention for FCIL*.

**Research question.** At identical per-client memory budgets, does a federation retain more when clients hold *complementary* historical class responsibilities than when every client remembers every class?

**Setting change from v1.** Synthetic memory is replaced by real training exemplars kept on their originating clients. The setting moves from exemplar-free FCIL to **decentralised exemplar-based FCIL**.

The reasons, from the Phase 1 forensics (`docs/FedDMS_DIAGNOSTIC_RESULTS_TEMPLATE.md` on `feddms/diagnostics`):
- synthetic replay is already "solved" (≈100 % synthetic accuracy) while real old-class accuracy collapses in the first local round;
- synthetic features have 2–14 % of the real variance;
- synthetic-probe projection constraints are inactive.

Mathematics: `FedDMS_V2_MATHEMATICAL_FORMULATION.md`.

## Components and where they live

| Component | File | Notes |
|---|---|---|
| Private memory, eviction, replay draws, accounting, serialization | `system/flcore/feddms_v2/memory.py` | seeded random within-class selection (herding: not implemented, raises) |
| U / R / O assignment, LEX-DPCR two-phase solver | `system/flcore/feddms_v2/assignment.py` | exact MILP (HiGHS), heuristic, brute-force reference |
| Restricted Dual-QP, KL barrier, exact-KL reference | `system/flcore/feddms_v2/projection.py` | CPU fp64; statuses FEASIBLE / INFEASIBLE_WITHIN_R / NUMERICALLY_INFEASIBLE / UNKNOWN |
| Loss terms, masking, strict row freezer, cosine head, WA | `system/flcore/feddms_v2/losses.py` | cosine head and WA are off in every prepared cell except V2-B02/B03 (WA) |
| T1 steward-gated rows | `system/flcore/feddms_v2/aggregation.py` | T0 = existing FedAvg |
| Evaluation and gradient diagnostics | `system/flcore/feddms_v2/diagnostics.py` | deep copies, isolated RNG, buffer checks |
| Client | `system/flcore/clients/client_feddms_v2.py` | `clientFedDMSv2(clientGenReplay)` |
| Server | `system/flcore/servers/server_feddms_v2.py` | `FedDMSv2Server(GenReplayServer)`, registered as `FedDMSv2` in `system/main.py` |
| Launcher | `scripts/feddms_v2_launch.py`, `run.sh` | reuses `feddms_launch.launch` (one new `resolver` argument) |
| Configs | `configs/feddms_v2/{base,methods}.yaml` | applied on top of the verified A01 config |

## Inheritance decision

The v2 classes subclass the **GenReplay** framework. That is the clean common infrastructure behind B01/A01/B03: round loop, global evaluator, communication accounting, run summary and manifest. They do **not** subclass FedRUA (removed, preserved at tag `fedrua-final-d852c18`) or FedDMS v1 (`server_feddms.py`).

The client inherits only the loader and generator plumbing, needed for the synthetic controls. The local step, data guard, replay, KD, masking, freezing and projection are its own code.

## One class for every cell

E00–E11, V2-A*, V2-B* and the ablations all run `FedDMSv2Server`. They differ only in the `v2_*` switches (`configs/feddms_v2/methods.yaml`), so controls and the method share the same loop, evaluation, aggregation and logging. `check_v2` rejects inconsistent combinations, for example:
- T1, masking or projection without real replay;
- generator replay without the synthetic source;
- projection with a cosine head.

## Synthetic controls (E00/E10 only)

The generator is the existing A01 generator, trained at each boundary by the existing objective. For E00/E10:
- server classifier consolidation is **off** (`v2_consolidation: false`), so the four Stage 0 cells differ only in replay source and KD;
- the generator is built and trained under `isolated_rng`, so the clients consume the same global RNG stream as in E01/E11 (same task-0 trajectory);
- replay count and plan are the same `replay_plan` (1:1, largest remainder over historical classes).

No v2 method depends on a generator.

## Data flow per task

```
receipt ─► [P3 projection, B01/B03] ─► local training (current + replay from private memory) ─► upload
   ▲                                                                                                │
   └──── send ◄── T0/T1 aggregation ◄── accepted set (drop / time / finite filters) ◄──────────────┘
boundary t: offer D_k^t ─► availability n_k ─► [O: client cost summaries, O(C²) scalars] ─► Phase I/II ─► apply (evict)
```

What crosses the network:
- model parameters (as in FedAvg);
- under O, per-boundary scalar cost summaries;
- per-round per-class diagnostic counts (simulation logging, not a protocol message).

Never transmitted: raw images, individual features, per-example gradients.

Snapshots (`_dump_extra`) record memory counts only.

## Deliberate defaults and their rationale

- **Masking on in Stage 1.** Identical in all six cells. A no-op under U, where nothing is absent.
- **Strict freezing off.** It is an ablation (V2-M2).
- **KD class set = all historical classes.** Restricting it to retained classes makes KD vanish when a client keeps one class, which happens at boundary 0 for f = 0.5 (formulation §4).
- **Projection at receipt, every round from task 1.** γ = 1.0 is fixed a priori and not tuned.
- **O summaries use the post-aggregation global model of the boundary**, 10 candidate exemplars per class.
- **Memory is not updated at the final boundary**: no later task replays it.
- **`V2-B00` is an alias of the Stage 2 base run key.** The same config is never run twice.

## Not implemented (explicit)

- Herding exemplar selection (raises `NotImplementedError`).
- Linearised-KL projection.
- Exact-KL projection inside training (reference solver only).
- Current-data KD.
- A global correction algorithm after aggregation (diagnostic verification only).
- Server-side checkpoint resume of a partially trained run: the launcher restarts failed runs from the start (`--resume`).
