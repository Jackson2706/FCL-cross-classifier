<!-- Verbatim copy of the FedDMS master implementation prompt as pasted into the implementation
session on 2026-12-12. Preserved as the only available record of the agreed design; the original
review rounds (FedDMS_claude_review_r1/r2/r3.md) were never provided to this session. -->

# FedDMS master implementation prompt (for a local Claude Code session)

This prompt replaces `FedDMS_stage1_2_local_prompt.md`. It covers the full FedDMS scope plus two amendments from Jackson (12 Dec 2026): the *Mandatory Clean Implementation Amendment* and the *Mandatory Baseline Implementation Specification* (12 main baselines, 8 internal controls, the 2×2 factorial; section "Baseline programme" below). Paste everything below the dividing line into Claude Code, started at the root of your clone of `https://github.com/Jackson2706/FCL-cross-classifier.git`. Put these files next to the clone first:

- `environment.yml`: the fresh Miniconda env `feddms` (see the Environment section).

- `FedDMS_claude_review_r1.md`, `FedDMS_claude_review_r2.md`, `FedDMS_claude_review_r3.md`: the agreed design. Round 3 wins where they differ. The amendment wins over all three on FedRUA/OursV2.
- `FedDMS_helpers_draft.patch` (optional, untested, against `d852c18`, sha256 `8de4a7c0fff26426ed0ab0b4a8167a00a4f7430cdf1128f6c6404d63b796c365`). It contains `flcore/feddms/rng.py` (RNG isolation) and `flcore/feddms/protocol.py` (protocol checks). The earlier `FedDMS_stage1_draft.patch` is **superseded**: its OursV2 hook is no longer wanted.

---

## ⚠️ Risks in the amendment, flagged for Jackson before you run this

The prompt below already takes the safe option on each of these. Read them, and change the prompt if you disagree.

1. **Deleting FedRUA before the clean baseline is validated (highest risk).** If OursV2 is removed first, nothing remains to check the new baseline against, and a silent bug in replay, generator training or evaluation would contaminate every FedDMS result. **This prompt's order:** build the clean baseline B1 by *extracting* the C0 code path, prove B1 matches OursV2-C0 bit-exactly on CPU (or document every intended difference), and **only then** remove FedRUA. Before anything else, the starting commit gets a tag so nothing is lost.
2. **Lost reproducibility of the ICLR 2027 rebuttal results.** Those numbers come from OursV2. They stay reproducible from the tag `fedrua-final-d852c18`. Run records under `Source/outputs/iclr2027*` and `rebuttal/` are historical records and are **not deleted**. They are only excluded from active docs.
3. **Hidden coupling in shared code.** `serverbase.py`, `clientbase.py`, the scheduler and the tracking code carry FedRUA-era config (reliability, singleton, boundary, robustness, async, heterogeneity). Other baselines in `main.py` use the same base classes. Deleting or refactoring them can quietly change the independent baselines. **Rule:** refactor the base classes only behind tests that pin the baselines' behaviour (a short CPU run per retained baseline, checked by hash before and after).
4. **CVXPY and Clarabel installs.** Round 3 required separate approval for these. Jackson's "implement all" plus this amendment is taken as that approval. They go in `requirements-diagnostic.txt` only, are used offline only, and the method's online path must not import them.
5. **"Proceed autonomously through all stages" vs. the scientific gates.** The agreed design requires the Stage 3 analysis plan to be **pre-registered before the snapshots are opened**, and makes Stage 4 a go/no-go point. The baseline spec asks for initial FedDMS comparisons and 3-seed exploratory runs "where justified", but **not** for every multi-seed run before screening. **This prompt:** the session implements all code and tests. It runs Stage 2 and Stage 3 with the pre-registration committed first, then writes the Stage 4 evidence package. It continues to seed-0 FedDMS comparisons, and then 3-seed exploratory runs, **only if** the pre-registered Stage 3 criteria pass. Otherwise it stops and reports. Confirmatory 8–10-seed campaigns are queued, never launched, without Jackson's go-ahead.
6. **"Complete FedDMS" was never precisely defined.** In the reviews, conflict-aware stewardship only "earns implementation" if A2-R beats A2-U and A1. This prompt fixes a definition (method list below) so the code can be written now. Whether it becomes the paper's headline still depends on the Stage 4 criteria.
7. **Results stop being comparable to anything earlier.** B1 is a new baseline, and the clients now train on 450 images per class (calibration holdout). No number from earlier runs can be pooled with the new ones. Every report must say so.
8. **Compute.** Stage 6 means 10 methods × 3 protocols × 8–10 seeds × several datasets on ResNet-18. That is many GPU-days. The prompt produces exact matrices and cost estimates, but does not launch them.
9. **Literature novelty audit.** This must be a full-text read of FeDMRA, CAN, ReSCENE, PRO/PRO-MAX, MAS, FedAGC, GEM/A-GEM and CCVR. A coding session can draft notes, but this is a research judgement for Jackson and the reviewers. It is not an implementation gate.
10. **Factorial labelling conflict in the baseline spec.** The spec's factorial table names A05 (*uniform* personalized projection, which has no assignment) as "projection only". The same spec also requires all four factorial cells to use the **same assignment policy and projection obligations**. Those two requirements conflict. **This prompt** follows the stricter requirement. The factorial is F00 = B03, F01 = conflict-aware projection with uniform replay (same as A08), F10 = partitioned replay from the same conflict-aware assignment with ordinary sync (A06), and F11 = FedDMS. A05 stays as a separate control. Change this if you meant otherwise.
11. **External baselines need real literature access.** Verifying the identities of CAN, FeDMRA, ReSCENE, PRO/PRO-MAX and LANDER, reading their papers and finding official code all need web access and judgement. The local session must not invent algorithm details. Where a paper or repository can't be read, the method is marked BLOCKED, never "implemented". The recent identities in the shortlist have not been verified by anyone yet.
12. **Hardware.** You reported an RTX 3090 (24 GB VRAM) and 32 GB RAM. The prompt plans for that but makes the session verify it first, because an RTX 3070 has only 8 GB. 32 GB RAM is tight for 20 clients plus snapshots plus DataLoader workers, so the prompt keeps idle models on CPU, caps workers and runs one job at a time. At an illustrative 4 h per run, the full 336-run grid is about 56 GPU-days on one card. Measured runtimes replace that estimate after Stage 2.
13. **The ImageNet file you linked.** I couldn't download it here: this sandbox's network blocks Google Drive downloads. Its Drive metadata shows `classes.zip`, **9,074,590,784 bytes**, created 26 Oct 2026, **owned by a third-party account (`januarymark96`)** and shared as "anyone with the link". No checksum or provenance is published. Concerns:
    - (a) The ImageNet terms of access forbid redistribution. Using someone else's preprocessed copy is a licensing and provenance risk for a paper. Check that you hold ImageNet access rights, and prefer regenerating from the official ILSVRC2012 tarballs.
    - (b) I couldn't open the zip, so the class count, image size and splits are **inferred, not verified**. The size fits about 1000 classes × about 740 images × 32×32×3 float32 per-class `.npy` files, which is the layout the repo's `read_client_data_FCL_imagenet1k` expects: train = rows [0, 600), test = rows [600, end).
    - (c) The repo's ImageNet loader has no partitioned or normalized protocol mode. Every client gets the full class file. It also hard-codes 100 test labels per class, which crashes or mislabels if the file holds the 50 ILSVRC val images. A protocol-aware loader is needed.
    - (d) 1000 classes is roughly 6–10× the CIFAR-100 compute per run, and needs about 9 GB of RAM if every class array is cached.
    
    The dataset section near the end has the safe download, inspect and placement steps.
14. **W&B key exposure.** A W&B API key was pasted into the project chat in plain text. It is not in this prompt. **Rotate it** at wandb.ai/authorize (User settings → API keys). Then give the new key to the machine only through `wandb login` or the `WANDB_API_KEY` environment variable.
15. **Plugins.** The prompt tells the session to use `codex-cc-plugin` and `ponytail` if they are installed. I didn't know what they do and made no assumptions about their commands.

---

---

## Role, authority and ground rules

You are implementing **FedDMS (Federated Distributed Memory Stewardship)** as a **standalone research framework** in this repository. Working title: *Learning Together, Remembering Differently: Distributed Historical Retention for Federated Class-Incremental Learning.*

Jackson, the owner, has authorized this scope. The research design (FedDMS Research Design v1.0, i.e. rounds 1–3 plus the amendment) is frozen. **Do not reopen the theory.** Report every failure, deviation and unresolved issue plainly.

**Plugins:** if the Claude Code plugins `codex-cc-plugin` and `ponytail` are installed, use them where they help, such as parallel work, independent review of diffs, or faster test runs. If they are missing, continue without them. No step depends on them.

**Hard rules**
1. Run `git tag fedrua-final-d852c18 d852c18`, then `git checkout -b feddms/main d852c18`. **Commit locally only and never push.** Never rewrite history, delete tags or remote branches, or touch `main`.
2. Never delete historical run records (`Source/outputs/iclr2027*`, `rebuttal/`, `Submissions/`). Exclude them from active docs instead.
3. Use fp64 for every numerical verification, and fp32 for storage and training. Never treat a solver status alone as evidence.
4. Never let calibration rows (450–499 of each class file) or test rows (500–599) influence training, probe generation, assignment, generator optimization or replay.
5. Never shrink the scientific protocol to fit the hardware. Without a suitable GPU, write a runbook instead.
6. Commit after every logical step with a clear message. After a failing test, fix the code and re-run only what failed. Run the full suite at each checkpoint.
7. At every **CHECKPOINT**, write the named report file, commit it, and print a short summary. Continue past a checkpoint only if its gates pass. **CHECKPOINT 4 is a hard stop.**

## Facts verified at `d852c18` (re-verify them)

- The existing suite (`cd Source && python -m pytest -q -p no:cacheprovider tests`) gave **170 passed** on CPU (torch 2.15, Python 3.13). Record your own count first.
- Class files `<c>.npy` have shape (600, 3, 32, 32): rows 0–499 are training images in dataset order, and rows 500–599 are the test images (`scripts/prepare_cifar100_classes.py`). In `partitioned_normalized` mode, the loader takes `pool = data[:500]` indexed by `train_assign[c] == client`, and the test pool is `data[500:600]`, split by `array_split` across K clients. So **`make_fcl_protocol.py --n-train 450` leaves rows 450–499 unallocated.** These rows form the calibration pool.
- The data dir is hard-coded as `/media/jackson/Data/FedGCC/dataset/cifar100-classes/` (symlink practice: `rebuttal/iclr2027/RUNNING.md`). In the new framework, make it a config key (`data_dir`) with that path as the default.
- `clientbase.load_test_data` uses `shuffle=True` (global torch RNG), and replay draws `torch.randn` on the training device. Any evaluation pass that is not isolated changes training (S1).
- Only `system/main.py` imports `server_ourv2`/`client_ourv2` outside the FedRUA tests and two profiling scripts. The generator classes (`AdvancedGenerator`, `NormalizeLayer`, …) live in `server_ourv2.py`, and the paper_v1 objectives live in `fedrua_paper_v1.py`. Both need extracting before deletion.
- C0 (the inherited control the clean baseline replaces) = `fedrua_corrected_v1.yaml` with `server_objective: paper_v1`, `paper_reliability_control: uniform_all`, `paper_gate_control: always_closed`, `use_filter: false`, `boundary_mode: none`, `singleton_reliability: {mode: disabled}`, `robustness_mode: none`, `reliability_mode: none`, `expert_cache_mode: current_only`, `generator_broadcast_policy: boundary_versioned`, `eval_checkpoint: post_consolidation`, `bn_buffer_policy: fedavg_buffers`. Under these settings, the generator objective is CE + KL(teacher‖global) + 0.1·BN-stat with uniform weights over eligible teachers, and the classifier is CE on a fixed synthetic set with BN in eval, training the whole model with SGD 1e-3 and momentum 0.9 for 10 epochs.
- `make_fcl_protocol.py` requires `num_classes % num_tasks == 0`. The smoke protocol is therefore **K = 2, T = 4** (cpt 25), not T = 3. Record this as a deviation.

Expected protocol hashes (unmodified script, numpy 2.5.3). Stop and report if yours differ:

| Protocol dir (`Source/outputs/feddms_v1_protocols/`) | sha256_class_order | sha256_train_assign |
|---|---|---|
| `cifar100_T5_K20_shared_dir0.5_n450_seed0` | `7c388d2be5e1ad3fc6b0a549acf508f138adfccac968a5e705bb810e83b29775` | `b54647a89afdc99b2bd521e156fd709e23216600d723ab31d9a13980e7067ed3` |
| `cifar100_T5_K20_shared_dir0.1_n450_seed0` | same | `edc1d1482433adc5ab271b40f618dca9fe82640069409bdf1cb3bf16d0a80e4a` |
| `cifar100_T5_K20_shared_iid_n450_seed0` | same | `ad60b42619500f0404894b51e5f0ab4ce68d7e93e3aec15ad31e60f467c52f45` |
| `cifar100_T4_K2_shared_iid_n450_smoke_seed0` | `7d7480e9a61ed5f1b8b213b88925ba68c596436fafb59970063721062f97cf3a` | `de5b077b8f9208e4c8352bb6937407754aeec2c9eb22ff89383d106563c0a570` |

## Methods to implement (all share one framework)

| ID | Method | Definition |
|---|---|---|
| B0 | FedAvg without replay | Same clients and schedule as B1. No generator, no replay, no consolidation. |
| B1 | Uniform generative replay | **The clean common baseline.** FedAvg; generator trained at each boundary with the standard objective (CE + KL(teacher‖global) + λ_BN·BN-stat), uniform weights over eligible teachers (class ∈ classes_so_far); global classifier consolidated by CE on a fixed synthetic set; **matched replay** on clients; ordinary sync. No reliability weighting, gating, FGSM, filtering or singleton branches. |
| B2 | B1 + KD | B1 with the common transfer objective C1 at consolidation: CE + λ_KD·KL(q_y‖p_g), T = 1, λ_KD = 1, q_y = uniform mean softmax of the eligible final uploads, with the T0 fallback when there is no eligible teacher (logged). |
| A1-P | Centralized frozen-probe KD | B2 plus a KD term on the frozen probes toward the frozen targets T̄ (Round 3, Section 3: same example set X = P ∪ S′, same steps). |
| A1-M | Centralized margin projection | Server projects the global head with (M) at each sync before transfer. The projected model is the teacher on P and S′. |
| A1-K | Centralized KL projection | The same with (K) (barycenter targets T̄). |
| A2-U | Uniform personalized projection | Every eligible client k gets its own head correction δ_k protecting all its valid probes. Personalized synchronization: client k receives G with head W_g + δ_k at ordinary syncs r < R−1 and at boundaries. Teachers are the personalized heads on the shared backbone. |
| A2-R | Random stewardship | As A2-U, but each valid probe is assigned to exactly one eligible client by seeded min-cost flow (Round 3 rule: convex penalty above the eligible-holder mean load, tiny seeded tie-break costs). Replay share follows the assignment (Round 3, Section 1). |
| A2-C | Conflict-aware stewardship | As A2-R, but the assignment minimizes the projection cost (Σ‖δ_k‖² proxy computed on the frozen features, and max‖δ_k‖ as an ablation) under the same eligibility and degree constraints, with the same budgets. |
| FedDMS | Complete approach | A2-C stewardship + personalized synchronization + assignment-proportional matched replay + C1 transfer from the steward heads, with (M) as the operator. If Stage 4 drops a component (for example KL, or the optimizer per criterion 4), the code keeps it switchable. |

**ID mapping to the baseline spec:** B0 = **B01** (FedAvg); B1 = **A01** (uniform generative replay without KD; the bit-exact equivalence anchor); B2 = **B03** (uniform generative replay + KD, the primary resource-matched control); A1-P = **A02**; A1-M = **A03**; A1-K = **A04**; A2-U = **A05**; A2-R = **A07** (random stewardship + projection + *partitioned* replay + same transfer as FedDMS); A2-C with uniform replay = **A08**; partitioned replay only = **A06**; FedDMS = **Ours**. Use the spec's IDs (B01–B12, A01–A08, F00–F11) in configs, file names and tables.

Every mechanism has its own config switch. **With all FedDMS switches off, FedDMS must be bit-identical to B1** (the equivalence test).

## Target architecture

```
Source/system/flcore/
  common/                 # method-independent, extracted
    generators.py         # AdvancedGenerator, LightCNN, ResNet, MLP, NormalizeLayer (moved from server_ourv2.py)
    generator_training.py # standard objective (from the paper_v1 uniform_all path, minus reliability/gate/FGSM)
    consolidation.py      # CE on a fixed synthetic set + optional C1 KD; BN eval; optimizer rebuilt per boundary
    replay.py             # matched replay (largest remainder, sorted class ids, seeded latents)
    global_eval.py        # RNG-isolated explicit global evaluation
    snapshots.py          # snapshot dumper and manifest
    rng.py                # isolated_rng, preserved_module_mode (from the helper patch)
    protocol.py           # protocol/config validation (rewrite the helper patch's C0 checks for the new keys)
  servers/server_genreplay.py   # B0/B1/B2 server
  clients/client_genreplay.py
  servers/server_feddms.py      # FedDMSServer(GenReplayServer); NOT a subclass of OursV2
  clients/client_feddms.py      # personalized head, assignment-aware replay
  feddms/probes.py              # frozen probes and targets, validity, γ
  feddms/projection.py          # (M), (K), K-sep, Phase-I, fp64 verifier, torch dual solver for online use
  feddms/stewardship.py         # A2-U, random min-cost flow, conflict-aware assignment
  feddms/consolidation.py       # T-* teacher sources for C1
  feddms/diagnostics.py         # spectra, linear probe, gradient interaction, probe validity
Source/scripts/feddms_offline.py, feddms_run_matrix.py, feddms_stats.py, feddms_verify_calibration.py
Source/configs/feddms_v1/*.yaml
```

Remove `wilds` from the import path of the CIFAR loader if it is only needed for WILDS (lazy import). Keep the retained independent baselines working. The repo already has `serveravg`, `serverFedLwF`, `serveraffcl` (AF-FCL, registered as `PreciseFCL`), `serverdgr` (FedDGR), `servertarget`, `serverMLCL` (MFCL), `severLander.py` + `clientLANDER.py` (LANDER, not registered in `main.py`), `serverGLFC`, `serverfedcil`, `serverl2p`, and others. Do not delete them during cleanup. They are audited in the baseline programme.

---

## Environment: fresh Miniconda env `feddms` (do this first, in Phase 0)

Jackson wants a **new, separate** conda environment. Never modify, update or remove any existing conda env or the base env. If an env named `feddms` already exists, stop and ask, or use `feddms-ijcai27`.

1. **Hardware and driver:** run `nvidia-smi` and record the GPU model (expected RTX 3090, 24 GB, sm_86), the driver version and the max CUDA version it supports. Also run `free -g` (expected 32 GB) and `df -h`.
2. **Create** the env from the provided `environment.yml` (Python 3.12, conda-forge, PyTorch from the official CUDA wheel index): `conda env create -f environment.yml`, then `conda activate feddms`.
   - Choose the PyTorch index by the driver: `cu126` needs driver ≥ 560, and use `cu128` or newer if the driver supports it. Edit only the `--extra-index-url` line, and record the choice.
   - Never install CPU-only torch on the GPU machine.
3. **Verify the GPU from inside the env:**
   ```bash
   python -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.backends.cudnn.version());assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),torch.cuda.get_device_properties(0).total_memory/2**30)"
   python -c "import torch;x=torch.randn(4096,4096,device='cuda');print((x@x).sum().item())"
   ```
   It must report CUDA available, `(8, 6)` and about 24 GiB. If the result differs, stop and report.
4. **Check the imports:** `python -c "import numpy,scipy,yaml,wandb,cvxpy,clarabel,wilds,kornia,timm;print(cvxpy.installed_solvers())"`. `CLARABEL` must be listed.
   - cvxpy, clarabel and osqp are diagnostic-only. Also list them in `requirements-diagnostic.txt`, and add a test that the online FedDMS modules never import them.
   - If `wilds` causes conflicts, make its import in the loader lazy rather than downgrading other packages.
5. **Lock and record**, committing each file:
   - `conda env export --no-builds > envs/feddms.environment.lock.yml`
   - `conda list --explicit > envs/feddms.conda-explicit.txt`
   - `pip freeze --exclude-editable > requirements.lock`
   - `requirements.txt` (direct deps, unpinned) and `requirements-diagnostic.txt`
   - the sha256 of each of these files, plus the GPU, driver, CUDA, cuDNN and torch versions, in `envs/ENVIRONMENT.md`
   
   Every run manifest stores the `requirements.lock` hash, and W&B logs it too.
6. **Reproducibility settings:** keep `seed_everything` (cudnn deterministic, benchmark off, `use_deterministic_algorithms(True, warn_only=True)`) and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the run scripts. Record any non-deterministic op warnings in the Stage 2 report. CPU bit-exact tests are the equivalence gate. GPU runs are reproducible to the seed, but are not required to be bit-identical across machines.
7. Run everything (tests, runs, scripts) inside `conda activate feddms`, with `python -B`. The runner refuses to start when `CONDA_DEFAULT_ENV != feddms` (overridable with a flag that is then recorded).

## Phase 0: setup
- Create the tag and branch (rule 1). Set up the `feddms` conda env exactly as in the Environment section above, including the GPU verification and lock files. Run the existing suite and record the count.
- Generate the protocols for seeds 0–9: `make_fcl_protocol.py --order shared --n-train 450 --num-clients 20 --num-tasks 5` with Dir 0.5, Dir 0.1 and IID, plus the K = 2, T = 4 smoke protocol. Check the hash table above. Add a `.gitignore` exception for `Source/outputs/feddms_v1_protocols/**/*.npy`, write `MANIFEST.json`, and commit.

## Phase 1: clean framework and Stage 1 instrumentation (FedRUA still present)
1. **Extract** generators, the standard generator objective, consolidation, replay and the CIFAR loader options into `flcore/common/`. Copy them. Do not move them yet, so OursV2 keeps working.
2. **B1 parity mode.** Implement `GenReplayServer`/`client_genreplay` with `replay_mode: oursv2_compat` (the historical floor rule) and `replay_mode: matched`. **Parity test** (CPU, synthetic pixel-encoded data, tiny budgets, K = 2, T = 4): B1 in `oursv2_compat` mode vs. unmodified OursV2 under C0 must be **bit-exact** in every parameter and buffer of the global and client models after every round and boundary, the client Adam states, the generator state, the RNG states at the end of each round, and the accuracy matrix. If exact parity is impossible somewhere, for example a FedRUA-only RNG draw inside paper_v1, document each difference, show it is the removed mechanism, and get parity on everything else. This test is the license to delete FedRUA.
3. **B0 and B2** on the same server, each with unit tests (B0 has no generator calls; B2 equals B1 when λ_KD = 0).
4. **Stage-1 instrumentation** in the common layer, used by every method:
   - `evaluate_global`: evaluate `global_model` on the union of client test shards per task slot. Under shared order this covers each class's 100 test rows exactly once; assert the count is cpt × 100 and the label set is right. Use cached datasets, `shuffle=False`, `num_workers=0`, fp32 with autocast off, inside `isolated_rng()` and `preserved_module_mode`. BN buffers must be bit-identical before and after, otherwise raise.
     - Run it after every ordinary sync (`round`), before consolidation (`pre`) and after consolidation (`post`).
     - Outputs: `global_eval.jsonl`, `global_acc_matrix_{pre,post}.csv`, and `global_summary.json`. The summary gives, per boundary: old tasks (< b), new task (b), average over tasks ≤ b, chance level 1/(cpt·(b+1)), forgetting, and final average accuracy.
   - **Snapshot dumper**, following the Round 3 Section 5 schedule, configurable:
     - `b{b}_pre` for b = 0..4: the final uploads with classes_so_far, task_dict and current_labels; aggregated G; the generator before training and its version;
     - `b{b}_post`: G\* and the generator after training;
     - `t{t}_r{r}` for t ∈ {1, 3}, r ∈ {0, 3}: the uploads and G;
     - every point: `meta.json` (task, round, generator version, config/protocol/env hashes, sha256 of every file), `rng.pt` and a `MANIFEST.jsonl` line. Write atomically; exclude optimizer states. The output dir is configurable (the default output folder is wiped at startup).
   - Startup asserts: shared order; pinned protocol hashes; K/T/cpt match the protocol; `n_train == 450`; normalized data mode; `fedavg_buffers`; synchronous full participation; nz agreement between server, clients and generator; and every method switch explicit in the config.
   - `scripts/feddms_verify_calibration.py`: checks shapes, that `train_assign` is (100, 450), and that there are no exact pixel duplicates across train (0–449), calibration (450–499) and test (500–599). Report duplicates if any. Writes a calibration manifest with per-class block hashes.
5. **FedDMS-off equivalence:** `FedDMSServer` with every FedDMS mechanism off, plus global eval and dumps on, must be **bit-exact with B1** (`matched` replay) under the same criteria as the parity test.
6. Other tests:
   - `evaluate_global` equals the summed client eval right after a send;
   - RNG and BN invariance of eval and dumps;
   - snapshot round-trip (`torch.equal` and hashes);
   - calibration rows are never loaded by any client, for the smoke and diag protocols, using pixel-encoded synthetic data;
   - every assert fires on a bad config (client-specific order, wrong K or T, n_train 500, wrong hash, missing switch).
7. **CHECKPOINT 1a, `FEDDMS_CHECKPOINT1a_PARITY.md`.** Gates: parity test, equivalence test, the full old suite and the new tests all pass.

## Phase 2: remove FedRUA from the active branch (only after CHECKPOINT 1a passes)
- Before removing anything, list every file and symbol to remove, with its importers (`grep -rn`), in `FEDDMS_CLEANUP_PLAN.md`. Remove:
  - `server_ourv2.py`, `client_ourv2.py`, `ours.py`/`clients/ours.py` (if FedRUA-only), `fedrua_paper_v1.py`;
  - the reliability, singleton, boundary/FGSM, expert-cache, robustness and privacy modules, if only FedRUA uses them;
  - the `Ours_v2` registration;
  - FedRUA configs (`configs/fedrua_*`, `iclr2027_*`, `rebuttal_*`, `journal_*`, `legacy_code.yaml`, `schema.yaml` if FedRUA-specific);
  - FedRUA launch scripts and the FedRUA tests (including `_paper_v1_loop_reference.py`).
- Move the parity test's OursV2 reference into history: keep the recorded parity hashes as a fixture, then delete the live comparison.
- Strip FedRUA-only config resolution from `serverbase.py`/`clientbase.py` **behind baseline-pinning tests**. Write these first: a 1-round CPU smoke per retained baseline, with state hashes recorded before the refactor and compared after.
- Update `README.md` and the active docs so they describe FedDMS and its baselines only. Add a short "History" note pointing to the tag `fedrua-final-d852c18`.
- Verify: `grep -rniE "fedrua|ours_?v2|OursV2|paper_v1|singleton_reliab|reliability_mode|gate_control" Source/system Source/scripts Source/configs Source/tests README*` returns nothing outside the History note. `python -c "import flcore..."` works for every module. The full suite passes.
- **CHECKPOINT 1b, `FEDDMS_CHECKPOINT1b_CLEANUP.md`.** Report removed, retained, refactored and new components, test counts and the grep result.

## Phase 3: Stage 2, instrumented B1 baseline
- Configs: `configs/feddms_v1/b1_dir05_diag.yaml` uses CIFAR-100, ResNet-18, K = 20, T = 5, cpt 20, shared order, Dir 0.5, seed 0, 5 rounds per task, full participation, the dump schedule, and the corrected_v1 budgets: client Adam 1e-3, batch 64, 5 local epochs, replay ratio 1:1; g_steps 500; 200 generated samples per class; generator lr 2e-4, grad clip 10, λ_BN 0.1, generator batch 128; classifier SGD 1e-3, momentum 0.9, 10 epochs, rebuilt per boundary. Also write `smoke.yaml` (K = 2, T = 4, R = 4, tiny budgets, "never evidence").
- Check the GPU (`nvidia-smi`), free disk (≥ 15 GB; snapshots take about 9 GB) and RAM. Prepare the data: official CIFAR-100 tarball md5 `eb9058c3a382ffc7106e4002c42a8d85` → `prepare_cifar100_classes.py` → `data_dir`. Then run the calibration verifier. Run the real-data smoke.
- **With a GPU:** run exactly one diag run with `nohup` and logs, then copy everything to persistent storage immediately. **Without one:** write `FEDDMS_STAGE2_RUNBOOK.md` with the exact commands, output tree, sizes and copy-off steps, then continue Phase 4's *code* only.
- **CHECKPOINT 2, `FEDDMS_STAGE2_REPORT.md`**, with 14 items:
  1. commit and clean tree;
  2. environment and lock hash;
  3. protocol hashes;
  4. calibration check;
  5. resolved config with differences from corrected_v1;
  6. post and pre global accuracy matrices;
  7. old/new split per boundary;
  8. old-class accuracy vs. floor (chance 1/(20(b+1)) and zero retention), with a plain verdict;
  9. forgetting, final average, and the client-based matrix side by side;
  10. per-round curve;
  11. wall time per task and total, with server time separate;
  12. snapshot inventory vs. schedule (count, size, sha256);
  13. disk used and copy-off location;
  14. every failure, warning and deviation.

  **Gate:** old-class global accuracy must be clearly above floor. If it is not, stop and report: the budgets need revisiting before Stage 3. Do not interpret the results as evidence for or against FedDMS.

## Phase 4: Stage 3, offline scientific diagnosis
**Write the pre-registration first.** `FEDDMS_STAGE3_PREREG.md` fixes: the T-A variants and arms; boundaries b = 1 and b = 3; endpoints; the screening thresholds (abandonment criteria 1–7 in Round 2, Section 6, as amended in Round 3); ρ = 0.5; γ = clip(ρ·log(a/b), 0.01, 5); R = 10·‖W_g‖_F; τ = 1e-6; the top-m = 5 constraint-generation rule; probe count per class (10); the seeds; and Holm correction if more than one variant goes to confirmation. Commit it **before** loading any snapshot. Every change after that point is logged as a deviation.

Then implement, each piece with unit tests on small random problems where the answer is known:
1. **`probes.py`.** Frozen probes are generated from the saved generator version with fixed seeds. Frozen completion-time targets T_{k,i} come from the final uploads, eligibility-masked, stored fp32 and computed fp64. Validity: strictly correct with a − b ≥ 1e-6 after the cast. Log |I_kc| distributions, and record the hashes of probes and synthetic pools (they are not stored, but are regenerable).
2. **`projection.py`** (install `cvxpy` and `clarabel` into `requirements-diagnostic.txt`; offline use only):
   - (M): one constraint per (i, j) with γ_i = max over valid clients, and constraint generation.
   - (K): barycenter targets T̄_i, constraint KL ≤ ρκ_i.
   - K-sep ablation.
   - Phase-I on the bounded domain ‖Δ‖_F ≤ R with labels FEASIBLE / INFEASIBLE_WITHIN_R (rigorous, using the fp64 bound b′ᵀy − R‖Aᵀy‖₂ > τ) / NUMERICALLY_INFEASIBLE / UNKNOWN. For (K), only NUMERICALLY_INFEASIBLE or UNKNOWN.
   - An fp64 verifier for every solve: primal feasibility, stationarity, complementary slackness, duality gap, finiteness and strict post-projection argmax. Cross-check (M) on a subset with a second solver or tolerance.
   - A torch-native dual solver for (M), validated against Clarabel on the recorded snapshots. This is the only solver the online path may use.
   - Report the singular-value spectrum and effective rank of H (relative thresholds 1e-3 and 1e-6) at every sync, plus how many probes the γ floor affects.
3. **`stewardship.py`:** A2-U; the seeded min-cost-flow random assignment (log loads, bottlenecks and unprotected probes); the conflict-aware assignment; the replay-share rule.
4. **`feddms/consolidation.py` and `scripts/feddms_offline.py`:** the T-A experiment exactly as in Round 3, Section 3. Variants T0, T-probe, T-A1, T-A1K, T-A2u, T-A2r and T-reference. Arms: fixed-backbone and full-model. Same G, same example set X = P ∪ S′ with |X| = S, same batch order and 10 epochs, SGD 1e-3 / momentum 0.9, BN eval, T = 1, λ_KD = 1, same fallback. Report the teacher-pass and memory columns.
5. **`diagnostics.py`:**
   - linear-probe recoverability on the **calibration pool** only (fit on calibration rows, score on the test rows; never used in training);
   - gradient-interaction cosines;
   - the probe-validity correlation (criterion 7);
   - the price of joint retention: ‖δ‖, new-class damage and the probe-to-real gap.
6. Run the pre-registered analysis on the Stage 2 snapshots (b = 1 and b = 3).
7. **CHECKPOINT 3, `FEDDMS_STAGE3_REPORT.md`.** Include every endpoint, each pre-registered criterion with its measured value and pass/fail, solver label counts (an UNKNOWN rate above 1% fails that variant), numerical verification maxima, runtime and memory, and deviations from the pre-registration.

## Phase 5: Stage 4 evidence package and screening gate
Write `FEDDMS_STAGE4_DECISION_PACKAGE.md`: a criteria table (go / no-go / drop-component per criterion), the risks, and the literature-audit status from the baseline registry.
- **If any decisive pre-registered criterion fails** (numerical gate, probe validity, or no price of joint retention at this scale), **stop** and report. Finishing the code for Phase 6 is still allowed.
- **If they pass:** run seed 0 of B01, B03, A02, A03, A05, A07, A08, A06 and FedDMS on shared Dir 0.5 (one job at a time). Then run 3-seed exploratory runs only for the methods the pre-registered screening rule selects. Write `FEDDMS_SCREENING_REPORT.md`.
- **Never** launch the 8–10-seed confirmatory queue or other datasets without Jackson's go-ahead. Prepare them as a queue instead.

## Phase 6: Stages 5–6 code (implement now; online runs follow the Phase 5 gate)
- `client_feddms.py`: personalized head application at ordinary syncs r < R−1 and at boundaries (skip the last ordinary round), assignment-proportional matched replay, and optimizer state preserved across syncs.
- `server_feddms.py`: per-sync projection with the torch solver and verification, assignment per boundary, steward teachers for C1, and full communication and memory accounting (persistent vs. transient, per client).
- The matched 2×2 factorial (F00–F11, see the baseline programme), with A02 and A03 as centralized arms beside it.
- `scripts/feddms_run_matrix.py`: matrices for every method B0…FedDMS. Protocols: shared Dir 0.5, Dir 0.1 and IID. Seeds: 3 exploratory, then 8–10 paired confirmatory. One resumable runner with manifests (code hash, config, protocol hashes, env) and a cost estimate per matrix.
- `scripts/feddms_stats.py`: paired differences, paired 95% CIs, the exact sign-flip test (minimum p is 2/8 with 3 seeds), Holm correction, and pre-selected confirmatory comparisons.
- External-baseline audit list and runbooks for additional datasets. Do not launch them.
- **CHECKPOINT 6, `FEDDMS_STAGE5_6_READY.md`:** code complete, tests green, run matrices and GPU-hour estimates ready, waiting for the go-ahead.

## Dataset B: preprocessed ImageNet (`classes.zip`), Stage 6 only

Jackson wants to use `https://drive.google.com/file/d/1-8pgLUKM1WBsjum_bw96PVb4veTZRykf` (`classes.zip`, 9,074,590,784 bytes, owner `januarymark96`, no published checksum). Treat it as **untrusted data**, and do not use it before the CIFAR-100 phases pass.

1. **Rights and provenance first.** Write down whether Jackson has ImageNet (ILSVRC2012) access rights, and record that this is a third-party preprocessed copy. If an official ILSVRC2012 copy is available, prefer regenerating the class files from it, with a committed and audited preprocessing script. In every report and in the paper's data statement, say which source was used.
2. **Download** into a new, empty directory on a disk with at least 30 GB free: `mkdir -p ~/data/imagenet_untrusted/zip && cd ~/data/imagenet_untrusted/zip && gdown 1-8pgLUKM1WBsjum_bw96PVb4veTZRykf -O classes.zip`. If gdown hits a quota or confirmation page, download in a browser instead. Then check that `stat -c %s classes.zip` gives `9074590784`, and record `sha256sum classes.zip` in `docs/datasets.md`. From then on, that hash pins the dataset.
3. **Inspect before extracting.** Run `unzip -l classes.zip > listing.txt`. Reject the archive if any entry is an absolute path, contains `..`, is a symlink, or is anything other than `.npy` files plus an optional README or manifest. Check that the total uncompressed size is plausible (no zip bomb). **Never run any file from the archive.**
4. **Extract** into its own empty directory: `mkdir ../extracted && unzip -q classes.zip -d ../extracted`.
5. **Profile it safely** with `python -I scripts/feddms_profile_npy_dataset.py --dir <extracted>` (a script you write and keep in the repo, outside the data directory). It uses only `np.load(path, allow_pickle=False, mmap_mode="r")`, and **refuses** any file that needs pickle. Report:
   - the number of class files and their index range;
   - per-file shape, dtype, value range (is it [0, 1] float or uint8?) and channel order (CHW or HWC);
   - image size;
   - the row-count distribution per class (does it look like 1300 train + 50 val? 600 + 100? something else?);
   - the sha256 of every file;
   - exact-duplicate images within and across classes, and specifically between the candidate train and test blocks;
   - a 10×10 sample grid saved as PNG for a visual check.
   
   Identify the dataset from this evidence: ImageNet-1k downsampled (32×32 or 64×64), an ImageNet subset, Tiny-ImageNet (200 classes, 64×64), or something else. Say how sure you are. **Do not proceed** if the class count, label mapping or split boundary can't be established. In particular, if you can't tell which rows are ILSVRC train and which are val, the test set would be undefined.
6. **Protocol mapping (mirrors S2).** Let `n_tr` be the number of verified train rows per class (the minimum over classes if they differ; record that) and `n_te` the number of verified test rows.
   - Calibration holdout: reserve the last `ceil(0.1·n_tr)` train rows of each class as evaluation-only calibration rows, mirroring CIFAR's 50 of 500. Use `make_fcl_protocol.py --num-classes <C> --n-train <n_tr − holdout>`.
   - Shared order. C must be divisible by T: with C = 1000 and T = 5, cpt is 200 and K stays 20.
   - Record the exact row ranges in the protocol manifest. Rows never used are listed explicitly.
7. **Loader.** Generalize the clean framework's loader so every dataset goes through one protocol-aware path, with config keys `data_dir`, `train_pool_rows`, `test_rows` (start and end) and the dataset's normalization stats. Do not reuse `read_client_data_FCL_imagenet1k`: it gives every client the full class file and hard-codes 100 test labels. Add the calibration-never-loaded and dataset-shape tests for this dataset. Do not cache all 1000 class arrays at once unless RAM allows it (measure first). Use memory-mapped loading instead.
8. **Placement.** Put the verified files at `~/data/imagenet_verified/<name>-classes/`, read-only, and point `data_dir` at them. Don't depend on the hard-coded `/media/jackson/...` path. Keep the `.zip` until its sha256 has been recorded and the profile report committed.
9. **Budget check.** Before any ImageNet run, estimate GPU hours and RAM per run from a 1-round timing on the real data (generator classes = C, synthetic set = C × generated_samples_per_class). Put the estimate in the Stage 5–6 cost table. ImageNet runs belong to Stage 6 only and need Jackson's go-ahead like every confirmatory campaign.

## Experiment tracking: Weights & Biases

Jackson wants every run's results in W&B.

**Credentials (strict).**
- The key comes **only** from the `WANDB_API_KEY` environment variable or a prior interactive `wandb login`, which writes `~/.netrc`.
- **Never** write a key into code, configs, YAML, scripts, notebooks, logs, reports, commit messages or test fixtures. Never print or echo it, and never ask for it in chat.
- Add `.netrc`, `wandb/` and `.env` to `.gitignore`.
- Add a pre-commit check (a simple `git grep -nE "wandb_v1_|WANDB_API_KEY=" -- ':!*.md'` that must return nothing) and a test that scans the tracked files for key-shaped strings.
- If no key is available, fall back to `mode: offline` automatically and say so in the run manifest. Later, run `wandb sync <run dir>` once the key is set.

**Implementation.** Reuse and extend the existing `flcore/tracking` (`WandbTracker`, `normalize_wandb_config`, already online/offline/disabled with offline fallback). Strip its FedRUA-specific config keys during cleanup. Config block:

```yaml
wandb:
  enabled: true
  mode: online            # online | offline | disabled; offline fallback if login fails
  project: feddms-ijcai2027
  entity: null            # Jackson's W&B entity, set locally, not committed if private
  group: "{method_id}/{dataset}/{setting}"   # e.g. B03/CIFAR100/shared_dir0.5_K20_T5
  name: "{method_id}-{setting}-s{seed}"
  tags: [stage2|stage3|screening|confirmatory, method family, data-free|real-exemplar]
  job_type: train | offline_diag | smoke
  privacy_safe_mode: true # no per-client identifiers or per-client data stats
```

**What to log** (step = global round; boundary metrics are logged at the boundary step with a `boundary` field):
- **Per round:** explicit global accuracy per task slot and the seen-task average; train loss; per-round wall time; communication (uplink and downlink bytes, cumulative).
- **Per boundary (pre and post consolidation):**
  - the global accuracy matrix row, plus the full matrix as a `wandb.Table` and a heatmap;
  - old-task, new-task and average accuracy; the chance level; average forgetting and backward transfer; consolidation time;
  - generator and classifier losses;
  - for FedDMS variants: projection label counts (FEASIBLE / INFEASIBLE_WITHIN_R / NUMERICALLY_INFEASIBLE / UNKNOWN), worst verification residuals, ‖δ_k‖ statistics, assignment loads and unprotected probes, and the effective rank of H.
- **Per run (summary):** final average accuracy, final forgetting, final old/new accuracy, total wall time, peak GPU memory, peak CPU RSS, persistent historical memory (bytes), generator and teacher compute (forward passes or time).
- **Reproducibility config:** the resolved config; git commit, dirty-diff hash, requirements.lock hash; protocol `sha256_class_order` / `sha256_train_assign`; dataset manifest hash; seed; method ID; baseline registry status.
- **Artifacts:** small ones only, namely `global_summary.json`, the accuracy matrix CSVs, `run_manifest.json` and the snapshot `MANIFEST.jsonl`. **Never** upload the snapshot tensors (about 9 GB) or model checkpoints unless Jackson asks.

**Rules.**
- W&B logging must not change training. Any W&B call that touches tensors must sit inside `isolated_rng()` or take already-computed Python numbers only.
- The equivalence and parity tests run with `mode: disabled` and with `mode: offline`, and must stay bit-exact in both.
- The local CSV/JSON outputs remain the source of truth. W&B is a mirror. `feddms_stats.py` and `feddms_tables.py` read local outputs, or the W&B API with a pinned run list, never "latest runs".
- Offline diagnostics (`feddms_offline.py`) log under `job_type: offline_diag` in the same project, grouped by snapshot boundary.

## Baseline programme (Jackson's Mandatory Baseline Implementation Specification)

Do this work alongside Phases 1–6. The foundational and internal controls are needed by Phase 5. The external baselines are needed before any paper table. **Scientific validity outranks the baseline count.**

### Target set: 12 main baselines + 8 internal controls + FedDMS (21 variants)

| ID | Method | Kind | Priority | Starting point in this repo |
|---|---|---|---|---|
| B01 | FedAvg (no replay) | foundational | required | `serveravg` / B0 path of the clean framework |
| B02 | FedLwF | foundational | required | `serverFedLwF.py` (audit) |
| B03 | Uniform generative replay + KD | foundational, primary resource-matched control | critical | clean framework (B2 path) |
| B04 | AF-FCL | external | high | `serveraffcl.py` / `AFFCL_models.py` (registered as `PreciseFCL`; audit) |
| B05 | DGR-FCL | external | high | `serverdgr.py` (FedDGR; verify it is the same paper) |
| B06 | TARGET | external | high | `servertarget.py` (audit) |
| B07 | LANDER | external | high | `severLander.py`, `clientLANDER.py`, `criterion/lander_losses.py` (not registered; audit) |
| B08 | MFCL | external | high | `serverMLCL.py` (audit) |
| B09 | CAN | external | **critical** | none (identity unverified) |
| B10 | FeDMRA | external | **critical** | none (identity unverified) |
| B11 | ReSCENE | external | **critical** | none (identity unverified) |
| B12 | PRO / PRO-MAX | external | **critical** | none. Pick the strongest compatible variant; if both matter scientifically, implement both (B12a/B12b, 13 baselines) |
| A01 | Uniform gen. replay, no KD | internal | — | B1 path |
| A02 | Centralized frozen-probe KD | internal | critical | Phase 4/6 |
| A03 | Centralized margin projection | internal | critical | Phase 4/6 |
| A04 | Centralized KL projection | internal | — | Phase 4/6 |
| A05 | Uniform personalized projection | internal | — | Phase 6 |
| A06 | Partitioned replay only (conflict-aware assignment, ordinary sync) | internal | — | Phase 6 |
| A07 | Random stewardship + projection + partitioned replay | internal | — | Phase 6 |
| A08 | Conflict-aware stewardship + projection, uniform replay | internal | — | Phase 6 |
| Ours | FedDMS | proposed | — | Phase 6 |

Internal controls are **config flags on shared infrastructure**. Never duplicate a whole server or client to make an ablation.

### Matched 2×2 factorial (dedicated config set `configs/feddms_v1/factorial/`)
| Cell | Replay | Sync | Equals |
|---|---|---|---|
| F00 | uniform | ordinary | B03 |
| F01 | uniform | personalized projection | A08 |
| F10 | partitioned | ordinary | A06 |
| F11 | partitioned | personalized projection | FedDMS |

All four cells share the same conflict-aware assignment, computed once per boundary from the same frozen features and seed. Where a cell uses the assignment, it applies the same projection obligations. All cells also share the same per-client replay totals (matched replay), teacher selection rule, C1 consolidation, student steps, rounds, epochs, seeds and protocol hashes. Write a test that loads the four configs and asserts they differ **only** in the two factor switches. Report the main effects and the interaction. If F11 does not beat both F01 and F10, say so plainly.

### External-baseline procedure (for each of B02, B04–B12)
1. Verify the exact paper identity: title, authors, venue, year, arXiv/DOI.
2. Read the paper **and** its supplementary material in full.
3. Find the official implementation. Record its URL, commit and **license**. Check its dependencies, and do not add a dependency the license forbids.
4. Decide whether the method supports our setting (FCIL, single global model, data-free vs. real-exemplar, shared class order, full participation). Record the memory assumptions explicitly.
5. Audit any existing implementation in this repo line by line against the paper and official code. Reuse it if it is correct, and fix it with tests if it is not.
6. Integrate the official code where its license and structure allow. Otherwise implement it faithfully from the specification.
7. Write unit tests for the method's key equations or components, then run a smoke experiment (CPU synthetic, then the real-data smoke protocol).
8. **Never fabricate missing algorithm details.** **Never label a simplified approximation as the official baseline.** If an adaptation is unavoidable, name the method "<Method>-adapted" and list every deviation. If the method is incompatible, unavailable or underspecified, mark it BLOCKED with the exact blocker and propose a justified replacement.

Do CAN, FeDMRA, ReSCENE and PRO/PRO-MAX first, because they are the closest to FedDMS's novelty. Also audit **FedAGC, MAS, GEM, A-GEM, CCVR and C²Prompt**, plus any directly relevant recent FCIL method found along the way. Add one as a baseline only if it is necessary to separate FedDMS's contribution and is compatible with our assumptions. Don't add methods just to increase the count.

### Fairness and accounting
- Common protocol where each method's assumptions allow: CIFAR-100, ResNet-18, K = 20, T = 5, 20 classes per task, shared order, Dir 0.5 and 0.1 plus IID, full participation, the n_train = 450 split (identical train/calibration/test rows for every method), identical paired seeds, explicit single-global-model evaluation through the common `evaluate_global`.
- Match rounds, local budgets and backbone capacity where appropriate. For internal comparisons, also match synthetic replay counts, student steps and available historical information.
- For external methods, keep their essential method-specific procedures and report resource differences. Never weaken a baseline to make it fit.
- Account for every method's communication, persistent historical memory, generator compute, teacher-inference compute, training runtime, peak GPU memory and peak CPU RSS. Tag each method as data-free, real-exemplar or other-memory. Never compare incompatible settings without saying so in the table.

### Registry: `docs/FedDMS_baseline_registry.md`
For every baseline and control, record:
- method name; citation and URL; official repo URL; source commit; license;
- implementation location; existing or new; faithful or adapted;
- assumptions; required historical memory; config file;
- unit-test status; smoke status; full-experiment status;
- known deviations; outstanding blockers.

Status values: `EXISTING_VERIFIED`, `IMPLEMENTED_VERIFIED`, `IMPLEMENTED_PENDING_VALIDATION`, `BLOCKED`, `NOT_APPLICABLE`. A method is **not** verified just because it runs. "Verified" needs the paper/code audit, passing unit tests on its key components, and a smoke run whose behaviour is consistent with the paper.

### Hardware (verify first)
- Reported: **RTX 3090, 24 GB VRAM, 32 GB system RAM.** Run `nvidia-smi`, `free -g` and `df -h`, and record the results. If the GPU has less memory (for example an RTX 3070 with 8 GB), stop and report, and propose batch and memory settings before running anything.
- Run GPU jobs **one at a time**. Keep inactive client models, uploads and teachers on CPU, and move them to GPU only while in use. Avoid needless `deepcopy`s. Cap DataLoader workers (about 4) so RAM stays under 32 GB with headroom. Log peak RSS and peak GPU memory for every run.
- Every runner supports checkpoint resume, at task or boundary granularity at least, with configurable checkpoint retention, so that disk stays bounded. The 9 GB Stage-2 snapshot set is separate and must be copied off.

### Execution order
1. verify existing implementations;
2. finish the foundational controls;
3. finish the internal controls;
4. integrate the closest external competitors;
5. unit and smoke tests for everything;
6. the common baseline run (Phase 3);
7. offline diagnostics (Phase 4);
8. the initial FedDMS comparisons (Phase 5 gate);
9. 3-seed exploratory runs where screening justifies them;
10. prepare the confirmatory queue (8–10 seeds, preselected strong competitors; ablations at 3–5 seeds initially).

Do not launch every multi-seed experiment before screening. If a baseline can't be implemented faithfully, record why and carry on with the rest.

### Baseline deliverables
The complete registry; source locations; paper and repo references; reproducible configs; training and evaluation commands; unit and smoke results; the automated runner (`feddms_run_matrix.py`) and aggregation (`feddms_stats.py`, `feddms_tables.py` producing publication-ready LaTeX/Markdown tables with paired CIs); measured GPU-hour and storage estimates per matrix (replacing the illustrative 4 h/run once Stage 2 timings exist); and an explicit list of missing or blocked implementations. Add a **CHECKPOINT B, `FEDDMS_BASELINES_REPORT.md`**, once the foundational and internal controls and the closest external competitors are done.

## Final deliverables
- Branch `feddms/main` with local commits only; tag `fedrua-final-d852c18`.
- The checkpoint reports 1a, 1b, 2 (report or runbook), 3, B, the Stage 4 package, the screening report (if reached) and 6.
- `docs/FedDMS_baseline_registry.md` complete.
- `git format-patch d852c18..feddms/main -o feddms_patches/`.
- A final summary listing removed, retained, refactored and newly implemented components, test counts, and every open issue.
