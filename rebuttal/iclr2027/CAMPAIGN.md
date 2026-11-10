# FedRUA ICLR 2027: Claude Code and Codex research collaboration

> Condensed (all requirements kept, prose shortened) from the campaign prompt supplied by the user on 2026-11-07.
> The authoritative technical and scientific specification for this campaign. Section
> numbers below are the ones task packets refer to.

Save location: `rebuttal/iclr2027/CAMPAIGN.md` in the project root (the directory that contains
`Source/` and `Submissions/`). Claude Code is the lead; Codex receives focused task packets.

Read the current reviews and LaTeX, trace the code, fix verified issues, implement the
experiments, run them on the rental GPU, and record the results.

Paper: "Reliability-Aware Generator Consolidation with Feature-Gated Adversarial Replay for
Federated Class-Incremental Learning," ICLR 2027 submission 44312. Previously inspected base
`450b7bdbea8a06f04e0644c3feaee70c3bad591f`. Reviewers: qjzy, xHuE, jUJM.

| Input or output | Path from the project root |
|---|---|
| Current reviewer comments | `Submissions/ICLR'27/Review_ICLR2027.md` |
| Training code, configs, runners, tests | `Source/` |
| Current LaTeX sources | `Submissions/ICLR'27/` |
| Campaign prompt and reports | `rebuttal/iclr2027/` (shared state per Section 15) |

Treat `Source/Rebuttal.md` and older source-side notes as historical. Set `FEDRUA_PROJECT_ROOT`
to the absolute project path and quote paths with the apostrophe, e.g.
`"$FEDRUA_PROJECT_ROOT/Submissions/ICLR'27"`. Bare training paths (`system/`, `configs/`,
`scripts/`, `tests/`, `outputs/rebuttal/`) resolve under `Source/`.

## 0. Collaboration roles and the two requested skills
Claude Code is lead: integration, scientific configuration, job scheduling, GPU budget. Codex
independently checks the audit and proposed changes, designs counterexamples, verifies results,
and may implement narrowly assigned tasks in a separate worktree. A peer verdict must come from a
real second-agent session with saved output. Track scientific outcomes separately from
engineering speed, GPU memory, and agent time/cost.

### 0.1 Skills (pinned)
| Skill | Source | Use |
|---|---|---|
| Humanizer | blader/humanizer @ 0ef9fe5 | Edit explanatory prose after facts are established |
| Ponytail | DietrichGebert/ponytail @ 96608e0 | Read before editing; reuse; smallest complete change |
| Ponytail audit | audit instructions | Independent repository audit before scientific launches |
| Ponytail review | review instructions | Review changed code and connected callers with concrete failure cases |

Project-local copies live in `tools/agent_skills/` with hashes in `SKILL_SOURCES.md`. Preserve
existing AGENTS.md/CLAUDE.md. Audit/review tasks change no implementation files; every finding
names the concrete input/situation, affected code/callers, consequence, and smallest fix, with
severity, and distinguishes source evidence from executed reproduction.

### 0.2 Humanizer applies to prose after verification
Use for AUDIT.md, result summaries, reviewer-response drafts, handoffs, and the final report.
Protect code, commands, paths, YAML, equations, tables, data, citations, reviewer IDs, and all
numbers (values, units, CIs, qualifiers, signs, comparison directions). Workflow: recorded
artifacts -> generated tables -> evidence-based prose -> Humanizer edit -> peer fact check.

### 0.3 Verify the collaboration can actually run
Inspect installed CLIs; build peer invocation from installed help; save the tested recipe in
RUNNING.md. Run one small read-only peer task and save its evidence. If a peer cannot start, mark
peer checks blocked and provide the worker prompt. One coordinator at a time; Codex never starts
another Claude lead.

## 1. Task and operating defaults
Understand and document code and evidence; fix verified blockers; implement isolated controls and
instrumentation; run additional experiments on the GPU; maintain Markdown reports. Do not stop at
plans. Defaults: one GPU (preserve explicit `CUDA_VISIBLE_DEVICES`); 1 concurrent training job
until VRAM profile justifies more; Claude lead + one Codex worker; up to 2 repair/review rounds per
task scope; peer call deadlines 15 min (review) / 45 min (implementation); first-session caps 24 h
wall-clock and 24 GPU-hours; 30 min shutdown reserve; new scientific seeds [0,1,2,3,4] declared
before results; historical runs read-only; no push/publish/upload. Missing price => monetary cost
unknown. Do not provision/extend machines. Reduced-budget trials are pilots and stay out of final
tables.

## 2. Evidence and scientific reporting rules
1. Every new number comes from a real recorded run. Never fill a missing value.
2. Keep four evidence classes distinct: submitted aggregate claims; recovered traceable historical
   runs; reduced-budget pilots/fixtures; new corrected scientific runs.
3. A config named paper, a passing test, or a status flag does not establish Table 1 provenance.
4. A corrected method/data implementation is a new protocol version; never pool with legacy.
5. Preserve null/unfavorable/failed outcomes; no outcome-driven seed/checkpoint/ablation selection.
6. Do not infer semantic correctness of generated images from their conditioning label; teachers
   and BN scores are not independent ground truth.
7. Report actual completed run counts; one run has no SD; missing metrics are N/A with reason.
8. "Paper-described procedure" and "historically executed procedure" differ until artifacts link them.

## 3. Read and understand the repository before modifying training
Read instructions, the review file in full, the LaTeX method/protocol; inspect git state; trace
CLI/config parsing to metrics output (authoritative settings, unknown keys, CLI-vs-YAML), tensor
shapes, units, model modes, optimizer ownership, task-boundary sequence. Starting points (relative
to Source/): `system/main.py`; `configs/fedrua_paper.yaml`, `legacy_code.yaml`,
`fedrua_v4_reference.yaml`; `system/flcore/servers/server_ourv2.py`, `serverbase.py`;
`system/flcore/clients/client_ourv2.py`, `clientbase.py`; `system/flcore/reliability/*`;
`system/flcore/boundary/attacks.py`; `system/flcore/experts/cache.py`;
`system/flcore/scheduler/*`; `system/utils/data_utils.py`; `system/utils/seeding.py`;
`system/flcore/metrics/accounting.py`; `scripts/run_rebuttal_experiments.py`,
`scripts/aggregate_seeds.py`, `configs/rebuttal_experiments*.yaml`; `serverdgr.py`/`clientdgr.py`
and other baselines; `outputs/rebuttal/`, `rebuttal/Rebuttal-Results.md`, `tests/`.

Claude traces training flow while Codex independently audits the same snapshot; reconcile into
`AUDIT.md` with: execution map; resolved roots/revision/review path/LaTeX entry points (also in
HANDOFF.md); order of local training, aggregation, expert snapshotting, generator consolidation,
classifier replay, broadcast, evaluation; model/parameter/buffer/optimizer ownership; real vs
generated coordinates, prediction vocabulary, replay-label support, loss reductions, gradient flow;
sample identity/allocation, exposure history, task order, evaluation definitions; findings table
(confirmed by execution / by source / hypothesis / unresolved provenance); baseline-to-source map.

## 4. Mandatory preflight and known issues to verify first
### 4.1 Classifier optimizer references
`OursV2.__init__` builds `optimizer_c` from `self.global_model.parameters()` once;
`Server.aggregate_parameters()` replaces `self.global_model` with a deep copy; replay then steps a
stale optimizer. Reproduce with the real methods: parameter identity vs optimizer params after
aggregation; nonzero current-model delta from a real replay batch; a positive control that fails
for a stale optimizer (loss/grad/step() alone is insufficient); trace teacher freezing and
requires_grad across both server stages; fix with an explicit, documented model/optimizer-state
policy; test checkpoint/resume against it; audit analogous baselines. Do not claim it explains
historical runs without matching historical code.
### 4.2 Dataset allocation and coordinates
`legacy_full_raw` (default): clients receive complete class files, no normalization.
`disjoint_normalized`: `np.array_split` shards + transforms (not Dirichlet). Audit actual sample
IDs (train/test separation, no duplication across clients in a disjoint partition, task grouping,
permutations, counts, cumulative exposure); build a true seeded class-wise Dirichlet partition with
defined rounding/minimum rules; persist partitions/orders with hashes and measured counts; verify
real and generated images share one normalized coordinate system exactly once; check value ranges;
keep legacy and corrected protocols distinguishable.
### 4.3 Method-description discrepancies -> CONFIGS.md
Columns: item | paper value/operator | current effective | recovered historical | evidence | chosen
new reference | comparability consequence. Verify: multi_signal vs mutual_information formula;
gate (per-sample vs class-sub-batch mean over eligible experts, current-batch median vs
boundary-fixed first-clean-batch 75th percentile, < vs <=); attack epsilon in normalized vs pixel
coordinates (8/255 pixel); `_mask_unobserved_teacher_logits` vs all-label support; routed BN subsets
vs full mixed-batch BN over expert union; concatenated CE vs separately averaged real/replay losses;
Adam single pass vs SGD momentum 50 epochs for classifier replay; current_only expert pool and
legacy_every_round broadcast; generator latent/embedding and Sigmoid vs Tanh; non-CIFAR size 224 vs
64; parameters-only download vs BN buffers; detached teacher probabilities in generator KL;
unused YAML fields (g_lr).
### 4.4 Existing artifacts are not five-seed results
E1 manifests: preliminary, reduced budgets, actual seed 0 only, dirty worktree; full and ungated
identical; uniform-weight config also disables adversarial replay. Debugging/provenance only.
### 4.5 Strongest baseline identity
Local DGR is a conditional CNN generator, not necessarily the cited diffusion DGR-FCL. Pin official
sources for DGR-FCL, CAN, TARGET, FedCIL; map components; label honestly; record blockers.

## 5. Define the corrected reference before large runs
Name e.g. `fedrua_corrected_v1`. Manuscript settings to reconcile: CIFAR-100, 5 tasks, 20 clients,
full participation, ResNet-18 scratch; common stage clock, client-specific task-group permutations;
5 rounds/stage, 5 local epochs; local Adam lr 1e-3 betas (0.9,0.999) batch 64 no WD/schedule;
real:synthetic 1:1, separately averaged losses, replay coef 1, no first-task replay; generator Adam
lr 2e-4 betas (0.5,0.999) batch 128, "100 epochs" needs an update-count definition; generator loss
CE 1, KL 1, BN 0.1; reliability exp(-beta*JS) beta 1, singleton entropy 1 and BN 0.01, detached
unnormalized; update deviation decay 1, threshold multiplier 1.5; classifier replay SGD lr 1e-3
momentum 0.9 batch 128, 50 epochs, 200 samples per usable seen class; adversarial coef 0.5, pixel
FGSM 8/255 clipped to [0,1] before normalization; gate = mean eligible-expert class-sub-batch
discrepancy, threshold fixed per boundary from first clean calibration batch 75th percentile; CIFAR
generator z=100, label embedding 128, 4x4x512 projection, three upsampling blocks, final Tanh, no
extra 1x1 conv; ImageNet 64x64 four blocks; CIFAR normalization means (0.4914,0.4822,0.4465) SDs
(0.2023,0.1994,0.2010); prediction support all labels, sampling over seen labels with nonempty
eligible support; absent-client bank latest snapshots without expiry; generator download versioned,
count transmissions. Resolve missing details from artifacts first; otherwise document and freeze
choices before outcomes. Every run saves a fully resolved config; reject unknown/inactive keys.

## 6. Reviewer coverage and priority queue
| Priority/family | Reviewer refs | Output |
|---|---|---|
| P0 code/data/provenance and optimizer repair | jUJM W2, Q1; all empirical claims | executed checks, corrected reference, per-table config map, provenance status |
| P1 mechanism controls | qjzy W5; jUJM Q2 | isolated reliability, singleton, gate, predictive-eligibility controls |
| P1 ImageNet paired comparison | qjzy W3; jUJM W1, Q4 | five paired runs per method, randomness definition, difference uncertainty |
| P1 diagnostics and byte accounting | xHuE W2-W4; qjzy Q7; jUJM Q6 | branch/gate/exposure logs; component payloads |
| P2 non-IID sweep | qjzy W4 | strong verified baselines over IID, alpha 1.0/0.5/0.1 |
| P2 longer horizons | jUJM Q3 | 10/20 tasks with strongest three baselines, or explicit five-task scope |
| P2 backbones | qjzy Q8 | DGR-FCL and TARGET under matched backbone/init |
| P2 replay attribution | xHuE W4 | exposure timeline, retired-class eval, replay controls, shared-order protocol |
| P3 diagnostic extensions | xHuE W2-W3 | mean-weight and admission-matched controls, extra-clean loss, singleton factors |
| P3 optional | jUJM future | CORe50/DomainNet, memory-matched exemplar replay, convergence/privacy |

Deduplicated run registry before launches. Interleave paired methods/controls within each seed.

## 7. Isolated mechanism controls (CIFAR-100, 5 tasks, IID and Dirichlet alpha 0.1)
full_reference; uniform_all_reliability; uniform_multi_only; singleton_neutral; gate_always_open;
gate_always_closed; random_predictive_teachers (keep label support, match per-class teacher
count, log overlap, keep BN/gate references fixed, dedicated RNG). Five seeds => 35 runs per
allocation. Additional: mean_weight_matched; admission_matched_random_gate; gated_extra_clean;
singleton entropy/BN/update-factor switches.

## 8. Reliability, gate, and gradient diagnostics
Per-boundary eligible counts, zero/singleton/multi fractions, ages; scoring formula and factors,
weight quantiles and loss mass; gate granularity, calibration batch, threshold, admission, admitted
mass; clean vs adversarial loss, update norms, finite grads, BN buffer changes; fixed qualitative
panels. Fixture checks 1-9: identical wrong teachers => JS 0 (fixture only); teacher params/buffers
fixed during generator training with input gradients reaching the generator; KL convention;
replay updates current model; first-task replay empty; gate affects only intended term; pixel FGSM
L_inf <= 8/255 with [0,1] clipping and unequal channel SDs; detached reliability and declared
reductions; diagnostics restore RNG/modes/buffers/optimizer state.

## 9. Replay attribution and actual class exposure
Log per-round client/class real counts; distinguish resident, active, client history, temporarily
absent, permanently retired classes. Retired-class accuracy with full vocabulary or N/A. Switches
local_replay and server_classifier_replay; four contrasts. Auxiliary shared task-order protocol,
separately labeled, never pooled.

## 10. Strong baselines, longer horizons, backbones
Non-IID: IID and alpha {1.0,0.5,0.1} for FedRUA, verified DGR-FCL, CAN, TARGET. Horizons T in
{5,10,20}; disclose that total work changes. Backbones ResNet-18 and MobileNetV2, scratch and
ImageNet-pretrained, for FedRUA, TARGET, verified DGR-FCL (CAN if supported); unsupported => blocked.

## 11. ImageNet paired analysis and seed semantics
Five-seed FedRUA vs verified DGR-FCL on verified ImageNet-1K 64x64 (never substitute Tiny-ImageNet
or subsets under the same name). Separate RNG streams/manifests for partition, order, participation,
init, dataloader, generator/replay/random controls; pair_id links manifest hashes. Per-seed scores,
differences, mean, SD, CI; predeclared primary test; exact sign-flip with n=5 has minimum p 0.0625.
Convert accuracy to percent, forgetting to pp; verify definitions with a known trajectory.

## 12. Communication and resource accounting
Instrument actual message construction for FedRUA, FedCIL, TARGET: parameters and buffers with
dtype, generator at actual download times, metadata, per-recipient up/down, ordinary vs boundary,
totals. Logical payload bytes (numel*element_size); MiB vs MB; measure the actual send loop. Record
wall time, GPU, precision, peak VRAM, GPU-hours, phase times.

## 13. Rental GPU execution, checkpointing, resumption
Record environment; run regression suite and tiny end-to-end (aggregation followed by nonzero
replay); profile; freeze reference/partitions/seeds/matrix with commit + dirty diff; durable
launcher; stage-boundary checkpoints with full state (models, generator, optimizers, bank, cursors,
gate state, versions, partitions, RNG); test resume equivalence; preserve failures; new config IDs
for changed budgets/precision; update Markdown after each run; stop launching what cannot finish
before cap and reserve; save resumable queue.

## 14. Files and reporting contract
AUDIT.md, CONFIGS.md, PLAN.md, RESULTS.md, RUN_LOG.md (append-only), REVIEWER_EVIDENCE.md,
RUNNING.md, HANDOFF.md, SKILL_SOURCES.md, collab/OWNERS.md + task records. Each run dir: command,
resolved config, provenance manifest, environment, data/task/seed manifests, stdout/stderr, metrics,
status, resources, checkpoint refs, dirty diff/source content. Stable run identity; never overwrite
completed runs; explicit statuses; target vs completed seeds. One aggregation/report command
generating Markdown/CSV/JSON(/LaTeX) from artifacts. Result columns: experiment/variant;
protocol/version; config/run IDs; target/completed seeds; per-seed acc/forgetting; mean and sample
SD; paired difference/interval; resources; status and limits. REVIEWER_EVIDENCE rows: reviewer ref |
concern | available evidence | missing evidence | result files | safe response now | status, covering
qjzy Q1-Q8, W1-W5; xHuE W1-W4; jUJM Q1-Q6, W1-W2. Record trusted-server scope; no formal privacy
claim.

## 15. Collaboration protocol
Ownership: scientific decisions/integration/launch queue -> Claude; independent audit/regression
review -> Codex; baseline provenance/accounting/runner utilities -> Codex may implement assigned
tasks, Claude reviews; results/evidence reports -> one designated writer, other agent checks.
Authors never approve their own patches. Separate worktrees for concurrent implementation.
`REBUTTAL_SHARED_ROOT` = one canonical absolute directory; all shared reports/tasks/locks/registry
resolve under it. Task packet fields: task_id, shared_root, source_root, review_path, latex_root,
assignee, kind, base_commit, candidate_source_hash, reviewer_refs, question, allowed_write_paths,
required_checks, gpu_allowed, deadline_utc, return_path. Peer results: inspected hash, findings with
references/reproducers, commands and exit codes, logs, changed files, unresolved items, verdict
pass | changes_required | blocked. Coordinator owns state transitions. Real locks with
host/pid/heartbeat; check live processes before reclaiming. Working loop: independent reading ->
small packets -> peer review -> repair/acceptance (max 2 cycles) -> freeze and pilot -> launch from
immutable snapshot -> results verification -> prose and handoff. Review checkpoints: P0, reference,
control, results. Speed changes require equivalence evidence; tuning only after the reference and
required comparisons, validation-only, <=20% of remaining compute. HANDOFF.md enables session
recovery.

## 16. Optional work
CORe50/DomainNet, memory-matched exemplar replay, privacy discussion: only after required evidence.

## 17. Completion criteria
Codebase mapped before edits; real peer exchange or explicit unavailability; peer review on
accepted snapshots; skills used; P0 repaired/tested or blocked; frozen corrected reference with
provenance status; validated configs and launch/resume support for required families; real jobs
executed; raw outputs, completed seed counts, failures, resources, generated tables saved; reviewer
evidence map; resumable queue. Final message: what changed, what was tested, which experiments
completed and their outcomes, what remains, budget consumed, paths to RESULTS.md,
REVIEWER_EVIDENCE.md, and the resume command.

## Appendix A. Codex worker prompt (two-terminal fallback)
You are the Codex peer for the active Claude Code lead. Read rebuttal/iclr2027/CAMPAIGN.md,
HANDOFF.md, collab/OWNERS.md, and task packets addressed to Codex. Load the pinned Ponytail and
Humanizer instructions. Use the lead's resolved paths. Inspect the assigned source_root. Claim only
tasks assigned to you. Review exact snapshots and connected callers; run required checks; return
findings with commands, exit codes, logs, inspected hash. Review tasks change no implementation.
Do not launch scientific GPU jobs, edit the lead's files, approve your own patch, or start another
lead.
