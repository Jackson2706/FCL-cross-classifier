# Baseline paper audit

Scope covers the working tree, including local launcher edits. The default campaign comes from `configs/paper_v2/registry.yaml`. B numbers refer to the older experiment matrix. Paths below are relative to `system/flcore` unless specified. A mechanism check establishes only the behavior named in the row. No accuracy reproduction, GPU training or independent verification of author repositories was performed.

## Repair status

The findings after the divider describe the **pre-repair** code. File locations there refer to that version. The current changes address the following issues.

| Scope | Change and remaining assumptions |
|---|---|
| CAN and LANDER | Keep partial batches of at least two and skip singletons for batch normalization. CAN counts actual profiling steps. LANDER revision 3 follows the [released implementation](https://github.com/tmtuan1307/LANDER/blob/44d7acc103e4402c7f26348808d2febddf98a860/methods/lander.py) for the batch MSE hinge, cumulative class counts, agreement gate and LTC-weighted student MSE. The paper launcher uses fresh SGD with momentum 0.9 and weight decay 0.0005 each round. The starting learning rate is 0.04 with a per-task cosine schedule for CIFAR and milestones 50 and 75 for ImageNet. The 20-round tasks never reach those milestones. The shared protocol retains sample-weighted aggregation and the CIFAR-style generator for 64×64 inputs. The shard table below measures the old loader. |
| FedCBDR, FEAT-F and CLIF-F | Use a fixed number of replacement draws, compact repeats and apply multiplicity times the sampling correction to per-row CE, normalized within each group. This is an interpretation of sampling-matrix scaling for CE. The simulator still has access to unmasked features. |
| FeDMRA | Redistribute clipped quotas within feasible bounds, including zero-score clients. |
| FedAvg, FedProx, FedNova and FedLwF | Refresh shards and labels at task boundaries. Construct each participant once. Normalize FedNova by accepted local step counts, which assumes plain SGD. Restrict LwF distillation to prior class IDs. |
| Re-Fed+, FedSSI and GLFC | Restore gradient-based cache scoring and replay, surrogate importance updates, and exemplar replay with gradient-based proxy reconstruction respectively. GLFC uses known synchronous task boundaries. These are adaptations. |
| FedDGR and Coplay | Fix aggregation, optimizer binding and previous-task replay. Both produced identical model and RNG digests in the bounded test. Treat them as one comparison pending a distinct Coplay specification. |
| AF-FCL, TARGET and MFCL | Remove hardcoded CUDA calls on the AF-FCL path. Advance TARGET replay and respect synthesis budgets. Restore MFCL generator training across boundaries and correct entropy and batch-statistic losses. |
| FedCIL | Separate client GANs, consolidate generated samples and evaluate the critic classifier. Limited to CIFAR here. |
| FedAS, FedALA, FedDBE and STGM | Refresh tasks, guard Fisher weighting and adaptive initialization, and use actual STGM participants. FedALA warns at a configurable cap of 100 initialization epochs. |
| FedL2P | Require VitL2P and a prompt pool. Freeze backbone and train prompt keys via the pull objective. Set l2p_backbone_path to compatible pretrained weights for a paper comparison. The historical ResNet fixture is incompatible. |
| FedWeIT | Implement [Eqs. 1–2 and Algorithm 1](https://proceedings.mlr.press/v139/yoon21b/yoon21b.pdf) with the repository's LeNet dimensions, masked base uploads, retroactive adaptation and sampled peer knowledge. Evaluation uses task IDs and private heads with global label indices. Dense tensors simulate sparse communication. Memory and communication costs at full scale remain unverified. |

The v1 launcher templates are restored and use the configured dataset root. The v2 registry adds baseline_revision 3 for LANDER and 2 for CAN, FedCBDR, FEAT-F and CLIF. Rerun affected comparisons with new outputs. Keep historical results separate. Unchanged methods retain the verification limits listed below.

### Checks after repair

Run from the repository root.

```bash
OMP_NUM_THREADS=1 envs/feddms/bin/python -m pytest -q tests --ignore=tests/test_baseline_pinning.py --ignore=tests/test_legacy_protocol.py
```

The broad CPU run passed 285 tests before adding the FedWeIT regression. Both failures in test_feddms_parity.py also failed on a clean archive of 45336134 with the same first-round client model, Adam and global model mismatch. A separate run passed the new transfer test and nine launcher and manifest checks. Historical pins were left unchanged. The two excluded suites were not validated end to end.

Additional miniature CPU runs used reduced generation and optimization budgets. FedWeIT completed four tasks. The FedL2P backward probe checked prompt-key and frozen-backbone gradients only. Pretrained weight loading, full training budgets and published accuracies remain unverified.

---

# Original findings before repair

## Shared protocol issue affecting CAN and LANDER

Run `envs/feddms/bin/python scripts/audit_baseline_shards.py` from the project root. The check reconstructs the three seeds, verifies both methods' class-order and training-assignment hashes, and checks batch sizes. Counts below use 20 clients × 5 tasks × 3 seeds per setting.

| Setting | Empty shards | Nonempty shards below one batch |
|---|---:|---:|
| CIFAR-10 Dirichlet 0.1 | 66 | 98 |
| CIFAR-10 Dirichlet 0.5 | 0 | 37 |
| CIFAR-100 Dirichlet 0.1 | 0 | 12 |
| Other six dataset and partition combinations | 0 | 0 |

`clients/clientbase.py:194` drops the last incomplete batch. CAN and LANDER iterate this loader directly. With 1–63 examples and batch size 64 there is no local optimizer step, even when replay is available. CAN can also count profiling iterations without taking a step. The server still assigns nonempty shards aggregation weight by dataset length. Exemplar methods construct a joint loader retaining partial batches, skipping singletons. UniformReplay uses the separate GenReplay loader. This is a comparison confound. The counts measure exposure, not an accuracy effect.

Prioritize aligning partial-batch handling, explicitly defining singleton and empty-shard behavior, then recording actual updates and aggregation weights. Retain original results separately and rerun affected comparisons after changes.

## Default paper campaign

| Method | Finding | Implication |
|---|---|---|
| [CLIF-F](https://proceedings.mlr.press/v306/qi26n.html) | Sections 3.3–3.4 specify a fixed number of replacement draws and sampling-matrix scaling. In `servers/server_exemplar.py:255–278` the global and uploaded views use max fusion, but sampling stops at a distinct count. A small shard simply contributes every row once. The cache expands multiplicities with repeat_interleave and uses plain CE. | Report as an adaptation. For a target of two and draws A,A,B, the paper's first two draws contain one distinct item. This implementation stores three entries. Compare draw counts, distinct rows and optimizer steps. Section 3.4's matrix scaling is absent. Its direct translation to CE needs justification. |
| [FedCBDR](https://papers.neurips.cc/paper_files/paper/2025/file/d611d06e3207330555fbc10810e70163-Paper-Conference.pdf) | `servers/server_exemplar.py:116–165,184–207` computes global leverage scores, caps client occupancy, samples until the distinct quota and drops multiplicities. The selected rows carry no section 4.1 sampling correction of 1/sqrt(n_s p_x). The old/new temperature and loss split has a known-answer test. | Disclose the sampling change. The correction is distinct from task-wise loss weighting. The simulation also accesses unmasked features, so numerical equivalence of leverage scores does not establish the paper's privacy protocol. |
| [FEAT-F](https://arxiv.org/pdf/2604.08617) | `clients/client_exemplar.py` implements ETF centering, class-balanced row KL, tail energy averages and inference correction. `servers/server_exemplar.py:234–244` weights uploaded statistics by tail count. The F variant inherits the FedCBDR sampler. | Partial match. Scale 16 and the separate shuffled tail pass are implementation choices. EMA depends on batch order. The divisor follows the group-size-minus-one convention even though a proper subset of ETF columns can have full column rank. |
| [LANDER](https://arxiv.org/pdf/2403.14101) | `clients/client_lander.py:25–37` uses a batch hinge and seen-class count. `servers/server_lander.py:226–228,260` gates on agreement and weights feature MSE. These are documented release choices in `configs/paper_v2/baselines.yaml` differing from equations 3, 7, 12 and 14. | Label as release-adapted. For two per-sample errors 0 and 2r, the batch hinge returns zero while averaging individual hinges gives r/2. Test both gate directions before changing existing runs. |
| [CAN](https://proceedings.mlr.press/v267/rong25a.html) | `servers/server_can.py` scores class experts and combines navigation CE with gated negative KL. `clients/client_can.py` profiles old tasks and allocates replay inversely to accuracy, consistent with section 4.3. | No clear contradiction found in those steps. Synthetic profiling data and the reference model training schedule are assumptions. Check whether profiling on held-out synthetic rows changes allocations. |
| UniformReplay | Internal V2-F00 uses uniform assignment and whole-head FedAvg. The active loss mask differs from G01's seen-class mask in `configs/feddms_v2/methods.yaml`. | Use the cell ID in comparisons. This is an internal control. |

## Legacy paths with concrete problems

* **[FedProx](https://proceedings.mlsys.org/paper_files/paper/2020/file/1f5fe83998a09396ebe6477d9475ba0c-Paper.pdf) and [FedNova](https://arxiv.org/abs/2007.07481)** inherit the FedAvg constructor, which adds K ordinary clients at `servers/serveravg.py:19`. The subclasses add another K at `serverfedprox.py:8` and `serverfednova.py:11`. The base helper appends at `serverbase.py:434` and selection samples the object list. This permits duplicate IDs and ordinary updates without the proximal penalty. Construct the intended client type once and assert K distinct IDs and K objects.
* **FedNova** also uses epochs at `servers/serverfednova.py:29` despite `clients/clientfednova.py:33` recording actual steps. For equal sample weights and 1 versus 3 plain SGD steps, the expected coefficients on the two deltas are 1 and 1/3. Equal epochs give 1/2 and 1/2. Use accepted uploads and solver-specific normalization.
* **[FedLwF](https://arxiv.org/abs/1606.09282) B02** snapshots the full fixed classifier. `clients/clientFedLwF.py:38,72–88` computes an old count but uses the entire teacher width for KL. This includes future classes. Gather previous global class IDs on both sides before softmax. Perturbing a future logit should leave KD invariant.
* **[L2P](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Learning_To_Prompt_for_Continual_Learning_CVPR_2022_paper.pdf) under FedL2P** uses prompt retrieval. `trainmodel/vit_prompt_l2p.py:135–142,596–613` computes the pull statistic but drops it. The client optimizes CE alone and `servers/serverl2p.py:21–24` enables gradients in both branches. A CPU backward probe on Prompt(embed_dim=8) with a summed prompted embedding gave a nonzero prompt gradient and no prompt-key gradient. Verify the client backbone is frozen and add the key objective if claiming L2P.

## Other paths and extent of verification

| Method | Evidence and unresolved questions |
|---|---|
| [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a) and B01 | Separate entry points. B01 runs GenReplay with replay disabled. Legacy client selection and aggregation need independent unequal-shard checks. |
| B03 | Internal generator replay plus consolidation KD. No external paper target. |
| [AF-FCL](https://proceedings.iclr.cc/paper_files/paper/2024/hash/dd1810bba6fd3d8b7a6f4aa7c263c591-Abstract-Conference.html) B04 | PreciseFCL routes to the flow model. The historical tiny-world fixture expects RuntimeError. A passing pin cannot establish working flow replay. |
| [DGR](https://arxiv.org/abs/1705.08690) B05 and Coplay | Both client files cite DGR and use class-conditioned generation. FedDGR defines soft teacher KL but its client generator remains unset. Both fail the aggregation probe below. Coplay's historical fixture expects AttributeError. |
| [TARGET](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhang_TARGET_Federated_Class-Continual_Learning_via_Exemplar-Free_Distillation_ICCV_2023_paper.pdf) B06 | Real CE plus synthetic KD is present. The client restarts the shuffled synthetic iterator every batch. Replay coverage and server synthesis fidelity remain unverified. |
| [MFCL](https://github.com/SaraBabakN/MFCL-NeurIPS23) B08 | Server generator, label mapping and old-head projected feature KD present. Verify squared norm reduction versus batch size. Slow CPU test skipped. |
| [FeDMRA](https://arxiv.org/abs/2603.28455) B10 | Two-stage allocation and head gradient norms present. Clipping after allocation can change the total budget. Log realized totals. |
| [ReSCENE](https://arxiv.org/abs/2609.38833) B11 | Distribution matching and temporal herding present. Surrogates start from real images by default. Check disclosure of what leaves clients. |
| [PRO and PRO-MAX](https://arxiv.org/abs/2606.15695) B12a/b | Base memory and optional transport have tests. Shared self-supervised warm-up is optional. Confirm its setting when comparing reported accuracy. |
| [FedALA](https://ojs.aaai.org/index.php/AAAI/article/download/26330/26102) | Server broadcast invokes local adaptive initialization. Layer selection and convergence remain unverified. |
| [FedAS](https://mlanthology.org/cvpr/2024/yang2024cvpr-fedas/) | Prototype alignment and Fisher-trace weighting present. Check the zero-trace denominator in `servers/serveras.py:43–58`. |
| [FedDBE](https://papers.neurips.cc/paper_files/paper/2023/hash/2e0d3c6ad1a4d85bef3cfe63af58bc76-Abstract-Conference.html) | Running-mean penalty present. Personalized representation and evaluation parity remain unverified. |
| [FedWeIT](https://proceedings.mlr.press/v139/yoon21b.html) | Task-specific parameters, sparsity and approximation terms present. Inter-client knowledge transfer and pruning remain unverified. |
| [FedCIL](https://openreview.net/references/pdf?id=UkJJfSEEG) | Generator and critic averaging and local alignment exist. Verify consolidation before use. `servers/serverfedcil.py:357` passes noise as x to train_a_batch. |
| FedSTGM | Server switches between stgm_high and ordinary aggregation based on sgm. No unambiguous publication identified. Coplay also needs an authoritative citation. |

## Additional blocking defects in the legacy paths

* **FedDGR and Coplay** override receive_models and collect all clients without filling uploaded_weights. The base aggregator zeroes the new model and iterates over an empty zip. With two one-parameter clients holding 2 and 4, both actual server methods produced 0 instead of the equal-weight mean 3. After aggregation, the original Adam parameter was also a different object from the current global parameter. See `servers/serverbase.py:576–584`, `serverdgr.py:191,476–528` and `servercoplay.py:190,464–516`. Also, neither server calls the client's set_generator. FedDGR returns no replay samples when the generator is absent. Verify nonzero classifier updates and actual replay counts before using B05.
* **[GLFC](https://openaccess.thecvf.com/content/CVPR2022/papers/Dong_Federated_Class-Incremental_Learning_CVPR_2022_paper.pdf)** has empty memory update and proxy reconstruction branches at `clients/clientGLFC.py:122–140` and `servers/serverGLFC.py:108–123`. The client discards prototype gradients and the server falls back to its current model.
* **[FedSSI](https://proceedings.mlr.press/v267/li25cq.html)** computes param_contrib but never populates param_importance. The penalty at `clients/clientssi.py:112` always defaults to unit weights. Verify that differing surrogate histories actually change the penalty.
* **[Re-Fed+](https://pubmed.ncbi.nlm.nih.gov/40095835/)** disables PIM pretraining, omits round_num when calling train and passes a model to a cache routine expecting a loader. Empty importance scores make it return early. The historical loader also treats class IDs as input-label pairs. See `servers/serverrefedplus.py:96–123` and `clients/clientrefedplus.py:143–160,185–189,249–276`. Verify nonempty replay after the first boundary.

## Verification

The focused CPU suite passed 147 tests with 22 warnings. Reproduce with the following command.

```bash
OMP_NUM_THREADS=1 envs/feddms/bin/python -m pytest -q tests/test_{can,lander,reference_baselines,paper_v2,pro,feddms_v2}.py
```

The separate historical checks compare model and RNG hashes or recorded exception types. FedAvg and FedALA independently showed changed model hashes with matching RNG hashes. FedAvg also failed with the default thread setting. The cause remains unresolved. No fixtures were regenerated. The broader run was interrupted during the slow FedDGR protocol check. A passing historical check is insufficient evidence of paper fidelity.
