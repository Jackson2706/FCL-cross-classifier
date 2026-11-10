# Response to reviewers — DRAFT for author revision (ICLR 2027, submission 44312)

Status: drafted from recorded runs on 2026-11-10; not yet fact-checked by a second agent (blocked on this host).
Every number below comes from `generated/results.md` (100 runs, protocol `fedrua_corrected_v1`, 5 seeds per cell).
Brackets `[AUTHORS: …]` mark content only the authors can supply: related-work comparisons, manuscript edits,
and decisions about claims. **Read the "Decisions for the authors" box before using any of this text.**

> **Decisions for the authors**
> 1. The audit found that, in the released code, server classifier replay never updated the evaluated classifier
>    (stale optimizer after aggregation; reproduced by execution). Disclosing this is necessary for honesty and
>    reproducibility, and it changes how the submitted ablations can be read.
> 2. The controlled ablations do not support three components named in the title/abstract as implemented: the
>    feature-gated adversarial term, JS reliability weighting, and server classifier replay. They are neutral or
>    harmful in our runs. They do support real-data eligibility for teacher selection and local generative replay.
>    The response below reports this as measured. The contribution statement will likely need narrowing.
> 3. Table 1, the ImageNet margin, and the baseline comparisons were not re-run (historical artifacts are missing
>    and the baselines are unverified). The text claims nothing new about them.

---

## General response (all reviewers)

We thank the reviewers for detailed and constructive reviews. In response we audited the released code, fixed the
defects we found, defined a versioned reference protocol, and ran 100 new controlled runs. Three points apply to
several reviews.

**1. Reproducibility and a code defect (jUJM W2, Q1).** The submitted Table 1 cannot be tied to a specific
configuration. The run records and client class-order files behind it are not in the release, and the canonical
YAML differs from Appendix E.4 in more than twenty settings (reconciliation table: CONFIGS.md). Auditing the code
also turned up a defect. Aggregation replaces the global model object every round, while the server classifier's
optimizer stayed bound to the initial object. Server-side classifier replay (and with it the reliability-weighted
clean loss and the gated FGSM term) therefore never changed the evaluated classifier. We confirmed this by
execution: after aggregation, 0 of the model's parameter tensors were in the optimizer, and a replay pass changed
parameters by exactly 0. A matched positive control changed them. Other deviations from the paper's description:
FGSM in normalized rather than pixel coordinates (≈2/255 instead of 8/255), a per-sample batch-median gate instead
of the described class-sub-batch 75th-percentile gate, BN buffers never transmitted, and the default data loader
giving every client the full class files rather than a partition. [AUTHORS: state whether the submitted numbers were
produced by this code path.]

**2. A corrected, versioned reference.** `fedrua_corrected_v1` implements the method as written in Section 3, with
these choices:
- Data: disjoint client partitions saved with hashes; IID or class-wise Dirichlet allocation; five fixed task
  groups with client-specific group orders.
- Server stage: JS reliability with the singleton fallback; class-sub-batch BN gate; pixel-space FGSM 8/255;
  separate real/replay losses; BN averaging.
- Fixes: fresh classifier optimizer at each consolidation.
- Budgets: the paper's "100 epochs" is undefined, so we fixed 500 generator steps and 10 replay epochs before
  seeing any outcome, for compute reasons.

Every run stores its resolved configuration, code hash, protocol hashes, and logs. The protocol differs from the
submission, so its absolute accuracies (CIFAR-100, IID: 26.98 ± 0.60%) are not comparable to Table 1. We use it
only for controlled within-protocol comparisons.

**3. Statistics.** Each contrast is paired by seed: seed *s* fixes the task groups, client orders, data allocation,
and initialization for every variant. We report mean paired differences, 95% t-intervals, and exact two-sided
sign-flip tests. With five pairs the smallest attainable sign-flip p is 0.0625. No contrast can reach p < 0.05
under this test, so we describe consistent directions rather than significance.

---

## Reviewer qjzy

**W1, Q1, Q3, Q4 — terminology and eligibility.**
- An *expert* is a client's uploaded classifier snapshot: the full local backbone and head, frozen at the server.
- *Class-conditioned supervision* means the generator receives a requested label y and only experts eligible for y
  supervise that sample.
- *Real-data eligibility* determines which teachers may speak about label y. A client is eligible if its real
  training history contains y. Synthetic replay never makes a client eligible.

Generated samples are screened separately, by the detached reliability weight and the feature gate. The two checks
answer different questions: eligibility asks "has this teacher ever seen real data of y?", and the sample weights
ask "do the eligible teachers agree on this generated image?". Eligibility is also the component our ablation
supports most clearly. Replacing eligible teachers by randomly drawn teachers of the same count lowered accuracy in
5/5 paired seeds in both settings:

| Setting | Mean paired difference | 95% t-CI |
|---|---|---|
| IID | −1.97 pp | [−3.02, −0.91] |
| Dirichlet α=0.1 | −4.37 pp | [−5.75, −2.99] |

[AUTHORS: unify these definitions in Sections 1 and 3.]

**W2 — novelty.** [AUTHORS: comparison with CAN, AF-FCL, FedCVAE, FedGTG from the cited papers.] Our new evidence
locates the measurable benefit in eligibility-scoped supervision and local replay, not in the adversarial or
reweighting components. We will narrow the contribution statement accordingly.

**W3 — small margins.** We agree the submitted margins over DGR-FCL (+0.88 CIFAR-100, +0.30 ImageNet) are too
small to support a superiority claim. We could not re-run the baselines under a verified protocol: the local DGR
adapter is a conditional-CNN replay method that has the same optimizer defect, not the cited diffusion method. We
will remove claims of superiority that rest on these margins. [AUTHORS: confirm.]

**W4 — non-IID robustness.** We added a strongly skewed allocation, class-wise Dirichlet α=0.1, where about 55% of
client–class pairs are empty. Accuracy drops from 26.98 ± 0.60% (IID) to 10.37 ± 0.97%. Under this skew the
mechanism controls behave differently from IID: uniform weights instead of JS weights give +1.96 pp (all experts)
and +2.46 pp (multi-expert only), positive in 5/5 pairs. We did not re-run baselines across α, so we cannot claim
relative robustness. We will restrict that claim.

**W5 — ablations.** We added isolated, single-switch controls with five paired seeds and reran in both settings.
Each control keeps the data, schedules, budgets and supported labels fixed. Paired accuracy differences against
the full reference (pp):

| Control | IID | Dirichlet α=0.1 |
|---|---|---|
| Uniform reliability (all branches) | −0.07 [−1.95, +1.81] | +1.96 [+0.06, +3.86] |
| Uniform multi-expert weights only | −0.19 [−1.98, +1.60] | +2.46 [+1.14, +3.78] |
| Singleton fallback neutral | −0.12 [−0.47, +0.22] | −0.32 [−1.21, +0.57] |
| Gate always open | −0.05 [−0.29, +0.18] | −0.40 [−1.14, +0.33] |
| Gate always closed (no adversarial term) | +1.69 [+0.64, +2.74] | +1.92 [+1.17, +2.67] |
| Random teachers, matched count | −1.97 [−3.02, −0.91] | −4.37 [−5.75, −2.99] |

Additional IID controls:
- Reliability replaced by its batch mean: +0.59 [+0.12, +1.06].
- Admission-matched random gate: +0.19 [−0.13, +0.50].
- Adversarial CE replaced by an extra clean CE under the same gate: +1.69 [+1.24, +2.14].

Two IID controls (uniform multi-expert weights, singleton neutral) are nearly inactive, because singleton classes
occur only at the first boundary and only for some seeds. In plain terms:
- **Eligibility helps:** it is needed in every pair.
- **The gated adversarial term does not help:** removing it, or swapping it for extra clean loss, raises accuracy
  in every pair.
- **JS reweighting does not help:** it brings no gain under IID and lowers accuracy under strong skew.

**Q2 — the feature gate.**
- **Input:** a clean generated class sub-batch X̂_y.
- **Operation:** the mean, over eligible experts, of each expert's BN-moment discrepancy on X̂_y, compared with a
  threshold τ fixed per boundary (75th percentile of the first clean batch).
- **Output:** a 0/1 admission that controls only the extra FGSM term; clean replay is never gated.

The released code used a different rule (see the general response). In the corrected reference, about 67% of
sub-batches were admitted at the first boundary. The gate controls above show that admitting all sub-batches or a
count-matched random subset changes accuracy by less than 0.5 pp, and that removing the adversarial term raises it.

**Q5 — the first round.** No replay is used at task 0, or before a generator exists. The first generator
consolidation happens at the end of the first stage, and local replay starts in stage 2 with the consolidated
generator. The gain from replay is measurable: switching local replay off lowers accuracy by −3.61 pp
[−4.36, −2.87] (5/5 pairs).

**Q6 — BN buffers and privacy.** The setting assumes a trusted server, and the method offers no formal privacy
guarantee. Uploaded weights and BN statistics are known inputs to feature-inversion attacks. We will state this in
the limitations. (In the released code the buffers were in fact never transmitted, a defect we fixed. The corrected
reference averages and broadcasts them.) [AUTHORS: revise the privacy wording.]

**Q7 — communication.** The question assumes real and synthetic data are shared. They are not: no raw or generated
images cross the network. Per round, each of K=20 clients uploads and downloads one classifier: 44,949,808 bytes
in fp32 (parameters 44,911,248, float BN buffers 38,400, integer counters 160). The generator, 22,893,444 bytes, is
downloaded only when its version changes, once per task boundary. These are logical tensor bytes; the simulator
uses no real network. We did not measure FedCIL or TARGET because their adapters are unverified. [AUTHORS: add
their payloads from the papers if available.]

**Q8 — backbones and DGR-FCL.** Not completed. A faithful DGR-FCL implementation is not available in the release,
and we will not present a substitute as DGR-FCL. We will restrict the backbone conclusions to the methods actually
compared.

---

## Reviewer xHuE

**W1 — differences from prior work.** See qjzy W2. [AUTHORS: comparison text.]

**W2 — shared errors and JS weights.** We agree: agreement does not imply correctness. If all eligible experts make
the same mistake, the JS weight is 1. A controlled fixture confirms this: identical incorrect teachers give JS = 0
and weight 1. The new ablations go further than the concern. Replacing the JS weights by 1 gives no measurable
change under IID (−0.07 pp) and higher accuracy under Dirichlet α=0.1 (+1.96 pp, 5/5 pairs). Keeping the relative
weights but matching their mean gives +0.59 pp. We will remove the claim that disagreement weighting improves
supervision and describe the weight as a heuristic. We have no independent ground truth for the correctness of
synthetic samples, so we do not report false-accept rates.

**W3 — mixed-class BN versus class sub-batches.** We agree the gate measures compatibility of feature statistics,
not semantic validity, and the class-conditional/marginal mismatch can reject good samples. Empirically the gate's
selectivity barely matters. Admitting every sub-batch (−0.05 pp IID, −0.40 pp α=0.1) and admitting a random subset
of the same size (+0.19 pp) are both close to the calibrated gate. The term it controls does not help: removing it
gives +1.69 / +1.92 pp. We will reword the gate's role and limits accordingly.

**W4 — locally versus globally historical classes.** This is correct for our protocol. With 20 clients and
client-specific orders over five groups, every class was already present at the first boundary, and real data for
each class stay resident somewhere throughout training. Forgetting therefore reflects replay and continued real
training together. Our replay-attribution controls separate the two replay paths:
- Local replay off: −3.61 pp, 5/5 pairs.
- Server classifier replay off: +1.96 pp, 5/5 pairs.
- Both off: +1.26 pp, 4/5 pairs.

So the gain from replay in this protocol comes from local replay. We did not run the auxiliary shared-order
protocol, in which classes disappear globally, so we make no claim about retention of globally retired classes.
[AUTHORS: clarify the protocol and the interpretation of forgetting.]

---

## Reviewer jUJM

**W2, Q1 — configuration provenance.** See general response, point 1. The historical Table 1 configuration cannot
be established from the released artifacts. CONFIGS.md reconciles the appendix, the released YAML, and what the
code actually executes, item by item; several YAML keys (`g_lr`, `nz`, `latent_dim`) are not read by the code at
all. For the new results we provide per-run manifests, resolved configs, protocol hashes, code snapshots, and the
script that generates every table. [AUTHORS: decide what to say about Table 1 and how to release the artifact.]

**W1, Q2 — the four requested ablations.** All four have been added, with five paired seeds in two allocations
(see the table under qjzy W5):
- **Uniform reliability:** no gain under IID; under α=0.1, uniform weights did better than JS weighting.
- **Singleton fallback removed (weight 1):** no measurable effect (−0.12, −0.32 pp).
- **Gate always open / always closed:** open makes no measurable difference; closed raises accuracy (+1.69, +1.92 pp).
- **Eligibility versus random selection with the same count:** eligibility is better (+1.97, +4.37 pp in its
  favour, 5/5 pairs).

In short, the named mechanisms now have prices, and the adversarial branch and the JS weighting have
non-positive value in this protocol.

**Q3 — 10 and 20 tasks.** We have no matched baselines at 10 or 20 tasks. Following the reviewer's second option,
we restrict the comparative claim to five tasks and present the longer-horizon numbers as FedRUA-only.

**W1, Q4 — the ImageNet margin and seed semantics.** We could not re-run ImageNet 64×64: the data and a verified
DGR-FCL were not available. We therefore withdraw the claim that the 0.30 pp ImageNet margin establishes an
improvement. As the reviewer notes, it is within one standard deviation and unpaired. Our new seeds have a defined
meaning: seed *s* fixes the task groups, client orders, data allocation, and initialization, shared by all variants
in a pair. [AUTHORS: state what the original five seeds varied, if known.]

**Q5 — FedCVAE.** [AUTHORS: verify the FedCVAE (NeurIPS 2023) method and state concrete differences, if any;
mention FedGTG as related work.]

**Q6 — byte payload.** See qjzy Q7. Classifier messages are 44.95 MB per client per round in each direction. The
generator adds 22.89 MB per client at each of the five versions. Coverage masks are label lists of at most 20
integers per task. The update-deviation factor is computed at the server and never transmitted.

**Future suggestions (CORE50/DomainNet, exemplar baseline, privacy).** Not run in this period. We will discuss the
privacy implications in the limitations.

---

## Proposed manuscript changes (summary)
1. Disclose the server-replay defect and the configuration reconciliation; replace unreproducible claims.
2. Report the controlled ablations (both allocations, five paired seeds) as the main mechanism evidence.
3. Narrow the contribution to eligibility-scoped supervision with local generative replay. Present the gate, JS
   reweighting, and adversarial replay as evaluated components that did not help in these runs.
4. Restrict comparative claims to five tasks and to the baselines actually compared; drop the ImageNet
   superiority claim.
5. Clarify the terminology, the first-round behaviour, the communication payload, and the trusted-server privacy
   scope.
