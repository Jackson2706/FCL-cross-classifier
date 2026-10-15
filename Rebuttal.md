Official Review of Submission20240 by Reviewer FFkz
Official Reviewby Reviewer FFkz29 Jun 2026, 18:53 (modified: 23 Jul 2026, 22:27)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer FFkzRevisions
Summary:
The paper produces FEDRUA a generative replay framework on the server side for heterogeneous federated continual learning. In the setting considered the clients vary in the classes they observe and when they progress through the tasks. The server side generator is updated at each task boundary via 1) uncertainty aware cross client distillation and 2) adversarial synthetic replay which perturbs on manifold synthetic samples to harden decision boundaries. There is a drift analysis and empirical results are shown over different datasets.

Contribution Type: General: Most submissions will fall into this type.
Strengths And Weaknesses:
Strengths:

Compared to previous works with generative-replay FCL work implicitly assumes synchronized clients , this paper evaluates and build the algorithms for misaligned task histories -- a more realistic setting

Uncertainty weighing to resolve unreliable image generation and density-gated adversarial replay to address decision boundary are good design choices.

The empirical study is quite excellent. Sufficient datasets and baselines with upto 200 clients shows excellent and broad empirical coverage.

Weaknesses:

While the breadth of empirical evaluation is strong the depth could be investigated more deeply: there is per group synchrony and task variations among groups is also less.

If only one client sees the class the solution to manage consensus needs more better explanation.

It is fine that the models are trained from scratch but it begs the question that why all experiments have that? Could we test on pretraind models and see if the conclusions hold.

Quality: 3: good
Clarity: 3: good
Significance: 3: good
Originality: 3: good
Questions:
Could the experimental evaluation be moved beyond ResNet 18?
Limitations:
I have discussed this in the questions and weakness

Rating: 3: Borderline reject: Technically solid paper where reasons to reject, e.g., limited evaluation, outweigh reasons to accept, e.g., good evaluation. Please use sparingly.
Confidence: 3: You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Ethical Concerns: NO or VERY MINOR ethics concerns only
Paper Formatting Concerns:
No issues

Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes
Official Review of Submission20240 by Reviewer om4P
Official Reviewby Reviewer om4P26 Jun 2026, 12:16 (modified: 23 Jul 2026, 22:27)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer om4PRevisions
Summary:
The authors propose FEDRUA, a framework for heterogenous federated continual learning. In the problem setting, we have clients observing data with different class subsets across time, so there is both spatial and temporal heterogenity. The server maintains a classifier model and a generator model (to support server-side replay) The proposed solution is two mechanisms. First, there is an uncertainity based weight assignment to each data sample from the fake distribution (output of generator), i.e if client classifiers all agree on a data point, it is weighted more than a data point that clients do not agree on. Second, there is an adversarial perturbation added to the fake image to strengthen the classifier boundary learnt. They provide theoretical bounds showing their distillation loss directly minimizes aggregation drift, framing the uncertainty weighting as a variance-reduction technique. Experiments are conducted on CIFAR-10,100, Imagenet-1K etc

Contribution type: Although the authors have mentioned the main contribution type is Theory, the paper's primary strength seems to be its overall system design and experimentation. The paper has proofs to support the overall idea and the intuition behind the loss function, but I do not see mathematical novelty that is needed to be classified as Theory according to Neurips guidelines (https://neurips.cc/Conferences/2026/ReviewerGuidelines). For the below review, I have reviewed the paper as a general submission.

Contribution Type: General: Most submissions will fall into this type.
Strengths And Weaknesses:
Strengths: The paper main originality is to identify two clear failure modes in generative replay, that 1) synthetic samples in regions of high client disagreement are poor training samples and induce noisy gradients and 2) distribution matching alone does not maintain the decision boundaries. The mathematical proofs provided also validate these intuitive ideas clearly. Each loss term maps to a specific term in the generalization bound, and the paper makes this mapping explicit. The experiment design is also neatly presented, the authors conduct systematic evaluation with different dirichlet concentrations and scale to around 200 clients. Ablation studies are also provided that highlights the impact of each proposd component.

Weakness: I have already highlighted my concern about the contribution type. There are also lots of assumptions made such as strong convexity assumptions. The bounds provided also do not give any interesting insights apart from validating the intuition behind the ideas. For instance, the claim that aggregation drift is bounded by KL divergence between client and global predictions is not a strong theoretical contribution. On the experimentation side, for BWT, the paper does not make it clear how the baseline is calculated, is it before the server trains the generator and classifier or after? Also is the test set global or per-client? These answers are required to understand the true impact of the positive BWT impact. Apart from these, while the paper provides examples of medical and financial institutions, there is no privacy discussion provided here, as we are transmitting full classifier parameters and bn stats.

Quality: 3: good
Clarity: 3: good
Significance: 4: excellent
Originality: 3: good
Questions:
Do you see any privacy risks as we are transmitting classifier parameters and bn statistics?
For BWT, at what point is the reference point measured, is it after the local client training, or after FedAvg or after server training? Could you provide BWT per task?
Could you share the generated images or scores such as FID/Inception score? I wonder how stable the generator training is, considering the training signal is pretty noisy.
(Practical application question) How does this framework handle client dropout, wouldnt the server lose a critic for the class?
Limitations:
Yes, in appendix.

Rating: 4: Borderline accept: Technically solid paper where reasons to accept outweigh reasons to reject, e.g., limited evaluation. Please use sparingly.
Confidence: 4: You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
Ethical Concerns: NO or VERY MINOR ethics concerns only
Paper Formatting Concerns:
No concerns

Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes
Official Review of Submission20240 by Reviewer KXHE
Official Reviewby Reviewer KXHE15 Jun 2026, 19:12 (modified: 23 Jul 2026, 22:27)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer KXHERevisions
Summary:
This paper proposes FEDRUA, a heterogeneous federated continual learning framework with three components: (1) uncertainty-aware cross-client distillation-downweighting synthetic samples that cause high classifier disagreement; (2) boundary-preserving adversarial replay-applying density-gated FGSM perturbations to harden decision boundaries; and (3) server-side generator-classifier co-training-consolidating global knowledge without client-side generators.

Contribution Type: General: Most submissions will fall into this type.
Strengths And Weaknesses:
Strengths 1. The uncertainty-aware distillation effectively downweights conflicting client predictions, which is validated by the ablation in Table 6. 2. Centralizing the generator on the server removes local training overhead, a practical advantage for cross-silo FL. 3. Extensive benchmarks (CIFAR-100, ImageNet-1K, Camelyon17) and multiple heterogeneity settings show consistent gains over strong baselines. 4. The theoretical analysis links the distillation loss to aggregation drift, providing a clear motivation for the design.

Weaknesses 1. The performance gain on ImageNet-1K is marginal: +0.3% over DGR-FCL and +0.58% over TARGET, raising questions about practical significance. 2. Scalability is only tested up to 200 clients with full participation; partial participation and larger client pools are not evaluated. 3. The generator itself may forget old classes, but no analysis or metric tracks generator forgetting over tasks. 4. The BN-based generator training borrows heavily from DeepInversion/DAFL; a direct comparison against a simpler baseline (e.g., BN-matching only) is missing. 5. Training the generator requires forwarding synthetic samples through all client models per epoch, leading to high computational cost when K is large. 6. The paper claims task-balance via replay but does not discuss plasticity-stability trade-offs or adapt the real-to-synthetic ratio across tasks.

Quality: 2: not good
Clarity: 2: not good
Significance: 2: not good
Originality: 3: good
Questions:
Key Questions for Authors： 1. The absolute improvements over DGR-FCL (0.3%) and TARGET (0.58%) are very small. Can you clarify whether these gains are practically meaningful given the added server-side complexity? 2. Your experiments use full client participation with up to 200 clients. How would FEDRUA behave under partial participation (e.g., 10% sampling per round) or with thousands of clients? 3. You do not measure or regularize the generator’s own forgetting over tasks. Could the generator gradually lose the ability to synthesize samples from earlier classes, and how would the framework detect or prevent this? 4. The BN-matching loss is similar to DeepInversion/DAFL. Could you provide a direct baseline using only LBN to isolate the contribution of your distillation terms? 5. Training the generator requires forwarding every synthetic batch through all client models each epoch. Have you analyzed the complexity or runtime when K becomes large (e.g., 500 or 1000)? 6. You state that replay balances stability and plasticity, but no analysis is given on how the fixed real-to-synthetic ratio (1:1) behaves under different task lengths or orders. Would an adaptive ratio be beneficial? 7. Boundary-preserving mechanism is FGSM adversarial training with a density gate. What distinguishes it from standard adversarial training beyond the gating condition?

Limitations:
Gains on ImageNet are marginal. Generator forgetting over tasks is not monitored, and training the generator requires forwarding samples through all client models each epoch, incurring high cost for large client pools. The BNbased generator training heavily borrows from DeepInversion/DAFL, and a direct BNonly baseline is missing. The fixed 1:1 realtosynthetic ratio is not analyzed across varying task lengths. The boundarypreserving mechanism is essentially FGSM adversarial training with a density gate, offering limited novelty.

Rating: 2: Reject: For instance, a paper with technical flaws, weak evaluation, inadequate reproducibility and incompletely addressed ethical considerations.
Confidence: 4: You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
Ethical Concerns: NO or VERY MINOR ethics concerns only
Paper Formatting Concerns:
No

Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes