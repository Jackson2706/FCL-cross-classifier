# FedDMS v2 — Data Protocol Specification

This is the data protocol for the FedDMS v2 paper. It describes what the code does. The evidence is in
`docs/FedDMS_V2_PRETRAINING_DATA_AUDIT.md` and `docs/data_audit/feddms_v2/`.

Setting: globally synchronized class-incremental tasks, statistically heterogeneous clients, one global model.
IID and non-IID differ **only** in how each class's training images are split across clients. The task schedule,
splits, preprocessing and evaluation are the same for every protocol and every method.

## 1. Datasets and splits

Each dataset is stored as per-class files `<root>/<c>.npy`: float32 in [0, 1], CHW. Each file holds the source
training images in source order, then the source test images. A sample's identity is **(class c, row r)**.

| Dataset | Source (verified hash) | Image | Classes | Train rows / class | Calibration rows / class | Test rows / class |
|---|---|---|---|---|---|---|
| CIFAR-10 | official python tarball, md5 `c58f30108f718f92721af3b95e74349a` | 3×32×32 | 10 | 0–4499 (4,500) | 4500–4999 (500) | 5000–5999 (1,000, official test) |
| CIFAR-100 | official python tarball, md5 `eb9058c3a382ffc7106e4002c42a8d85` | 3×32×32 | 100 (fine labels) | 0–449 (450) | 450–499 (50) | 500–599 (100, official test) |
| ImageNet-100 (64×64) | `huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64` rev `f12246fe…`; classes `default_rng(0).choice(1000, 100)`, sorted | 3×64×64 | 100 | 0–816 (817) | 817–907 (91) | 908–957 (50, ILSVRC validation) |

- **Training and calibration** rows both come from the source training split. They are disjoint row ranges.
- **Test** rows come from the source test or validation split.
- **ImageNet-100** keeps the first 908 training images of each class, in file order. 908 is the smallest
  per-class count among the selected classes, so every class has the same number. This is *not* the original
  ImageNet resolution or split size.
- **Calibration** rows are never training, replay, assignment or reconstruction data. They are used only for
  calibration diagnostics.
- **Test** rows are used only for evaluation.
- **Cross-split duplicates.** Distinct source images can have identical pixels: 14 groups across splits in
  CIFAR-100 and 3 in ImageNet-100 (0 in CIFAR-10). The official splits are kept as published; the groups are
  listed in `audit_stats.json`.
- Every data root has a `MANIFEST.json` holding a sha256 for every class file. The launcher refuses to start if the
  hash of `MANIFEST.json` differs from `configs/datasets/<ds>.yaml`, or if any class file differs from its
  `MANIFEST.json` digest.

## 2. Global task schedule

- **Class order.** One class permutation π = `default_rng([seed, 0]).permutation(C)`, cut into T = 5 equal tasks:
  C_new^t = {π_{tP}, …, π_{(t+1)P−1}} with P = C/T, zero-based t = 0…4. That gives P = 2 for CIFAR-10 and P = 20 for
  CIFAR-100 and ImageNet-100.
- **Shared by all clients.** `class_order.npy` holds K identical rows (`order: shared`), and `protocol.validate`
  refuses any other layout.
- **Seen classes.** C_seen^t = C_new^0 ∪ … ∪ C_new^t. Its size is 2, 4, 6, 8, 10 for CIFAR-10 and 20, 40, …, 100 for
  the other two datasets.
- **Same order for every protocol.** For a given seed the order is identical under IID, Dir 0.5 and Dir 0.1. It
  comes from RNG stream 0, which allocation never touches.
- **No future classes.** At task t, client k receives only rows of the classes in C_new^t. A client may hold
  zero rows of a class; the class still belongs to task t for everyone.

## 3. Client partition (K = 20)

Partitions are built separately for each class, using RNG stream 2 of `default_rng([seed, 2])` (`scripts/make_fcl_protocol.py`).

- **IID (stratified, balanced).** For each class, a seeded permutation of its training rows is split into K parts
  with `np.array_split`. Each client gets ⌊N_c/K⌋ or ⌈N_c/K⌉ rows of every class. The first r_c = N_c mod K
  clients get the extra row, for every class.
  - CIFAR-10: 225 rows per class for every client, so 450 per task.
  - CIFAR-100: 23 rows (clients 0–9) or 22 rows (clients 10–19).
  - ImageNet-100: 41 rows (clients 0–16) or 40 rows (clients 17–19).
  - Within a task, every client's label distribution equals the task's distribution exactly (TV = 0).
  - The deterministic remainder gives a small quantity skew: size CV 0.022 on CIFAR-100, 0.009 on ImageNet-100,
    0 on CIFAR-10.
- **Dirichlet(α), α ∈ {0.5, 0.1}.** For each class c: shuffle its N_c rows, draw one K-vector
  p_c ~ Dirichlet(α·1_K) over **clients**, then convert to integer counts by largest remainder (floor of N_c·p_c,
  then +1 to the largest fractional parts, ties to the lower client id). Every row is assigned exactly once.
  - There is **no** minimum-size conditioning, resampling, rebalancing, size cap or duplication.
  - Empty client-class pairs and empty client-tasks are kept.
  - The partition is the unconditioned Dirichlet model followed by rounding. Rounding moves each share by less
    than 1/N_c, so the concentration index moves by less than 2/N_c.
- **Label skew vs. quantity skew.** Class-wise Dirichlet creates both. They are reported separately: TV, JS and
  entropy for labels; size CV and empty clients for quantity.

## 4. Manifests and identity

- **Contents.** A protocol is the directory
  `outputs/feddms_v1_protocols/<ds>_T5_K20_shared_<iid|dir0.5|dir0.1>_n<n_train>_seed<s>/`, holding `class_order.npy`
  (K × C), `train_assign.npy` (C × n_train, owning client of every training row) and `protocol.json` (settings,
  seed, RNG streams, both array sha256s, measured counts).
- **Distinct names.** The directory name encodes the dataset, the protocol (with α), n_train and the seed.
- **Pinned hashes.** Every run config pins both array sha256s. `protocol.validate` recomputes them at startup and
  refuses a mismatch, so a manifest is never regenerated or swapped during training.
- **Same manifest for every method.** All 23 materialised method configs and every v2 cell use the same protocol
  directory and hashes for a given (dataset, protocol, seed).
- **Seeds.** The experiment seed s gives the class order (stream 0) and the partition (stream 2). Model
  initialisation and training use `seed_everything(s)`. v2 memory selection uses
  `default_rng([s, 7919, client, class, task])`, random assignment uses `[s, 31337, boundary]`, and replay draws
  use `SeedSequence([s, 7, client, round])`. Each stream is separate.
  - Shortcut: the class-order and partition seeds cannot be varied independently (both come from s). Add a
    separate seed if a study ever needs that.

## 5. What a client can see

| Phase | Data available to client k |
|---|---|
| Local training at task t | its own rows of C_new^t (D_k^t) and its private memory B_k^t (only classes the server assigned to it, S_k^t ⊆ C_old^t) |
| Task 0 | D_k^0 only: no memory, no replay, no KD |
| Boundary after task t | candidates P_k = B_k^t ∪ D_k^t (its own rows only); a class with no new exposure can only shrink; an evicted (class, row) never re-enters |
| Reconstruction (if on) | features of B_k,c (historical) and D_k,c (current) under the frozen global encoder in eval mode and the test transform |
| Evaluation | the framework's client-replica evaluation reads the client's own test shard (reporting only, never optimization); the primary metric is the server's evaluation of the global model |

- **Ownership checks.** A client's training rows are checked against `train_assign` when they are offered to
  memory.
- **No raw-data transfer.** Raw images never move between clients or to the server.
- **Simulator convention.** All clients run in one process. Data isolation comes from each client calling the
  reader with its own id, not from separate file access. The audit verifies these calls; it is not a security
  boundary.
- **Clients with no current data.** A client whose current batch has fewer than 2 rows skips the local update
  before any replay is drawn. Every v2 variant uses this rule.
  - A client with no successful optimizer step is left out of Stage I aggregation.
  - It still contributes reconstruction statistics from its memory, if it is finite.

## 6. Replay budget

- **Ratio.** Replay is 1:1. Each current batch of size b gets b replay items, drawn without replacement from a
  seeded permutation of the whole buffer. An item repeats only after the whole buffer has been drawn once.
- **Logging.** Per round the client logs `batches`, `steps`, `replay_draws` and `replay_repeats`, plus per-class
  memory occupancy. Memory occupancy and replay exposure are logged separately.
- **Matched across variants.** Uniform replay and FedDMS variants use the same local epochs, batch size, optimizer
  and replay ratio.

## 7. Preprocessing

- **Choice of transforms.** Transforms come from `PROTOCOL_DATASETS[dataset]` and do not depend on the protocol or
  the method.
- **Path.** Stored float [0, 1] → `ToPILImage` (uint8; exact, because source pixels are k/255) → train
  augmentation (RandomCrop with padding 4 at 32 px or 8 at 64 px, HorizontalFlip, ColorJitter brightness) or none
  for evaluation → `ToTensor` → `Normalize(mean, std)` once.
- **Statistics.** CIFAR-10 uses (0.4914, 0.4822, 0.4465) / (0.2470, 0.2435, 0.2616). CIFAR-100 uses
  (0.5071, 0.4867, 0.4408) / (0.2675, 0.2565, 0.2761). ImageNet-100 uses the ImageNet statistics.
- **Memory and replay.** Memory stores the raw rows. Replay applies the same train transform as current data.
- **Reconstruction** features use the deterministic test transform.

## 8. Evaluation

- **Primary metric (seen-masked).** Class-incremental accuracy of the **single global model** on the test rows of
  every seen task, with prediction ŷ = argmax over c ∈ C_seen^t. Unseen classes are excluded.
- **Where it is logged.** The shared evaluator (`global_eval.py`, used by every method) logs it as `acc_seen_masked`
  and `global_acc_matrix_{pre,post}_seen_masked.csv`, with summary values `final_average_accuracy_seen_masked` and
  `final_forgetting_seen_masked`. v2 logs it as `task_acc_seen`.
- **Secondary metric (all outputs).** The historical argmax over all C outputs (`acc`, `task_acc_all`) is still
  logged, so earlier results stay comparable.
- **Test set.** The test set of task t is the union of all clients' test shards. It covers every test row of the
  task's classes exactly once, and this is asserted.
- **No side effects.** Evaluation runs with isolated RNG and eval mode. It raises if a BN buffer changes.
- **No hyperparameter or variant selection uses test accuracy.**

## 9. Results that must not be pooled

- Results from the earlier heterogeneous-task (client-specific order) protocol are not comparable and must not be
  pooled with these.
- Results computed under the all-output metric must not be pooled with seen-masked results.
