#!/usr/bin/env python3
"""Build an immutable FCL protocol: task groups, client orders, sample allocation.

Outputs (``--out-dir``):
  class_order.npy   (K, C) int: client k's classes, task groups concatenated in
                    k's group order (the loader slices ``cpt`` per task).
  train_assign.npy  (C, n_train) int: owning client of every training image of
                    every class (index into the first n_train rows of <c>.npy).
  protocol.json     settings, RNG seeds, sha256 of both arrays, measured counts.

Task groups are fixed for all clients; each client sees them in its own
permutation (unique while K <= T!).  ``order=shared`` gives every client the
same group order (auxiliary globally-sequential protocol).

Allocation per class c, all clients:
  iid       a seeded permutation of the n_train images split by np.array_split.
  dirichlet p_c ~ Dirichlet(alpha * 1_K); counts = floor(p_c * n) plus one extra
            image to the clients with the largest fractional parts until the
            counts sum to n (ties by client id); zero counts are allowed.
Test images are not allocated here; the loader keeps balanced test shards.
"""

import argparse
import hashlib
import itertools
import json
import os

import numpy as np


def _sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def largest_remainder_counts(p, n):
    raw = p * n
    counts = np.floor(raw).astype(np.int64)
    remainder = int(n - counts.sum())
    order = sorted(range(len(p)), key=lambda k: (-(raw[k] - counts[k]), k))
    for k in order[:remainder]:
        counts[k] += 1
    assert counts.sum() == n
    return counts


def build(num_clients, num_classes, num_tasks, n_train, allocation, alpha, seed, order):
    if num_classes % num_tasks:
        raise ValueError("num_classes must be divisible by num_tasks")
    # Independent streams so changing the allocation never changes the order.
    group_rng, order_rng, alloc_rng = (
        np.random.default_rng([seed, stream]) for stream in (0, 1, 2)
    )
    groups = group_rng.permutation(num_classes).reshape(num_tasks, -1)
    if order == "shared":
        perms = [tuple(range(num_tasks))] * num_clients
    else:
        all_perms = list(itertools.permutations(range(num_tasks)))
        unique = num_clients <= len(all_perms)
        picks = order_rng.choice(len(all_perms), num_clients, replace=not unique)
        perms = [all_perms[i] for i in picks]
    class_order = np.stack([np.concatenate([groups[g] for g in perm]) for perm in perms])

    assign = np.empty((num_classes, n_train), dtype=np.int64)
    for c in range(num_classes):
        images = alloc_rng.permutation(n_train)
        if allocation == "iid":
            for k, shard in enumerate(np.array_split(images, num_clients)):
                assign[c, shard] = k
        elif allocation == "dirichlet":
            counts = largest_remainder_counts(
                alloc_rng.dirichlet(alpha * np.ones(num_clients)), n_train
            )
            assign[c, images] = np.repeat(np.arange(num_clients), counts)
        else:
            raise ValueError(allocation)

    counts = np.stack([(assign == k).sum(axis=1) for k in range(num_clients)])  # (K, C)
    per_client_task = [
        [int(counts[k, class_order[k, t * (num_classes // num_tasks):(t + 1) * (num_classes // num_tasks)]].sum())
         for t in range(num_tasks)]
        for k in range(num_clients)
    ]
    meta = {
        "num_clients": num_clients, "num_classes": num_classes, "num_tasks": num_tasks,
        "n_train_per_class": n_train, "allocation": allocation,
        "alpha": alpha if allocation == "dirichlet" else None, "seed": seed, "order": order,
        "rng": "numpy default_rng([seed, stream]); stream 0 groups, 1 client orders, 2 allocation",
        "task_groups": groups.tolist(), "client_group_orders": [list(p) for p in perms],
        "sha256_class_order": _sha(class_order), "sha256_train_assign": _sha(assign),
        "measured": {
            "zero_count_client_class_pairs": int((counts == 0).sum()),
            "min_class_count_per_client": int(counts.min()), "max_class_count_per_client": int(counts.max()),
            "per_client_task_train_samples": per_client_task,
            "min_client_task_samples": int(np.min(per_client_task)),
            "max_client_task_samples": int(np.max(per_client_task)),
        },
    }
    return class_order, assign, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--num-tasks", type=int, default=5)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--allocation", choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--order", choices=["client_specific", "shared"], default="client_specific")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.allocation == "dirichlet" and not args.alpha:
        parser.error("--alpha is required for dirichlet")
    class_order, assign, meta = build(
        args.num_clients, args.num_classes, args.num_tasks, args.n_train,
        args.allocation, args.alpha, args.seed, args.order,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "class_order.npy"), class_order)
    np.save(os.path.join(args.out_dir, "train_assign.npy"), assign)
    with open(os.path.join(args.out_dir, "protocol.json"), "w") as handle:
        json.dump(meta, handle, indent=1)
    print(json.dumps({k: meta[k] for k in ("sha256_class_order", "sha256_train_assign")}),
          json.dumps({k: v for k, v in meta["measured"].items() if k != "per_client_task_train_samples"}))


if __name__ == "__main__":
    main()
