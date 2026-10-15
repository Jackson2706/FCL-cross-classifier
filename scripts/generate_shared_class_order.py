#!/usr/bin/env python3
"""Generate one auditable class order shared by every client.

The historical class-order artifact stores a different permutation per client,
so one stage can expose nearly the entire label space globally. This utility
creates the explicit shared-task protocol used by versioned corrective runs.
"""

import argparse
from pathlib import Path

import numpy as np


def shared_class_order(num_clients, num_classes, seed):
    if num_clients < 1 or num_classes < 1:
        raise ValueError("num_clients and num_classes must be positive")
    order = np.random.default_rng(seed).permutation(num_classes)
    return np.repeat(order[None, :], num_clients, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix = shared_class_order(
        args.num_clients, args.num_classes, args.seed
    )
    np.save(output, matrix)
    print(
        f"wrote {output} with shape {matrix.shape}, seed={args.seed}, "
        f"first10={matrix[0, :10].tolist()}"
    )


if __name__ == "__main__":
    main()
