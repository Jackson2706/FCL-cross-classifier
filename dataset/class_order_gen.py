import argparse
import os

import numpy as np


def generate_unique_permutations_flat(client_num=100, classes=10, duplicate=20, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    array = np.zeros((client_num, duplicate * classes), dtype=int)
    used_permutations = set()

    for i in range(client_num):
        while True:
            perm = tuple(np.random.permutation(classes))
            if perm not in used_permutations:
                used_permutations.add(perm)
                break
        
        # Lặp lại permutation 10 lần cho client i
        repeated_perm = np.tile(perm, duplicate)
        array[i] = repeated_perm
    
    return array


def generate_class_orders(client_num, classes, duplicate, seed, out_path):
    """Generate a per-client unique class-permutation array and save it to out_path.

    Returns the generated numpy array. Deterministic given seed.
    """
    array = generate_unique_permutations_flat(
        client_num, classes, duplicate, seed
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.save(out_path, array)
    return array


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate per-client class orders.")
    parser.add_argument("--client_num", type=int, default=100)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--duplicate", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", required=True)
    cli_args = parser.parse_args()

    generated = generate_class_orders(
        cli_args.client_num,
        cli_args.classes,
        cli_args.duplicate,
        cli_args.seed,
        cli_args.out,
    )
    print(generated.shape)
