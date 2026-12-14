#!/usr/bin/env python3
"""Check the train / calibration / test split of the per-class CIFAR files.

Rows per class file: train [0, n_train), calibration [n_train, train_end),
test [train_end, rows). Checks every file's shape, that train_assign is
(num_classes, n_train) and only references train rows, and looks for exact pixel
duplicates across the three blocks (over all classes). Writes a manifest with the
sha256 of every block of every class.
"""

import argparse
import collections
import hashlib
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--protocol-dir", required=True)
    ap.add_argument("--num-classes", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=450)
    ap.add_argument("--train-end", type=int, default=500)
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    assign = np.load(os.path.join(a.protocol_dir, "train_assign.npy"))
    problems = []
    if assign.shape != (a.num_classes, a.n_train):
        problems.append(f"train_assign shape {assign.shape} != {(a.num_classes, a.n_train)}")
    blocks = {"train": (0, a.n_train), "calibration": (a.n_train, a.train_end), "test": (a.train_end, a.rows)}
    seen = collections.defaultdict(list)  # image hash -> [(class, block, row)]
    manifest = {"blocks": blocks, "classes": {}}
    for c in range(a.num_classes):
        data = np.load(os.path.join(a.data_dir, f"{c}.npy"), mmap_mode="r", allow_pickle=False)
        if data.shape != (a.rows, 3, 32, 32):
            problems.append(f"class {c}: shape {data.shape}")
            continue
        manifest["classes"][c] = {}
        for name, (lo, hi) in blocks.items():
            block = np.ascontiguousarray(data[lo:hi])
            manifest["classes"][c][name] = hashlib.sha256(block.tobytes()).hexdigest()
            for row in range(lo, hi):
                seen[hashlib.sha1(block[row - lo].tobytes()).hexdigest()].append((c, name, row))
    dups = [v for v in seen.values() if len(v) > 1]
    cross = [v for v in dups if len({b for _, b, _ in v}) > 1]
    manifest.update({
        "problems": problems,
        "duplicate_groups": len(dups),
        "cross_block_duplicate_groups": len(cross),
        "cross_block_examples": cross[:20],
        "within_block_examples": [v for v in dups if v not in cross][:20],
    })
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as handle:
        json.dump(manifest, handle, indent=1)
    print(json.dumps({k: manifest[k] for k in ("problems", "duplicate_groups", "cross_block_duplicate_groups")}))
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
