#!/usr/bin/env python3
"""Build ``<out>/<class>.npy`` files from the official CIFAR-10 python tarball.

Same layout as ``prepare_cifar100_classes.py``: per class, the 5000 training images in
dataset order (data_batch_1..5) followed by the 1000 test images, float32 in [0, 1],
shape (6000, 3, 32, 32). The tarball's md5 is checked before it is unpickled.
"""

import argparse
import hashlib
import json
import os
import pickle
import tarfile

import numpy as np

OFFICIAL_MD5 = "c58f30108f718f92721af3b95e74349a"  # https://www.cs.toronto.edu/~kriz/cifar.html


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tar_md5 = _md5(args.tar)
    if tar_md5 != OFFICIAL_MD5:
        raise SystemExit(f"md5 mismatch: {tar_md5} != {OFFICIAL_MD5}")
    splits = {"train": ([], []), "test": ([], [])}
    with tarfile.open(args.tar) as archive:
        for name, split in [(f"data_batch_{i}", "train") for i in range(1, 6)] + [("test_batch", "test")]:
            batch = pickle.load(archive.extractfile(f"cifar-10-batches-py/{name}"), encoding="latin1")
            splits[split][0].append(batch["data"])
            splits[split][1].extend(batch["labels"])
    os.makedirs(args.out, exist_ok=True)
    manifest = {"source_md5": tar_md5, "layout": "5000 train then 1000 test, float32 [0,1] CHW", "files": {}}
    for class_id in range(10):
        parts = []
        for split, expected in (("train", 5000), ("test", 1000)):
            data, labels = np.concatenate(splits[split][0]), np.asarray(splits[split][1])
            rows = data[labels == class_id]
            assert len(rows) == expected, (class_id, split, len(rows))
            parts.append(rows.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        path = os.path.join(args.out, f"{class_id}.npy")
        np.save(path, np.concatenate(parts))
        with open(path, "rb") as handle:
            manifest["files"][f"{class_id}.npy"] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as handle:
        json.dump(manifest, handle, indent=1)
    print(f"wrote 10 class files to {args.out}")


if __name__ == "__main__":
    main()
