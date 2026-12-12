#!/usr/bin/env python3
"""Build ``<out>/<class>.npy`` files from the official CIFAR-100 python tarball.

Same layout as ``dataset/cifar100_npy.py`` (torchvision ToTensor order): per
class, the 500 training images in dataset order followed by the 100 test
images, float32 in [0, 1], shape (600, 3, 32, 32).  Writes a manifest with
the tarball md5 and per-file sha256.
"""

import argparse
import hashlib
import json
import os
import pickle
import tarfile

import numpy as np

OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"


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
    splits = {}
    with tarfile.open(args.tar) as archive:
        for split in ("train", "test"):
            member = archive.extractfile(f"cifar-100-python/{split}")
            splits[split] = pickle.load(member, encoding="latin1")
    os.makedirs(args.out, exist_ok=True)
    manifest = {"source_md5": tar_md5, "layout": "500 train then 100 test, float32 [0,1] CHW", "files": {}}
    for class_id in range(100):
        parts = []
        for split, expected in (("train", 500), ("test", 100)):
            labels = np.asarray(splits[split]["fine_labels"])
            data = splits[split]["data"][labels == class_id]
            assert len(data) == expected, (class_id, split, len(data))
            parts.append(data.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        array = np.concatenate(parts)
        path = os.path.join(args.out, f"{class_id}.npy")
        np.save(path, array)
        with open(path, "rb") as handle:
            manifest["files"][f"{class_id}.npy"] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as handle:
        json.dump(manifest, handle, indent=1)
    print(f"wrote 100 class files to {args.out}")


if __name__ == "__main__":
    main()
