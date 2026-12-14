#!/usr/bin/env python3
"""Profile an untrusted directory of per-class .npy files. Run with ``python -I``.

Only ``np.load(path, allow_pickle=False, mmap_mode="r")`` is used; a file that
needs pickle is refused. Reports class-file count and index range, per-file
shape/dtype/value range/layout, row-count distribution, sha256 of every file,
exact duplicate images (within and across classes, and across a candidate
train/test boundary), and saves a 10x10 sample grid PNG.
"""

import argparse
import collections
import hashlib
import json
import os
import re

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def as_hwc_uint8(img):
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = img.transpose(1, 2, 0)
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True, help="report directory (outside the data directory)")
    ap.add_argument("--split-row", type=int, default=None, help="candidate first test row (e.g. 600)")
    a = ap.parse_args()
    if os.path.commonpath([os.path.abspath(a.out), os.path.abspath(a.dir)]) == os.path.abspath(a.dir):
        raise SystemExit("--out must not be inside --dir")
    os.makedirs(a.out, exist_ok=True)

    names = sorted(os.listdir(a.dir))
    other = [n for n in names if not n.endswith(".npy")]
    files = [n for n in names if re.fullmatch(r"\d+\.npy", n)]
    report = {"non_npy_entries": other, "class_files": len(files), "files": {}}
    ids = sorted(int(n[:-4]) for n in files)
    report["class_index_range"] = [ids[0], ids[-1]] if ids else None
    report["missing_indices"] = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids)) if ids else []
    rows = collections.Counter()
    hashes = collections.defaultdict(list)
    grid = []
    rng = np.random.default_rng(0)
    for name in files:
        path = os.path.join(a.dir, name)
        try:
            arr = np.load(path, allow_pickle=False, mmap_mode="r")
        except ValueError as err:
            report["files"][name] = {"refused": str(err)}
            continue
        sample = np.asarray(arr[: min(len(arr), 64)])
        report["files"][name] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                                 "min": float(sample.min()), "max": float(sample.max()), "sha256": sha256(path)}
        rows[arr.shape[0]] += 1
        c = int(name[:-4])
        for r in range(arr.shape[0]):
            hashes[hashlib.sha1(np.ascontiguousarray(arr[r]).tobytes()).hexdigest()].append((c, r))
        if len(grid) < 100:
            grid.append(as_hwc_uint8(arr[int(rng.integers(len(arr)))]))
    dups = [v for v in hashes.values() if len(v) > 1]
    report["row_count_distribution"] = {str(k): v for k, v in sorted(rows.items())}
    report["duplicate_groups"] = len(dups)
    report["cross_class_duplicate_groups"] = sum(len({c for c, _ in v}) > 1 for v in dups)
    if a.split_row is not None:
        report["train_test_duplicate_groups"] = sum(
            any(r < a.split_row for _, r in v) and any(r >= a.split_row for _, r in v) for v in dups)
    report["duplicate_examples"] = dups[:20]
    if grid:
        h, w = grid[0].shape[:2]
        canvas = np.zeros((10 * h, 10 * w, 3), dtype=np.uint8)
        for i, img in enumerate(grid):
            img = img if img.ndim == 3 and img.shape[2] == 3 else np.repeat(img.reshape(h, w, -1)[..., :1], 3, 2)
            canvas[(i // 10) * h:(i // 10 + 1) * h, (i % 10) * w:(i % 10 + 1) * w] = img
        from PIL import Image
        Image.fromarray(canvas).save(os.path.join(a.out, "sample_grid.png"))
    with open(os.path.join(a.out, "profile.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: report[k] for k in ("class_files", "class_index_range", "row_count_distribution",
                                             "duplicate_groups", "cross_class_duplicate_groups")}))


if __name__ == "__main__":
    main()
