#!/usr/bin/env python3
"""Build ImageNet-100 (64x64) per-class files from the verified Hugging Face parquet repack.

    conda activate feddms-data   # pyarrow + pillow; the parquet files are untrusted data
    python -I scripts/prepare_imagenet100_64.py --parquet ~/data/imagenet64_hf/parquet \
        --expected ~/data/imagenet64_hf/expected_sha256.txt --out ~/data/imagenet100_64-classes

Source: benjamin-paine/imagenet-1k-64x64 at revision f12246fedf1127d5b34bea760b61ef00e0f3d603
(ILSVRC-2012 center-cropped, Lanczos-resized to 64x64, JPEG). Every parquet file is checked
against its published sha256 before it is read. Classes: 100 ILSVRC indices drawn with
``numpy.random.default_rng(seed).choice(1000, 100, replace=False)``, sorted; file ``k.npy`` is
the k-th selected class. Rows per class: the first ``n_tr`` training images in file order,
``n_tr`` = the smallest training count among the selected classes (so every class has the same
number), then the 50 ILSVRC validation images (the labelled split; ILSVRC test labels are not
public). float32 [0, 1], CHW, shape (n_tr + 50, 3, 64, 64). Every image must decode as 64x64
RGB. Writes MANIFEST.json (selection, row layout, per-file sha256).
"""

import argparse
import glob
import hashlib
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

VAL_PER_CLASS = 50


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def decode(blob):
    img = Image.open(io.BytesIO(blob))
    if img.format != "JPEG" or img.size != (64, 64) or img.mode != "RGB":
        raise SystemExit(f"unexpected image: {img.format} {img.size} {img.mode}")
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def collect(paths, wanted, limit=None):
    """{ilsvrc label: [CHW uint8 images in file order]} for wanted labels (first ``limit`` each)."""
    out = {c: [] for c in wanted}
    for path in paths:
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            labels = f.read_row_group(g, columns=["label"]).column("label").to_numpy()
            hit = np.isin(labels, list(wanted))
            if not hit.any():
                continue
            images = f.read_row_group(g, columns=["image"]).column("image")
            for i in np.flatnonzero(hit):
                c = int(labels[i])
                if limit is None or len(out[c]) < limit:
                    out[c].append(decode(images[int(i)].as_py()["bytes"]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True)
    p.add_argument("--expected", required=True, help="sha256 list: '<sha256> <file> <size>' per line")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-classes", type=int, default=100)
    a = p.parse_args()
    expected = {}
    with open(a.expected) as handle:
        for line in handle:
            digest, name, _ = line.split()
            expected[name] = digest
    for name, digest in expected.items():
        got = sha256(os.path.join(a.parquet, name))
        if got != digest:
            raise SystemExit(f"sha256 mismatch for {name}: {got} != {digest}")
    train = sorted(glob.glob(os.path.join(a.parquet, "train-*.parquet")))
    val = sorted(glob.glob(os.path.join(a.parquet, "validation-*.parquet")))
    assert len(train) == 5 and len(val) == 1, (train, val)
    meta = json.loads(pq.ParquetFile(val[0]).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    chosen = sorted(int(c) for c in np.random.default_rng(a.seed).choice(1000, a.num_classes, replace=False))
    counts = {c: 0 for c in chosen}
    for path in train:
        labels = pq.read_table(path, columns=["label"]).column("label").to_numpy()
        for c in chosen:
            counts[c] += int((labels == c).sum())
    n_tr = min(counts.values())
    tr = collect(train, set(chosen), limit=n_tr)
    va = collect(val, set(chosen))
    os.makedirs(a.out, exist_ok=True)
    files = {}
    for k, c in enumerate(chosen):
        assert len(tr[c]) == n_tr and len(va[c]) == VAL_PER_CLASS, (c, len(tr[c]), len(va[c]))
        arr = np.stack(tr[c] + va[c]).astype(np.float32) / 255.0
        path = os.path.join(a.out, f"{k}.npy")
        np.save(path, arr)
        files[f"{k}.npy"] = sha256(path)
    manifest = {
        "source": "huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64",
        "revision": "f12246fedf1127d5b34bea760b61ef00e0f3d603",
        "parquet_sha256": expected,
        "selection": f"numpy.random.default_rng({a.seed}).choice(1000, {a.num_classes}, replace=False), sorted",
        "classes": [{"file": f"{k}.npy", "ilsvrc_index": c, "name": names[c], "train_available": counts[c]}
                    for k, c in enumerate(chosen)],
        "layout": f"{n_tr} train (first in file order) then {VAL_PER_CLASS} ILSVRC val, float32 [0,1] CHW 64x64",
        "train_rows_per_class": n_tr, "test_rows_per_class": VAL_PER_CLASS, "files": files,
    }
    with open(os.path.join(a.out, "MANIFEST.json"), "w") as handle:
        json.dump(manifest, handle, indent=1)
    print(f"wrote {len(chosen)} class files ({n_tr} train + {VAL_PER_CLASS} test rows) to {a.out}")


if __name__ == "__main__":
    main()
