"""Atomic snapshot dumps for offline diagnosis (no optimizer states).

Each snapshot is a directory ``<root>/<name>/`` with one ``.pt`` file per item,
``rng.pt`` (the RNG state at dump time) and ``meta.json`` (caller metadata plus the
sha256 of every file). A line per snapshot is appended to ``<root>/MANIFEST.jsonl``.
The directory is written under a temporary name and renamed when complete.
"""

import hashlib
import json
import os
import shutil

import torch
from flcore.common.rng import isolated_rng, rng_state


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


class SnapshotDumper:
    def __init__(self, root, boundaries=(), rounds=(), base_meta=None):
        self.root = root
        self.boundaries = {int(b) for b in boundaries}
        self.rounds = {(int(t), int(r)) for t, r in rounds}
        self.base_meta = dict(base_meta or {})
        self.written = []

    @property
    def enabled(self):
        return bool(self.root)

    def wants_boundary(self, b):
        return self.enabled and int(b) in self.boundaries

    def wants_round(self, t, r):
        return self.enabled and (int(t), int(r)) in self.rounds

    def dump(self, name, items, meta):
        """items: {file_stem: picklable object (tensors, dicts, lists)}."""
        if not self.enabled:
            return None
        with isolated_rng():
            final = os.path.join(self.root, name)
            tmp = final + ".tmp"
            if os.path.exists(final):
                raise FileExistsError(f"snapshot {final} already exists")
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            files = {}
            for stem, obj in list(items.items()) + [("rng", rng_state())]:
                path = os.path.join(tmp, f"{stem}.pt")
                torch.save(obj, path)
                files[f"{stem}.pt"] = sha256_file(path)
            record = {"name": name, **self.base_meta, **meta, "files": files}
            with open(os.path.join(tmp, "meta.json"), "w") as handle:
                json.dump(record, handle, indent=1, default=str)
            os.replace(tmp, final)
            with open(os.path.join(self.root, "MANIFEST.jsonl"), "a") as handle:
                handle.write(json.dumps({"name": name, "meta_sha256": sha256_file(os.path.join(final, "meta.json")),
                                         **{k: record[k] for k in ("task", "global_round") if k in record}}) + "\n")
        self.written.append(name)
        return final


def load_snapshot(path, verify=True):
    with open(os.path.join(path, "meta.json")) as handle:
        meta = json.load(handle)
    items = {}
    for fname, digest in meta["files"].items():
        fpath = os.path.join(path, fname)
        if verify and sha256_file(fpath) != digest:
            raise ValueError(f"sha256 mismatch for {fpath}")
        items[fname[:-3]] = torch.load(fpath, weights_only=False)
    return meta, items
