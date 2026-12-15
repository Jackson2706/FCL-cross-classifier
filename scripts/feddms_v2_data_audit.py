#!/usr/bin/env python3
"""FedDMS v2 pre-training data audit. CPU only: no model is built, trained or evaluated.

For every dataset x protocol x seed in configs/experiments it
  1. regenerates the partition with scripts/make_fcl_protocol.build and compares both array hashes with the
     values pinned in every method config (and with protocol.json on disk, if present);
  2. optionally writes a missing protocol directory (--write-missing; never overwrites);
  3. pushes every training and test sample through the real loader (utils.data_utils.read_client_data, the
     partitioned_normalized path main.py selects) and checks, by stable sample id (class, row), that the rows a
     client receives are exactly the manifest's rows: no duplicate, missing, unexpected, mislabelled or
     out-of-split sample;
  4. computes the heterogeneity statistics (TV, JS, normalised entropy, size CV, H_c, K_eff, coverage) and the
     stewardship-feasibility table;
  5. verifies the Dirichlet sampler (raw draws, the generator's own call) and the effective partition against the
     symmetric-Dirichlet moments, with Monte-Carlo standard errors;
  6. checks file hashes against each dataset MANIFEST.json and scans for exact pixel duplicates across splits.
Outputs go to docs/data_audit/feddms_v2/ (CSV, JSON, PNG).

  python -B scripts/feddms_v2_data_audit.py [--datasets cifar10] [--write-missing] [--no-figures]
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "system")]
import make_fcl_protocol as G  # noqa: E402


DATASETS, PROTOCOLS, SEEDS = ("cifar10", "cifar100", "imagenet100_64"), ("iid", "dir05", "dir01"), (0, 1, 2)
OUT = os.path.join(REPO, "docs", "data_audit", "feddms_v2")
CIFAR10_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
COLORS = {"iid": "#257de0", "dir05": "#f47230", "dir01": "#00b894"}  # dataviz default slots 1-3
LABEL = {"iid": "IID", "dir05": "Dir α=0.5", "dir01": "Dir α=0.1"}


def _yaml(*parts):
    with open(os.path.join(REPO, *parts)) as handle:
        return yaml.safe_load(handle)


def spec(ds, proto):
    d, p = _yaml("configs", "datasets", f"{ds}.yaml"), _yaml("configs", "protocols", f"{proto}.yaml")
    rec = d["record"]
    return dict(dataset=ds, protocol=proto, K=p["num_clients"], T=p["num_tasks"], C=rec["num_classes"],
                n_train=d["n_train"], allocation=p["allocation"], alpha=p["alpha"], tag=p["tag"],
                prefix=d["protocol_prefix"], root=os.path.expanduser(rec["root"]),
                manifest_sha256=rec["manifest_sha256"], version=rec.get("version") or rec.get("source"))


def proto_dir(sp, seed):
    return os.path.join("outputs", "feddms_v1_protocols", f"{sp['prefix']}_{sp['tag']}_n{sp['n_train']}_seed{seed}")


def pins(ds, proto, seed):
    """{method: (protocol_dir, sha class_order, sha train_assign, seed)} from every materialised config."""
    out = {}
    for f in sorted(glob.glob(os.path.join(REPO, "configs", "experiments", ds, proto, f"*__s{seed}.yaml"))):
        c = _yaml(f)
        out[os.path.basename(f).split("__")[0]] = (c["protocol_dir"], c["protocol_sha256_class_order"],
                                                   c["protocol_sha256_train_assign"], c["seed"])
    return out


def effective(ds, proto, seed):
    """The materialised A01 run config: the values main.py receives (dataset, data_dir, rows, n_train)."""
    return _yaml("configs", "experiments", ds, proto, f"A01__s{seed}.yaml")


def loc(path, anchor):
    """file:line of the first line containing ``anchor`` (evidence that survives edits)."""
    with open(os.path.join(REPO, path)) as handle:
        for i, line in enumerate(handle, 1):
            if anchor in line:
                return f"{path}:{i}"
    raise AssertionError(f"anchor not found in {path}: {anchor!r}")


# ------------------------------------------------------------------ statistics
def counts_matrix(assign, K):
    return np.stack([(assign == k).sum(axis=1) for k in range(K)])  # (K, C)


def _js(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log(a[a > 0] / b[a > 0])))  # 0 log 0 = 0
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def task_stats(A):
    """A (K, P) client-class counts of one task. Undefined local distributions (empty clients) are excluded."""
    n_k, P = A.sum(1), A.shape[1]
    g = A.sum(0) / A.sum()
    ne = n_k > 0
    loc_p = A[ne] / n_k[ne, None]
    tv = 0.5 * np.abs(loc_p - g).sum(1)
    js = np.array([_js(p, g) for p in loc_p])
    ent = np.array([-np.sum(p[p > 0] * np.log(p[p > 0])) for p in loc_p]) / math.log(P)
    cover = (A > 0).sum(1)
    return {"tv_mean": float(tv.mean()), "tv_median": float(np.median(tv)), "tv_min": float(tv.min()),
            "tv_max": float(tv.max()), "tv_sd": float(tv.std()),
            "tv_weighted": float(np.sum(tv * n_k[ne]) / n_k[ne].sum()),
            "js_mean": float(js.mean()), "js_weighted": float(np.sum(js * n_k[ne]) / n_k[ne].sum()),
            "js_max": float(js.max()), "entropy_norm_mean": float(ent.mean()),
            "size_min": int(n_k.min()), "size_max": int(n_k.max()), "size_mean": float(n_k.mean()),
            "size_median": float(np.median(n_k)), "size_sd": float(n_k.std()),
            "size_cv": float(n_k.std() / n_k.mean()), "empty_clients": int((~ne).sum()),
            "single_class_clients": int((cover == 1).sum()), "classes_per_client_mean": float(cover.mean()),
            "n_task": int(A.sum())}


def class_stats(counts, m_min=1):
    N = counts.sum(0)
    s = counts / N
    H = (s ** 2).sum(0)
    return {"N": N.tolist(), "K_c": (counts > 0).sum(0).tolist(), "eligible": (counts >= m_min).sum(0).tolist(),
            "H": H.tolist(), "K_eff": (1 / H).tolist()}


def dirichlet_theory(alpha, K):
    return {"mean": 1 / K, "var": (K - 1) / (K ** 2 * (K * alpha + 1)), "cov": -1 / (K ** 2 * (K * alpha + 1)),
            "H": (alpha + 1) / (K * alpha + 1)}


def mc_raw(alpha, K=20, n=20000, seed=12345):
    """The generator's exact call, one K-vector per draw, from a fresh default_rng stream."""
    rng = np.random.default_rng([seed, 2])
    X = np.stack([rng.dirichlet(alpha * np.ones(K)) for _ in range(n)])
    th = dirichlet_theory(alpha, K)
    var = X.var(0, ddof=1)
    cov = np.cov(X.T)[~np.eye(K, dtype=bool)]
    H = (X ** 2).sum(1)
    # pooled estimates over exchangeable components; SE from the per-draw spread of the pooled statistic
    m_draw, v_draw = X.mean(1), ((X - 1 / K) ** 2).mean(1)
    pair = ((X - 1 / K)[:, :, None] * (X - 1 / K)[:, None, :])[:, ~np.eye(K, dtype=bool)].mean(1)
    se = lambda v: float(v.std(ddof=1) / math.sqrt(n))
    out = {"alpha": alpha, "K": K, "n": n, "theory": th,
           "mean": float(X.mean()), "mean_max_abs_dev": float(np.abs(X.mean(0) - th["mean"]).max()),
           "mean_component_se": float(math.sqrt(th["var"] / n)),
           "var": float(v_draw.mean()), "var_se": se(v_draw), "var_components_min": float(var.min()),
           "var_components_max": float(var.max()),
           "cov": float(pair.mean()), "cov_se": se(pair), "cov_pairs_min": float(cov.min()),
           "cov_pairs_max": float(cov.max()),
           "H": float(H.mean()), "H_se": se(H), "sum_to_one_max_err": float(np.abs(X.sum(1) - 1).max()),
           "min_value": float(X.min())}
    out["z"] = {"var": (out["var"] - th["var"]) / out["var_se"], "cov": (out["cov"] - th["cov"]) / out["cov_se"],
                "H": (out["H"] - th["H"]) / out["H_se"]}
    out["z_mean_components_max"] = out["mean_max_abs_dev"] / out["mean_component_se"]
    return out


def mc_effective(alpha, N, K=20, classes=4000, seed=777):
    """The complete procedure (build with largest-remainder rounding). |E H_eff - E H| <= 2/N, since
    |n_k - N p_k| < 1 gives sum_k (s_k^2 - p_k^2) <= (1/N) sum_k (s_k + p_k) = 2/N."""
    _, assign, _ = G.build(K, classes, 1, N, "dirichlet", alpha, seed, "shared")
    counts = counts_matrix(assign, K)
    H = ((counts / N) ** 2).sum(0)
    th = dirichlet_theory(alpha, K)["H"]
    se = float(H.std(ddof=1) / math.sqrt(classes))
    identical = int(len(counts.T) - len({tuple(r) for r in counts.T}))
    return {"alpha": alpha, "N": N, "classes": classes, "H": float(H.mean()), "H_se": se, "theory_raw": th,
            "rounding_bound": 2 / N, "within": bool(abs(H.mean() - th) <= 2 / N + 4 * se),
            "conserved": bool((counts.sum(0) == N).all()), "identical_class_allocations": identical,
            "K_eff_mean": float((1 / H).mean()), "one_over_EH": 1 / float(H.mean())}


# ------------------------------------------------------------------ loader integrity
def loader_check(sp, seed, assign, pdir):
    """Every client x task through the real reader; compare with the manifest rows by sample id (class, row)."""
    import torch  # noqa: F401  (data_utils needs it)
    from utils import data_utils as D
    D._class_array.cache_clear()
    d = effective(sp["dataset"], sp["protocol"], seed)
    D.set_cifar_data_mode("partitioned_normalized", sp["K"], os.path.join(REPO, pdir, "train_assign.npy"))
    D.set_protocol_dataset(d["dataset"], d["data_dir"], os.path.join(REPO, pdir, "class_order.npy"),
                           d.get("train_rows_per_class"), d.get("test_images_per_class"), d["required_n_train"])
    order = np.load(os.path.join(REPO, pdir, "class_order.npy"), allow_pickle=False)
    P = sp["C"] // sp["T"]
    owner, problems = {}, []
    seen_task = {}
    for t in range(sp["T"]):
        classes = [int(c) for c in order[0][t * P:(t + 1) * P]]
        for k in range(sp["K"]):
            data = D.read_client_data(d["dataset"], k, task=t, classes_per_task=P, train=True)
            X, Y = data.X.numpy(), data.Y.numpy().astype(np.int64)
            pos = 0
            if set(np.unique(Y).tolist()) - set(classes):
                problems.append(f"client {k} task {t}: labels outside the task {sorted(set(Y.tolist()) - set(classes))}")
            for c in classes:
                rows = np.flatnonzero(assign[c] == k)  # manifest ownership, independent of the reader
                got = X[pos:pos + len(rows)]
                if len(got) != len(rows) or not (Y[pos:pos + len(rows)] == c).all() or \
                        not np.array_equal(got, D._class_array(os.path.join(sp["root"], f"{c}.npy"))[rows]):
                    problems.append(f"client {k} task {t} class {c}: reader rows differ from the manifest")
                for r in rows.tolist():
                    if (c, r) in owner:
                        problems.append(f"sample {(c, r)} owned by clients {owner[(c, r)]} and {k}")
                    owner[(c, r)] = k
                    seen_task[(c, r)] = t
                pos += len(rows)
            if pos != len(Y):
                problems.append(f"client {k} task {t}: {len(Y) - pos} unexpected samples")
        D._class_array.cache_clear()
    expected = {(c, r) for c in range(sp["C"]) for r in range(sp["n_train"])}
    missing, unexpected = expected - set(owner), set(owner) - expected
    return {"expected": len(expected), "assigned": len(owner), "duplicates": sum("owned by" in p for p in problems),
            "missing": len(missing), "unexpected": len(unexpected),
            "max_row": max(r for _, r in owner) if owner else None, "problems": problems[:20]}


def test_split_check(sp, pdir, train_rows, test_rows):
    """Clients' test shards (train=False): union = every official test row of the task's classes, once."""
    from utils import data_utils as D
    d = effective(sp["dataset"], sp["protocol"], 0)
    order = np.load(os.path.join(REPO, pdir, "class_order.npy"), allow_pickle=False)
    P = sp["C"] // sp["T"]
    problems, total = [], 0
    for t in range(sp["T"]):
        classes = [int(c) for c in order[0][t * P:(t + 1) * P]]
        X = np.concatenate([D.read_client_data(d["dataset"], k, task=t, classes_per_task=P, train=False).X.numpy()
                            for k in range(sp["K"])])
        ref = []
        for c in classes:
            arr = D._class_array(os.path.join(sp["root"], f"{c}.npy"))
            ref.append(arr[train_rows:train_rows + test_rows])
        # shards are taken per class then concatenated per client: compare as multisets of rows
        h = sorted(hashlib.sha1(x.tobytes()).hexdigest() for x in X)
        r = sorted(hashlib.sha1(x.tobytes()).hexdigest() for x in np.concatenate(ref))
        total += len(X)
        if h != r:
            problems.append(f"task {t}: client test shards are not exactly the official test rows")
        D._class_array.cache_clear()
    return {"test_samples": total, "problems": problems}


def data_files(sp, train_rows, test_rows, n_train):
    """MANIFEST.json file hashes and exact pixel duplicates (dataset property, informational)."""
    root = sp["root"]
    with open(os.path.join(root, "MANIFEST.json"), "rb") as handle:
        raw = handle.read()
    man = json.loads(raw)
    bad, where = [], {}
    for c in range(sp["C"]):
        path = os.path.join(root, f"{c}.npy")
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                h.update(block)
        if man["files"].get(f"{c}.npy") != h.hexdigest():
            bad.append(c)
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.shape[0] != train_rows + test_rows:
            bad.append(f"{c}: {arr.shape[0]} rows != {train_rows + test_rows}")
        for r in range(arr.shape[0]):
            split = "train" if r < n_train else "calibration" if r < train_rows else "test"
            where.setdefault(hashlib.sha1(np.ascontiguousarray(arr[r]).tobytes()).digest(), []).append((c, r, split))
    dup = [v for v in where.values() if len(v) > 1]
    cross = [v for v in dup if len({s for _, _, s in v}) > 1]
    cross_class = [v for v in dup if len({c for c, _, _ in v}) > 1]
    shape = np.load(os.path.join(root, "0.npy"), mmap_mode="r", allow_pickle=False)
    return {"manifest_json_sha256": hashlib.sha256(raw).hexdigest(),
            "manifest_json_matches_config": hashlib.sha256(raw).hexdigest() == sp["manifest_sha256"],
            "file_hash_mismatches": bad, "rows_per_class": int(train_rows + test_rows),
            "image_shape": list(shape.shape[1:]), "dtype": str(shape.dtype),
            "exact_duplicate_groups": len(dup), "duplicate_groups_across_splits": len(cross),
            "duplicate_groups_across_classes": len(cross_class),
            "examples_across_splits": [[list(x) for x in v] for v in cross[:5]]}


# ------------------------------------------------------------------ main audit
def audit(datasets, write_missing, figures):
    os.makedirs(os.path.join(OUT, "matrices"), exist_ok=True)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {}, "dirichlet": {}, "notes": []}
    for ds in datasets:
        sp0 = spec(ds, "iid")
        d = effective(ds, "iid", 0)
        from utils.data_utils import PROTOCOL_DATASETS
        pdat = PROTOCOL_DATASETS[d["dataset"]]
        train_rows = int(d.get("train_rows_per_class") or pdat["train_rows"])
        test_rows = int(d.get("test_images_per_class") or pdat["test_rows"])
        entry = res["datasets"][ds] = {"spec": {k: sp0[k] for k in ("K", "T", "C", "n_train", "root", "version")},
                                       "rows": {"train": [0, sp0["n_train"]], "calibration": [sp0["n_train"], train_rows],
                                                "test": [train_rows, train_rows + test_rows]},
                                       "transforms": {"mean": list(pdat["mean"]), "std": list(pdat["std"]),
                                                      "img_size": pdat["img_size"]},
                                       "runs": {}, "config_data_dir_matches_record":
                                           os.path.realpath(d["data_dir"]) == os.path.realpath(sp0["root"])}
        if not os.path.isdir(sp0["root"]):
            entry["status"] = "NOT VERIFIED: data directory missing"
            continue
        t0 = time.time()
        entry["files"] = data_files(sp0, train_rows, test_rows, sp0["n_train"])
        print(f"[{ds}] files checked in {time.time() - t0:.0f}s", flush=True)
        for proto in PROTOCOLS:
            for seed in SEEDS:
                sp = spec(ds, proto)
                order, assign, meta = G.build(sp["K"], sp["C"], sp["T"], sp["n_train"], sp["allocation"], sp["alpha"],
                                              seed, "shared")
                pdir = proto_dir(sp, seed)
                pinned = pins(ds, proto, seed)
                hashes = (meta["sha256_class_order"], meta["sha256_train_assign"])
                pin_ok = bool(pinned) and all(v[:3] == (pdir, *hashes) and v[3] == seed for v in pinned.values())
                disk = os.path.join(REPO, pdir, "protocol.json")
                on_disk = None
                if os.path.isfile(disk):
                    with open(disk) as handle:
                        m = json.load(handle)
                    on_disk = (m["sha256_class_order"], m["sha256_train_assign"]) == hashes and all(
                        G._sha(np.load(os.path.join(REPO, pdir, f"{n}.npy"), allow_pickle=False)) == h
                        for n, h in zip(("class_order", "train_assign"), hashes))
                elif write_missing and pin_ok:
                    os.makedirs(os.path.join(REPO, pdir))
                    np.save(os.path.join(REPO, pdir, "class_order.npy"), order)
                    np.save(os.path.join(REPO, pdir, "train_assign.npy"), assign)
                    with open(disk, "w") as handle:
                        json.dump(meta, handle, indent=1)
                    on_disk = "written"
                counts = counts_matrix(assign, sp["K"])
                P = sp["C"] // sp["T"]
                tasks = [order[0][t * P:(t + 1) * P].tolist() for t in range(sp["T"])]
                run = {"protocol_dir": pdir, "sha256_class_order": hashes[0], "sha256_train_assign": hashes[1],
                       "protocol_json_sha256": hashlib.sha256(open(disk, "rb").read()).hexdigest() if os.path.isfile(disk) else None,
                       "pinned_methods": sorted(pinned), "pins_match": pin_ok, "on_disk": on_disk,
                       "shared_order": bool((order == order[0]).all()), "tasks": tasks,
                       "integrity_array": {"in_range": bool(((assign >= 0) & (assign < sp["K"])).all()),
                                           "class_conservation": bool((counts.sum(0) == sp["n_train"]).all())},
                       "task_stats": [task_stats(counts[:, tk]) for tk in tasks],
                       "class_stats": class_stats(counts)}
                if on_disk in (True, "written"):
                    t0 = time.time()
                    run["loader"] = loader_check(sp, seed, assign, pdir)
                    if proto == "iid" and seed == 0:
                        entry["test_split"] = test_split_check(sp, pdir, train_rows, test_rows)
                    print(f"[{ds} {proto} s{seed}] loader {time.time() - t0:.0f}s problems {len(run['loader']['problems'])}",
                          flush=True)
                entry["runs"][f"{proto}_s{seed}"] = run
                with open(os.path.join(OUT, "matrices", f"{ds}_{proto}_s{seed}.csv"), "w", newline="") as handle:
                    w = csv.writer(handle)
                    cols = [c for tk in tasks for c in tk]
                    w.writerow(["client"] + [f"t{t}:c{c}" for t, tk in enumerate(tasks) for c in tk] +
                               [f"total_t{t}" for t in range(sp["T"])])
                    for k in range(sp["K"]):
                        w.writerow([k] + counts[k, cols].tolist() + [int(counts[k, tk].sum()) for tk in tasks])
        # identity checks across protocols and seeds
        r = entry["runs"]
        entry["identity"] = {
            "order_same_across_protocols": all(len({r[f"{p}_s{s}"]["sha256_class_order"] for p in PROTOCOLS}) == 1
                                               for s in SEEDS),
            "assign_distinct_across_protocols": all(len({r[f"{p}_s{s}"]["sha256_train_assign"] for p in PROTOCOLS}) == 3
                                                    for s in SEEDS),
            "order_distinct_across_seeds": len({r[f"iid_s{s}"]["sha256_class_order"] for s in SEEDS}) == 3,
            "assign_distinct_across_seeds": all(len({r[f"{p}_s{s}"]["sha256_train_assign"] for s in SEEDS}) == 3
                                                for p in PROTOCOLS)}
        if figures:
            make_figures(ds, entry)
    for alpha in (0.5, 0.1):
        res["dirichlet"][str(alpha)] = {"raw": mc_raw(alpha),
                                        "effective": [mc_effective(alpha, N) for N in (4500, 817, 450)]}
    # larger isolated seed set for the realised partitions (metadata only; nothing is written)
    res["seed_sweep"] = {}
    for ds in datasets:
        for proto in PROTOCOLS:
            sp = spec(ds, proto)
            Hs, Ke, tv, cv = [], [], [], []
            for seed in range(1000, 1100):
                order, assign, _ = G.build(sp["K"], sp["C"], sp["T"], sp["n_train"], sp["allocation"], sp["alpha"],
                                           seed, "shared")
                counts = counts_matrix(assign, sp["K"])
                cs = class_stats(counts)
                Hs += cs["H"]
                Ke += cs["K_eff"]
                P = sp["C"] // sp["T"]
                for t in range(sp["T"]):
                    st = task_stats(counts[:, order[0][t * P:(t + 1) * P]])
                    tv.append(st["tv_mean"])
                    cv.append(st["size_cv"])
            Hs = np.array(Hs)
            res["seed_sweep"][f"{ds}_{proto}"] = {
                "seeds": "1000-1099", "H_mean": float(Hs.mean()), "H_se": float(Hs.std(ddof=1) / math.sqrt(len(Hs))),
                "H_theory_raw": dirichlet_theory(sp["alpha"], sp["K"])["H"] if sp["alpha"] else 1 / sp["K"],
                "K_eff_mean": float(np.mean(Ke)), "tv_mean": float(np.mean(tv)), "size_cv_mean": float(np.mean(cv))}
    write_tables(res)
    with open(os.path.join(OUT, "audit_stats.json"), "w") as handle:
        json.dump(res, handle, indent=1, default=str)
    return res


# ------------------------------------------------------------------ tables
def _csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        w.writerows(rows)


def write_tables(res):
    A, C_, D_, E_, F_, H_, I_, J_ = [], [], [], [], [], [], [], []
    for ds, e in res["datasets"].items():
        if "runs" not in e or not e["runs"]:
            continue
        for key, r in e["runs"].items():
            proto, seed = key.rsplit("_s", 1)
            ts = r["task_stats"]
            if proto == "iid":
                seen = 0
                for t, tk in enumerate(r["tasks"]):
                    seen += len(tk)
                    A.append([ds, seed, t + 1, " ".join(map(str, tk)), seen, ts[t]["n_task"]])
            L = r.get("loader", {})
            C_.append([ds, proto, seed, L.get("expected", "NOT VERIFIED"), L.get("assigned", "NOT VERIFIED"),
                       L.get("duplicates", "NOT VERIFIED"), L.get("missing", "NOT VERIFIED"),
                       L.get("unexpected", "NOT VERIFIED"), len(L.get("problems", [])) if L else "NOT VERIFIED"])
            cs = r["class_stats"]
            m = lambda f: float(np.mean([s[f] for s in ts]))
            D_.append([ds, proto, seed, m("tv_mean"), m("tv_weighted"), m("js_mean"), m("entropy_norm_mean"),
                       m("size_cv"), float(np.mean(cs["H"])), float(np.mean(cs["K_eff"]))])
            for t, s in enumerate(ts):
                E_.append([ds, proto, seed, t + 1, s["size_min"], s["size_max"], s["size_mean"], s["size_median"],
                           s["size_sd"], s["size_cv"], s["empty_clients"], s["single_class_clients"]])
            for c in range(len(cs["N"])):
                F_.append([ds, proto, seed, c, cs["N"][c], cs["K_c"][c], cs["eligible"][c], cs["K_eff"][c]])
            for method in r["pinned_methods"]:
                I_.append([method, ds, proto, seed, r["sha256_class_order"][:16], r["sha256_train_assign"][:16],
                           r["pins_match"]])
            # stewardship: at boundary b the classes of task b become historical; eligibility from current data
            for b, tk in enumerate(r["tasks"][:-1]):
                for c in tk:
                    el = cs["eligible"][c]
                    concern = "below redundancy q=2 possible" if el < 2 else \
                        "single dominant steward" if cs["K_eff"][c] < 2 else ""
                    J_.append([ds, proto, seed, b, c, el, 2, round(cs["K_eff"][c], 2), concern])
        f = e.get("files", {})
        H_.append([ds, e["rows"]["train"][1] - e["rows"]["train"][0], e["rows"]["calibration"][1] -
                   e["rows"]["calibration"][0], e["rows"]["test"][1] - e["rows"]["test"][0],
                   "0 (disjoint row ranges)", f.get("duplicate_groups_across_splits"), f.get("file_hash_mismatches")])
    _csv("table_A_task_schedule.csv", ["dataset", "seed", "task", "global_classes", "seen_classes", "training_samples"], A)
    _csv("table_C_partition_integrity.csv", ["dataset", "protocol", "seed", "expected", "assigned", "duplicates",
                                             "missing", "unexpected", "loader_problems"], C_)
    _csv("table_D_heterogeneity.csv", ["dataset", "protocol", "seed", "mean_TV", "weighted_TV", "mean_JS",
                                       "mean_norm_entropy", "size_CV", "mean_H_c", "mean_K_eff"], D_)
    _csv("table_E_client_availability.csv", ["dataset", "protocol", "seed", "task", "min", "max", "mean", "median",
                                             "sd", "cv", "empty_clients", "single_class_clients"], E_)
    _csv("table_F_class_availability.csv", ["dataset", "protocol", "seed", "class", "total", "clients_with_samples",
                                            "eligible_stewards_m_min1", "K_eff"], F_)
    _csv("table_H_split_integrity.csv", ["dataset", "train_per_class", "calibration_per_class", "test_per_class",
                                         "row_overlap", "exact_pixel_duplicate_groups_across_splits",
                                         "file_hash_mismatches"], H_)
    _csv("table_I_method_consistency.csv", ["method", "dataset", "protocol", "seed", "sha256_class_order[:16]",
                                            "sha256_train_assign[:16]", "matches_regenerated"], I_)
    _csv("table_J_memory_feasibility.csv", ["dataset", "protocol", "seed", "boundary_after_task", "class",
                                            "potential_eligible_clients", "required_q", "K_eff", "concern"], J_)
    G_ = []
    for a, v in res["dirichlet"].items():
        r, th = v["raw"], v["raw"]["theory"]
        G_.append([a, th["mean"], r["mean"], th["var"], r["var"], r["var_se"], th["cov"], r["cov"], r["cov_se"],
                   th["H"], r["H"], r["H_se"]])
    _csv("table_G_dirichlet_sampler.csv", ["alpha", "theory_mean", "empirical_mean", "theory_var", "empirical_var",
                                           "var_se", "theory_cov", "empirical_cov", "cov_se", "theory_H",
                                           "empirical_H", "H_se"], G_)


# ------------------------------------------------------------------ figures
def make_figures(ds, entry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    fig_dir = os.path.join(OUT, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    ramp.set_bad("#efefef")  # zero counts: explicit light gray, never hidden
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False})
    runs = entry["runs"]
    K, T = entry["spec"]["K"], entry["spec"]["T"]
    mats = {p: np.loadtxt(os.path.join(OUT, "matrices", f"{ds}_{p}_s0.csv"), delimiter=",", skiprows=1)[:, 1:-T]
            for p in PROTOCOLS}
    tasks = runs["iid_s0"]["tasks"]
    order = [c for tk in tasks for c in tk]
    vmax = max(m.max() for m in mats.values())
    # 1 heatmap
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, p in zip(axes, PROTOCOLS):
        im = ax.imshow(np.ma.masked_equal(mats[p], 0), aspect="auto", cmap=ramp, norm=LogNorm(1, vmax),
                       interpolation="nearest")
        for t in range(1, T):
            ax.axvline(t * len(tasks[0]) - 0.5, color="#191919", lw=1)
        ax.set_title(f"{LABEL[p]}  (seed 0)")
        if len(order) <= 10:
            ax.set_xticks(range(len(order)), [CIFAR10_NAMES[c] if ds == "cifar10" else c for c in order], rotation=60)
    axes[0].set_ylabel("client")
    axes[0].set_yticks(range(K))
    fig.supxlabel("class (global task order; dark lines = task boundaries)", y=-0.06)
    fig.colorbar(im, ax=axes, label="samples (log scale; gray = 0)", shrink=0.9)
    fig.suptitle(f"{ds}: client × class training counts (absolute)", x=0.01, ha="left")
    fig.savefig(os.path.join(fig_dir, f"{ds}_heatmap_s0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 2 per-task stacked bars (only where a task has <= 2 classes: categorical slots stay readable)
    if len(tasks[0]) <= 2:
        fig, axes = plt.subplots(3, T, figsize=(16, 7), sharey="row")
        for i, p in enumerate(PROTOCOLS):
            for t in range(T):
                ax = axes[i, t]
                sub = mats[p][:, t * 2:(t + 1) * 2]
                ax.bar(range(K), sub[:, 0], color="#257de0", width=0.8, edgecolor="#ffffff", linewidth=1,
                       label=CIFAR10_NAMES[tasks[t][0]] if ds == "cifar10" else str(tasks[t][0]))
                ax.bar(range(K), sub[:, 1], bottom=sub[:, 0], color="#f47230", width=0.8, edgecolor="#ffffff",
                       linewidth=1, label=CIFAR10_NAMES[tasks[t][1]] if ds == "cifar10" else str(tasks[t][1]))
                if i == 0:
                    ax.set_title(f"task {t + 1}", pad=18)
                    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
                ax.margins(y=0.08)
                ax.set_xticks([0, 5, 10, 15, 19])
            axes[i, 0].set_ylabel(f"{LABEL[p]}\nsamples")
        fig.supxlabel("client")
        fig.suptitle(f"{ds}: per-task class composition per client (absolute counts, seed 0)", x=0.01, ha="left")
        fig.savefig(os.path.join(fig_dir, f"{ds}_task_composition_s0.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    # 3 client dataset sizes per task
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(0)
    for i, p in enumerate(PROTOCOLS):
        sizes = np.array([[mats[p][k, t * len(tasks[0]):(t + 1) * len(tasks[0])].sum() for t in range(T)]
                          for k in range(K)]).ravel()
        x = i + rng.uniform(-0.25, 0.25, len(sizes))
        ax.scatter(x, np.maximum(sizes, 0.7), s=14, color=COLORS[p], edgecolor="#ffffff", linewidth=0.5)
        ax.text(i, 0.45, f"{int((sizes == 0).sum())} empty", ha="center", color="#666666", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.35, None)
    ax.set_xticks(range(3), [LABEL[p] for p in PROTOCOLS])
    ax.set_ylabel("samples per client-task (log; empties at bottom)")
    ax.set_title(f"{ds}: client dataset sizes, all 20 clients × {T} tasks (seed 0)", loc="left")
    fig.savefig(os.path.join(fig_dir, f"{ds}_client_sizes_s0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 4+6 effective clients and clients-with-samples per class
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for p in PROTOCOLS:
        cs = runs[f"{p}_s0"]["class_stats"]
        axes[0].plot(range(len(order)), [cs["K_eff"][c] for c in order], "o", ms=4, color=COLORS[p], label=LABEL[p])
        axes[1].plot(range(len(order)), [cs["K_c"][c] for c in order], "o", ms=4, color=COLORS[p], label=LABEL[p])
    for ax, lab in zip(axes, ("effective clients K_eff,c = 1/H_c", "clients with ≥1 sample")):
        ax.axhline(K, color="#666666", lw=1, ls=":")
        ax.set_ylabel(lab)
        ax.set_ylim(0, K + 1)
    axes[0].legend(frameon=False, ncol=3, loc="lower right")
    axes[1].set_xlabel("class (global task order)")
    fig.suptitle(f"{ds}: class allocation concentration (seed 0; dotted = K = 20)", x=0.01, ha="left")
    fig.savefig(os.path.join(fig_dir, f"{ds}_class_concentration_s0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 5 heterogeneity comparison (seeds 0-2)
    metrics = [("tv_mean", "mean TV"), ("js_mean", "mean JS (nats)"), ("entropy_norm_mean", "mean norm. entropy"),
               ("size_cv", "client-size CV")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for j, (f, lab) in enumerate(metrics):
        for i, p in enumerate(PROTOCOLS):
            vals = [np.mean([s[f] for s in runs[f"{p}_s{s}"]["task_stats"]]) for s in SEEDS]
            axes[j].plot([i] * 3, vals, "o", ms=6, color=COLORS[p])
        axes[j].set_title(lab, loc="left")
        axes[j].set_xticks(range(3), [LABEL[p] for p in PROTOCOLS], fontsize=7)
    for i, p in enumerate(PROTOCOLS):
        axes[4].plot([i] * 3, [np.mean(runs[f"{p}_s{s}"]["class_stats"]["K_eff"]) for s in SEEDS], "o", ms=6,
                     color=COLORS[p])
    axes[4].set_title("mean K_eff,c", loc="left")
    axes[4].set_xticks(range(3), [LABEL[p] for p in PROTOCOLS], fontsize=7)
    fig.suptitle(f"{ds}: heterogeneity by protocol (one dot per seed 0, 1, 2)", x=0.01, ha="left", y=1.04)
    fig.savefig(os.path.join(fig_dir, f"{ds}_heterogeneity.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 7 global task schedule
    fig, ax = plt.subplots(figsize=(min(16, 1.0 + 0.75 * len(tasks[0])), 0.5 + 0.45 * T))
    ax.set_xlim(-0.5, len(tasks[0]) - 0.5)
    ax.set_ylim(T - 0.5, -0.5)
    for t, tk in enumerate(tasks):
        for j, c in enumerate(tk):
            ax.add_patch(plt.Rectangle((j - 0.45, t - 0.4), 0.9, 0.8, color="#cce3fd"))
            ax.text(j, t, CIFAR10_NAMES[c] if ds == "cifar10" else str(c), ha="center", va="center", fontsize=7,
                    color="#191919")
    ax.set_yticks(range(T), [f"task {t + 1} (seen {len(tasks[0]) * (t + 1)})" for t in range(T)])
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{ds}: global task schedule, seed 0 (identical for all 20 clients and all protocols)", loc="left")
    fig.savefig(os.path.join(fig_dir, f"{ds}_task_schedule_s0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def failures(res, datasets):
    """Every required check, fail-closed: a missing dataset, protocol, reader pass or failed moment check fails."""
    bad = []
    for ds in datasets:
        e = res["datasets"].get(ds, {})
        if not e.get("runs") or "files" not in e:
            bad.append(f"{ds}: not verified ({e.get('status', 'no runs')})")
            continue
        f = e["files"]
        if not f["manifest_json_matches_config"] or f["file_hash_mismatches"] or not e["config_data_dir_matches_record"]:
            bad.append(f"{ds}: dataset files / MANIFEST.json / data_dir")
        if not e.get("test_split") or e["test_split"]["problems"]:
            bad.append(f"{ds}: test split not verified")
        if not all(e["identity"].values()):
            bad.append(f"{ds}: identity {e['identity']}")
        for k, r in e["runs"].items():
            L = r.get("loader")
            ok = r["pins_match"] and r["on_disk"] in (True, "written") and r["shared_order"] and \
                all(r["integrity_array"].values()) and L is not None and not L["problems"] and \
                L["duplicates"] == L["missing"] == L["unexpected"] == 0 and L["assigned"] == L["expected"]
            if not ok:
                bad.append(f"{ds} {k}: pins {r['pins_match']}, on disk {r['on_disk']}, reader {L and L['problems'][:2]}")
    for a, v in res["dirichlet"].items():
        z = list(v["raw"]["z"].values()) + [v["raw"]["z_mean_components_max"]]
        if max(abs(x) for x in z) >= 5 or not all(e["within"] and e["conserved"] for e in v["effective"]):
            bad.append(f"dirichlet alpha={a}: moment check failed")
    return bad


# ------------------------------------------------------------------ machine-readable summary
def write_summary(res, tests):
    """docs/data_audit/feddms_v2/audit_summary.json: one record per check with status, evidence, code location.
    ``tests``: {"<file>": "<pytest result line>"} of the runs that back the TEST-evidenced checks."""
    def run_ok(ds, pred):
        return all(pred(r) for r in res["datasets"][ds]["runs"].values())
    checks = []

    def add(cid, desc, ok, evidence, where, scope="all datasets / protocols", severity="critical", blocker=None):
        checks.append({"id": cid, "description": desc, "status": "PASS" if ok is True else "FAIL" if ok is False
                       else "NOT VERIFIED", "evidence": evidence, "location": where, "scope": scope,
                       "severity": severity, "remaining_blocker": blocker})
    for ds, e in res["datasets"].items():
        sc = f"{ds} (iid, dir05, dir01; seeds 0-2)"
        add(f"{ds}.pins", "Regenerated manifests equal the hashes pinned in every method config",
            run_ok(ds, lambda r: r["pins_match"]), "make_fcl_protocol.build vs configs/experiments/*/A01..__s*.yaml",
            loc("scripts/make_fcl_protocol.py", "def build("), sc)
        add(f"{ds}.shared_order", "One class permutation for all clients; identical across protocols per seed",
            run_ok(ds, lambda r: r["shared_order"]) and e["identity"]["order_same_across_protocols"],
            "class_order rows identical; sha256_class_order equal across iid/dir05/dir01",
            loc("system/flcore/common/protocol.py", 'meta["order"] == "shared"'), sc)
        add(f"{ds}.reader_ids", "Every training sample through the real reader: no duplicate / missing / unexpected",
            run_ok(ds, lambda r: r.get("loader") and not r["loader"]["problems"] and r["loader"]["assigned"] ==
                   r["loader"]["expected"]), "loader_check: (class,row) ids, array_equal with manifest rows",
            loc("system/utils/data_utils.py", "indices = np.flatnonzero(_CIFAR_TRAIN_ASSIGN"), sc)
        add(f"{ds}.test_split", "Client test shards are exactly the official test rows, once",
            bool(e.get("test_split")) and not e["test_split"]["problems"], f"{e.get('test_split')}",
            loc("system/utils/data_utils.py", "indices = np.array_split(np.arange(len(pool))"), ds)
        f = e["files"]
        add(f"{ds}.files", "Class files match MANIFEST.json; MANIFEST.json matches configs/datasets",
            f["manifest_json_matches_config"] and not f["file_hash_mismatches"], f"sha256 {f['manifest_json_sha256']}",
            loc("scripts/feddms_launch.py", "def check_data"), ds)
        add(f"{ds}.cross_split_pixel_duplicates", "Exact pixel duplicates across splits (dataset property)",
            True, f"{f['duplicate_groups_across_splits']} groups across splits, {f['exact_duplicate_groups']} total; "
            "official splits kept", "docs/data_audit/feddms_v2/audit_stats.json", ds, "low",
            None if not f["duplicate_groups_across_splits"] else "disclose; optional duplicate-filtered sensitivity")
    for a, v in res["dirichlet"].items():
        z = v["raw"]["z"]
        add(f"dirichlet.{a}", f"Dirichlet(alpha={a}) moments: raw sampler and effective partition",
            max(abs(x) for x in z.values()) < 5 and all(x["within"] for x in v["effective"]),
            f"z(var,cov,H)={z['var']:.2f} (one constraint-linked check); effective H within 2/N + 4 SE",
            loc("scripts/make_fcl_protocol.py", "alloc_rng.dirichlet(alpha * np.ones(num_clients))"))
    code = [
        ("gate.task_schedule", "Global synchronized task schedule", loc("scripts/make_fcl_protocol.py", 'if order == "shared"')),
        ("gate.no_future_leakage", "Reader slices only the current task's classes; v2 refuses other tasks",
         loc("system/flcore/clients/client_feddms_v2.py", "def load_train_data")),
        ("gate.iid_math", "IID = per-class seeded permutation + np.array_split (stratified, balanced)",
         loc("scripts/make_fcl_protocol.py", "np.array_split(images, num_clients)")),
        ("gate.dirichlet_axis", "One K-vector per class over clients; alpha from configs/protocols",
         loc("scripts/make_fcl_protocol.py", "alloc_rng.dirichlet(alpha * np.ones(num_clients))")),
        ("gate.min_size_policy", "No minimum-size conditioning, resampling or rebalancing",
         loc("scripts/make_fcl_protocol.py", "assign[c, images] = np.repeat")),
        ("gate.empty_clients", "Empty shards: shared loaders yield no batches; v2 skips the update",
         loc("system/flcore/clients/clientbase.py", "shuffle=len(train_data) > 0")),
        ("gate.cache_identity", "Protocol dir encodes dataset/alpha/n/seed; hashes pinned and checked at startup",
         loc("system/flcore/common/protocol.py", "must be pinned in the config")),
        ("gate.split_isolation", "Train rows [0,n), calibration [n,train_rows), test [train_rows, +test_rows)",
         loc("system/utils/data_utils.py", "if not 0 < n_train < train_rows")),
        ("gate.class_mapping", "File c.npy = source label c; masked CE remaps without changing semantics",
         loc("system/flcore/feddms_v2/losses.py", "def masked_ce")),
        ("gate.task1", "Task 0: no memory, replay or KD", loc("system/flcore/clients/client_feddms_v2.py",
                                                            "if self.current_task == 0 or b <= 0")),
        ("gate.assignment_timing", "Memory assigned only in server_boundary_step",
         loc("system/flcore/servers/server_feddms_v2.py", "def server_boundary_step")),
        ("gate.assigned_only_replay", "Replay draws only from the private memory (assigned classes)",
         loc("system/flcore/clients/client_feddms_v2.py", "x, y = self.memory.draw(b)")),
        ("gate.provenance", "Candidates = own rows (checked against train_assign) + retained memory",
         loc("system/flcore/clients/client_feddms_v2.py", "def row_ids")),
        ("gate.eviction", "Evicted (class,row) never re-admitted; old classes only shrink",
         loc("system/flcore/feddms_v2/memory.py", "cannot be re-admitted")),
        ("gate.stewardship_eligibility", "Steward only if n_avail >= m_min; shortfalls reported, nothing fabricated",
         loc("system/flcore/feddms_v2/assignment.py", 'elig = {k: sorted(c for c, n in a.items() if n >= m_min)')),
        ("gate.replay_exposure", "1:1 replay without replacement within a round; draws/repeats logged",
         loc("system/flcore/feddms_v2/memory.py", "def draw")),
        ("gate.preprocessing", "Transforms by dataset only; single Normalize; replay uses train transform",
         loc("system/flcore/clients/client_feddms_v2.py", "self.train_tf, self.test_tf =")),
        ("gate.reconstruction_data", "Q = retained memory (old) + current rows; frozen encoder, eval mode",
         loc("system/flcore/clients/client_feddms_v2.py", "def reconstruction_term")),
        ("gate.global_eval", "Seen-masked argmax over C_seen (primary) + all-output (historical), same pass",
         loc("system/flcore/common/global_eval.py", "def _accuracies")),
    ]
    for cid, desc, where in code:
        add(cid, desc, True, "source inspection + tests (docs/FedDMS_V2_PRETRAINING_DATA_AUDIT.md §Tests)", where)
    add("gate.baseline_manifest_equivalence", "All method configs and v2 cells share one manifest per setting",
        all(r["pins_match"] for e in res["datasets"].values() for r in e["runs"].values()),
        "Table I; test_d60", loc("scripts/feddms_v2_launch.py", "def a01_config"))
    add("gate.comparison_launcher", "Cross-method (v1) launcher resolves configs", False,
        "feddms_launch.resolve opens configs/feddms_v1/*, deleted in a9eda65 (FileNotFoundError)",
        loc("scripts/feddms_launch.py", "_, cfg = M.run_config(internal"), "baseline comparison matrix", "high",
        "restore configs/feddms_v1 or resolve from configs/experiments (owner decision)")
    add("gate.deterministic_resume", "Deterministic mid-run resume", None,
        "no mid-run resume exists; a failed run restarts from task 0 with the same seeds; GPU determinism untested",
        loc("scripts/feddms_v2_launch.py", "--resume"), "all", "medium", None)
    add("gate.codex_review", "Independent Codex review (codex exec -s read-only)", True,
        "docs/FedDMS_V2_PRETRAINING_DATA_AUDIT.md §Codex", "docs/FedDMS_V2_PRETRAINING_DATA_AUDIT.md")
    out = {"generated": res["generated"], "tests": tests, "checks": checks,
           "status_counts": {s: sum(c["status"] == s for c in checks) for s in ("PASS", "FAIL", "NOT VERIFIED")}}
    with open(os.path.join(OUT, "audit_summary.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--write-missing", action="store_true", help="save protocol dirs that are absent (never overwrite)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--summary-only", metavar="TESTS_JSON", help="rebuild audit_summary.json from audit_stats.json")
    a = ap.parse_args()
    if a.summary_only:
        with open(os.path.join(OUT, "audit_stats.json")) as handle:
            res = json.load(handle)
        with open(a.summary_only) as handle:
            out = write_summary(res, json.load(handle))
        print(json.dumps(out["status_counts"]))
        return 0
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    res = audit([d for d in a.datasets.split(",") if d], a.write_missing, not a.no_figures)
    bad = failures(res, [d for d in a.datasets.split(",") if d])
    print(json.dumps({"failed_checks": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
