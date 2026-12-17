#!/usr/bin/env python3
"""Collect, validate and aggregate FedDMS results (launcher runs + the historical CIFAR-100 matrix).

    python -B scripts/collect_results.py [--out outputs/feddms_results] [--phase exploratory|final]

Writes runs.{csv,json} (one row per run, every seed kept), groups.{csv,json} (mean and sample sd,
ddof=1, only for complete seed groups 0,1,2), paired.csv (FedDMS minus each comparator, per seed),
problems.csv (missing seeds, failures, duplicates, incompatible configs or hashes), tables.md and
tables.tex. Never picks among reruns by accuracy: of several COMPLETED attempts of one run the latest
is used and the others are listed as duplicates. Smoke runs (outputs/feddms_smoke) are never read.
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feddms_results as R  # noqa: E402

SEEDS = (0, 1, 2)
ENDPOINTS = ("avg_inc_acc", "final_avg_acc", "forgetting", "bwt", "old_acc", "new_acc", "earliest_task_acc",
             "old_new_gap", "final_avg_acc_pre", "calibration_avg_acc", "wall_seconds", "peak_gpu_mib",
             "communication_mb", "persistent_memory_bytes")
PAIRED_AGAINST = ("B03", "A02", "A03", "A05", "A07", "B02", "B04", "B05", "B06", "B07", "B08", "B09")
DATASET_ORDER = ("cifar10", "cifar100", "imagenet100_64")
PROTOCOL_ORDER = ("iid", "dir05", "dir01")


def protocol_matches(cfg):
    """The run's pinned partition hashes equal the arrays rebuilt from configs/protocols (False if unbuildable)."""
    sys.path.insert(0, os.path.join(R.REPO, "system"))
    import types
    from flcore.common import protocol
    try:
        order, assign, _ = protocol.arrays(types.SimpleNamespace(**cfg))
    except (protocol.ProtocolError, OSError, KeyError):
        return False
    return [protocol.array_sha256(order), protocol.array_sha256(assign)] == \
        [cfg.get("protocol_sha256_class_order"), cfg.get("protocol_sha256_train_assign")]


def discover(runs_root, matrix):
    """[(key, record)] for every COMPLETED run; problems for everything else."""
    found, problems = [], []
    for kdir in sorted(glob.glob(os.path.join(runs_root, "*", "*", "*", "seed_*"))):
        rel = os.path.relpath(kdir, runs_root).split(os.sep)
        key = (rel[0], rel[1], rel[2], int(rel[3][5:]))
        done = []
        for adir in R.attempts(kdir):
            status, st = R.attempt_status(adir, 5)
            if status == "COMPLETED":
                done.append(adir)
            elif status != "RUNNING":
                problems.append((key, status, os.path.relpath(adir, R.REPO)))
        if len(done) > 1:
            problems.append((key, "DUPLICATE", "; ".join(os.path.relpath(d, R.REPO) for d in done[:-1])
                             + " (superseded; latest attempt used)"))
        if done:
            adir = done[-1]
            cfg = R.load_config(os.path.join(adir, "resolved_config.yaml"))
            found.append((key, {"source": "run.sh", "attempt": adir, "result_dir": R.find_result_dir(adir),
                                "config": cfg, "phase": cfg.get("launch", {}).get("phase", "exploratory")}))
    for key, rec in matrix.items():
        if rec["status"] != "COMPLETED":
            if rec["status"] != "RUNNING":
                problems.append((key, rec["status"], rec["log"]))
            continue
        if any(k == key for k, _ in found):
            problems.append((key, "DUPLICATE", f"{rec['source']} run superseded by a run.sh run"))
            continue
        found.append((key, dict(rec, config=R.load_config(rec["config"]))))
    return found, problems


def row_of(key, rec):
    cfg = rec["config"]
    proto_name = cfg.get("protocol") or os.path.basename(cfg.get("protocol_dir", ""))
    hashes_ok = protocol_matches(cfg)
    m = R.metrics(rec["result_dir"])
    row = {"dataset": key[0], "protocol": key[1], "method": key[2], "seed": key[3], "phase": rec["phase"],
           "source": rec["source"], "scientific_config_sha256": R.scientific_hash(cfg),
           "protocol_files": proto_name, "protocol_hashes_match_rebuilt": hashes_ok,
           "result_dir": os.path.relpath(rec["result_dir"], R.REPO)}
    row.update({k: m.get(k) for k in ENDPOINTS})
    row["per_task_final"] = m["per_task_final"]
    row["acc_after_task"] = m["acc_after_task"]
    row["forgetting_after_task"] = m["forgetting_after_task"]
    return row


def aggregate(rows, problems):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["protocol"], r["method"], r["phase"]), []).append(r)
    out = []
    for (d, p, m, ph), rs in sorted(groups.items()):
        seeds = sorted(r["seed"] for r in rs)
        hashes = {r["scientific_config_sha256"] for r in rs}
        complete = tuple(seeds) == SEEDS
        g = {"dataset": d, "protocol": p, "method": m, "phase": ph, "seeds": seeds, "n": len(rs),
             "status": "COMPLETE" if complete and len(hashes) == 1 else
                       "INCOMPATIBLE_CONFIGS" if len(hashes) > 1 else "INCOMPLETE"}
        if len(hashes) > 1:
            problems.append(((d, p, m, None), "INCOMPATIBLE_CONFIGS", f"{len(hashes)} config versions across seeds"))
        if not complete:
            missing = [s for s in SEEDS if s not in seeds]
            problems.append(((d, p, m, None), "MISSING_SEEDS", f"missing seeds {missing} ({ph})"))
        if any(not r["protocol_hashes_match_rebuilt"] for r in rs):
            g["status"] = "PROTOCOL_HASH_MISMATCH"
            problems.append(((d, p, m, None), "PROTOCOL_HASH_MISMATCH", "pinned hashes differ from MANIFEST.json"))
        for e in ENDPOINTS:
            vals = [r[e] for r in sorted(rs, key=lambda r: r["seed"])]
            g[f"{e}_seeds"] = vals
            ok = g["status"] == "COMPLETE" and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
            g[f"{e}_mean"] = statistics.fmean(vals) if ok else None
            g[f"{e}_sd"] = statistics.stdev(vals) if ok else None  # sample sd, ddof = 1
        out.append(g)
    return out


def paired(rows, target="FedDMS"):
    by = {(r["dataset"], r["protocol"], r["method"], r["phase"], r["seed"]): r for r in rows}
    out = []
    for (d, p, m, ph, s), r in sorted(by.items()):
        if m != target:
            continue
        for other in PAIRED_AGAINST:
            o = by.get((d, p, other, ph, s))
            if o is None:
                continue
            out.append({"dataset": d, "protocol": p, "phase": ph, "seed": s, "comparator": other,
                        **{f"diff_{e}": (r[e] - o[e]) if r[e] is not None and o[e] is not None else None
                           for e in ("final_avg_acc", "avg_inc_acc", "forgetting")}})
    return out


def fmt(mean, sd, pct=True):
    if mean is None:
        return "TBD"
    k = 100 if pct else 1
    return f"{mean * k:.2f} ± {sd * k:.2f}"


def tables(groups):
    md, tex = [], []
    for ph in sorted({g["phase"] for g in groups}):
        for d in DATASET_ORDER:
            gs = [g for g in groups if g["dataset"] == d and g["phase"] == ph]
            if not gs:
                continue
            methods = sorted({g["method"] for g in gs})
            md.append(f"\n### {d} ({ph}) — mean ± sd over seeds 0,1,2 (%, TBD = incomplete)\n")
            head = "| Method | " + " | ".join(f"{p} AIA | {p} Final | {p} Forg." for p in PROTOCOL_ORDER) + " |"
            md += [head, "|" + "---|" * (1 + 3 * len(PROTOCOL_ORDER))]
            tex.append(f"% {d} ({ph})\n\\begin{{tabular}}{{l{'ccc' * len(PROTOCOL_ORDER)}}}\\toprule")
            for m in methods:
                cells = []
                for p in PROTOCOL_ORDER:
                    g = next((x for x in gs if x["method"] == m and x["protocol"] == p), None)
                    cells += [fmt(g and g["avg_inc_acc_mean"], g and g["avg_inc_acc_sd"]),
                              fmt(g and g["final_avg_acc_mean"], g and g["final_avg_acc_sd"]),
                              fmt(g and g["forgetting_mean"], g and g["forgetting_sd"])]
                md.append(f"| {m} | " + " | ".join(cells) + " |")
                tex.append(f"{m} & " + " & ".join(c.replace("±", "$\\pm$") for c in cells) + " \\\\")
            tex.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(md) + "\n", "\n".join(tex)


def write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(R.REPO, "outputs", "feddms_results"))
    ap.add_argument("--runs-root", default=R.RUNS_ROOT)
    ap.add_argument("--phase", choices=["exploratory", "final"], help="only this phase (default: all, never mixed)")
    ap.add_argument("--no-matrix", action="store_true", help="ignore the historical CIFAR-100 matrix")
    a = ap.parse_args(argv)
    found, problems = discover(a.runs_root, {} if a.no_matrix else R.matrix_runs())
    rows = [row_of(k, rec) for k, rec in found]
    rows = [r for r in rows if not a.phase or r["phase"] == a.phase]
    rows.sort(key=lambda r: (r["dataset"], r["protocol"], r["method"], r["seed"]))
    groups = aggregate(rows, problems)
    pairs = paired(rows)
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "runs.csv"), rows)
    write_csv(os.path.join(a.out, "groups.csv"), groups)
    write_csv(os.path.join(a.out, "paired.csv"), pairs)
    probs = [{"dataset": k[0], "protocol": k[1], "method": k[2], "seed": k[3], "problem": s, "detail": d}
             for k, s, d in problems]
    write_csv(os.path.join(a.out, "problems.csv"), probs)
    for name, data in (("runs.json", rows), ("groups.json", groups), ("paired.json", pairs), ("problems.json", probs)):
        R.write_json_atomic(os.path.join(a.out, name), data)
    md, tex = tables(groups)
    with open(os.path.join(a.out, "tables.md"), "w") as handle:
        handle.write("# Collected results (generated by scripts/collect_results.py; do not edit)\n" + md)
    with open(os.path.join(a.out, "tables.tex"), "w") as handle:
        handle.write(tex)
    complete = sum(g["status"] == "COMPLETE" for g in groups)
    print(f"{len(rows)} completed runs, {len(groups)} groups ({complete} complete 3-seed), {len(pairs)} paired rows, "
          f"{len(probs)} problems -> {os.path.relpath(a.out, R.REPO)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
