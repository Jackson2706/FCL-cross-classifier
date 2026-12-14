#!/usr/bin/env python3
"""Paired seed-level statistics for FedDMS comparisons.

Input: run directories (local outputs are the source of truth), each holding
``global_summary.json`` and ``run_manifest.json`` (method_id, seed, protocol
hashes). For every pre-selected comparison (method A vs method B) on the same
protocol, differences are paired by seed and reported with:
  * mean paired difference and a paired 95% t-interval,
  * the exact two-sided sign-flip (randomisation) p-value over all 2^n sign
    patterns (with n = 3 seeds the smallest attainable p is 2/8 = 0.25),
  * Holm-adjusted p-values across the confirmatory family.
"""

import argparse
import itertools
import json
import math
import os

import numpy as np
from scipy import stats


def paired_ci(diffs, level=0.95):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return mean, (math.nan, math.nan)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return mean, (mean - half, mean + half)


def sign_flip_p(diffs):
    """Exact two-sided p: share of sign patterns with |mean| >= observed |mean|."""
    d = np.asarray(diffs, dtype=np.float64)
    observed = abs(d.mean())
    patterns = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    means = np.abs((patterns * d).mean(axis=1))
    return float(np.mean(means >= observed - 1e-12))


def holm(pvalues):
    """Holm step-down adjusted p-values, in input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def load_runs(dirs, metric):
    runs = {}
    for d in dirs:
        with open(os.path.join(d, "run_manifest.json")) as handle:
            man = json.load(handle)
        with open(os.path.join(d, "global_summary.json")) as handle:
            summ = json.load(handle)
        key = (man["method_id"], man.get("setting"), int(man["seed"]))
        if key in runs:
            raise ValueError(f"duplicate run for {key}: {d}")
        runs[key] = float(summ[metric])
    return runs


def compare(runs, a, b, setting):
    seeds = sorted({s for (m, st, s) in runs if m == a and st == setting} &
                   {s for (m, st, s) in runs if m == b and st == setting})
    diffs = [runs[(a, setting, s)] - runs[(b, setting, s)] for s in seeds]
    if not diffs:
        return None
    mean, ci = paired_ci(diffs)
    return {"a": a, "b": b, "setting": setting, "seeds": seeds, "diffs": diffs, "mean_diff": mean,
            "ci95": ci, "p_sign_flip": sign_flip_p(diffs), "min_attainable_p": 2.0 / 2 ** len(diffs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run directories (pinned list, never 'latest')")
    ap.add_argument("--comparisons", required=True, help="JSON list of [method_a, method_b, setting]")
    ap.add_argument("--metric", default="final_average_accuracy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.comparisons) as handle:
        family = json.load(handle)
    runs = load_runs(a.runs, a.metric)
    results = [r for r in (compare(runs, *c) for c in family) if r is not None]
    for r, adj in zip(results, holm([r["p_sign_flip"] for r in results])):
        r["p_holm"] = adj
    with open(a.out, "w") as handle:
        json.dump({"metric": a.metric, "comparisons": results}, handle, indent=1)
    for r in results:
        print(f"{r['a']} - {r['b']} [{r['setting']}] n={len(r['seeds'])}: {r['mean_diff']:+.4f} "
              f"CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_sign_flip']:.3f} holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
