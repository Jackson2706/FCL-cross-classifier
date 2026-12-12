#!/usr/bin/env python3
"""Generate ICLR'27 rebuttal result tables from recorded runner artifacts only.

Reads every ``<runs_root>/<family>/<variant>/seed_<s>/`` (status.json, manifest.json,
metrics.json, accuracy_matrix.csv). Writes ``results.json``, ``results.csv`` and
``results.md`` to ``--out``. Accuracy is reported in percent and forgetting in
percentage points (stored values are fractions). Paired differences use runs of
the same family with the same seed and identical protocol-file hashes; the
interval is a two-sided 95% t interval and the test an exact sign-flip test
(min attainable p with n=5 is 2/32 = 0.0625). Preliminary runs go to a separate
pilot table and never into scientific rows.
"""

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def load_runs(roots):
    runs = []
    for root in roots:
        for status_path in sorted(Path(root).glob("*/*/seed_*/status.json")):
            directory = status_path.parent
            status = json.loads(status_path.read_text())
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text())
            run = {
                "dir": str(directory), "family": manifest["family"], "variant": manifest["variant"],
                "seed": manifest["seed"], "run_id": manifest["run_id"], "status": status.get("status"),
                # Pilot = reduced budget declared in the matrix. Launching a subset of declared seeds
                # (cli_seed_reduction) only means "seeds still pending", reported as completed/target.
                "preliminary": bool(manifest.get("preliminary")) and not manifest.get("cli_seed_reduction"),
                "declared_seeds": manifest.get("declared_seeds"),
                "protocol": json.dumps({k: v.get("sha256") for k, v in manifest.get("protocol_inputs", {}).items()},
                                       sort_keys=True),
                "code_tree_sha256": manifest.get("code_tree_sha256"),
            }
            metrics_path = directory / "metrics.json"
            if run["status"] == "completed" and metrics_path.is_file():
                summary = json.loads(metrics_path.read_text())["global"]
                run["acc_pct"] = 100.0 * summary["average_accuracy"]
                run["forgetting_pp"] = 100.0 * summary["forgetting"]
                server = directory / "server_output" / "paper_v1_log.json"
                if server.is_file():
                    records = json.loads(server.read_text())
                    run["server_seconds"] = sum(r.get("resources", {}).get("seconds", 0.0) for r in records)
                    run["peak_server_vram_mib"] = max(
                        (r.get("resources", {}).get("peak_allocated_mib", 0.0) for r in records), default=None)
            runs.append(run)
    return runs


def sign_flip_p(diffs):
    observed = abs(sum(diffs))
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return 1.0
    extreme = sum(abs(sum(s * d for s, d in zip(signs, nonzero))) >= observed - 1e-12
                  for signs in itertools.product((1, -1), repeat=len(nonzero)))
    return extreme / 2 ** len(nonzero)


def describe(values):
    if not values:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(values), "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None}


def summarize(runs, reference="full_reference"):
    rows, pairs = [], []
    groups = {}
    for run in runs:
        groups.setdefault((run["family"], run["variant"], run["preliminary"]), []).append(run)
    for (family, variant, preliminary), members in sorted(groups.items()):
        done = sorted((r for r in members if r["status"] == "completed"), key=lambda r: r["seed"])
        rows.append({
            "family": family, "variant": variant, "preliminary": preliminary,
            "target_seeds": len(members[0]["declared_seeds"] or []), "completed": len(done),
            "statuses": {s: sum(r["status"] == s for r in members) for s in {r["status"] for r in members}},
            "per_seed": [{"seed": r["seed"], "acc_pct": r["acc_pct"], "forgetting_pp": r["forgetting_pp"],
                          "server_seconds": r.get("server_seconds"), "run_id": r["run_id"]} for r in done],
            "acc": describe([r["acc_pct"] for r in done]),
            "forgetting": describe([r["forgetting_pp"] for r in done]),
        })
        if variant == reference or preliminary:
            continue
        # Reference cell: same seed and protocol hashes; any family (identical cells are run once).
        refs = {(r["seed"], r["protocol"]): r for r in runs
                if r["variant"] == reference and r["preliminary"] == preliminary and r["status"] == "completed"}
        matched = [(r, refs[(r["seed"], r["protocol"])]) for r in done if (r["seed"], r["protocol"]) in refs]
        for metric in ("acc_pct", "forgetting_pp"):
            diffs = [r[metric] - ref[metric] for r, ref in matched]
            stats = describe(diffs)
            if stats["n"] >= 2:
                half = T95[stats["n"] - 1] * stats["sd"] / math.sqrt(stats["n"])
                stats["ci95"] = [stats["mean"] - half, stats["mean"] + half]
            stats["sign_flip_p"] = sign_flip_p(diffs) if diffs else None
            pairs.append({"family": family, "variant": variant, "reference": reference, "metric": metric,
                          "seeds": [r["seed"] for r, _ in matched], "diffs": diffs, **stats})
    return rows, pairs


def fmt(stats, digits=2):
    if stats["mean"] is None:
        return "N/A (no completed run)"
    sd = "N/A (n=1)" if stats["sd"] is None else f"{stats['sd']:.{digits}f}"
    return f"{stats['mean']:.{digits}f} ± {sd}"


def markdown(rows, pairs):
    lines = ["<!-- generated by Source/scripts/report_iclr2027.py; do not edit by hand -->", ""]
    for preliminary, title in ((False, "Scientific runs"), (True, "Pilot / reduced-budget runs (not evidence)")):
        subset = [r for r in rows if r["preliminary"] == preliminary]
        lines += [f"## {title}", ""]
        if not subset:
            lines += ["None recorded.", ""]
            continue
        lines += ["| Family | Variant | Seeds (completed/target) | Acc % mean ± SD | Forgetting pp mean ± SD | Per-seed acc % | Per-seed forgetting pp | Statuses |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in subset:
            per_acc = ", ".join(f"s{p['seed']}:{p['acc_pct']:.2f}" for p in r["per_seed"]) or "—"
            per_fgt = ", ".join(f"s{p['seed']}:{p['forgetting_pp']:.2f}" for p in r["per_seed"]) or "—"
            lines.append(f"| {r['family']} | {r['variant']} | {r['completed']}/{r['target_seeds']} | {fmt(r['acc'])} | "
                         f"{fmt(r['forgetting'])} | {per_acc} | {per_fgt} | {r['statuses']} |")
        lines.append("")
    lines += ["## Paired differences vs full_reference (same family, seed, protocol hashes)", ""]
    if not pairs:
        lines += ["No matched pairs yet.", ""]
    else:
        lines += ["| Family | Variant | Metric | n | Mean diff | SD | 95% t-CI | Exact sign-flip p | Per-seed diffs |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for p in pairs:
            ci = "N/A" if "ci95" not in p else f"[{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}]"
            mean = "N/A" if p["mean"] is None else f"{p['mean']:.2f}"
            sd = "N/A" if p["sd"] is None else f"{p['sd']:.2f}"
            pval = "N/A" if p["sign_flip_p"] is None else f"{p['sign_flip_p']:.4f}"
            per = ", ".join(f"s{s}:{d:+.2f}" for s, d in zip(p["seeds"], p["diffs"])) or "—"
            lines.append(f"| {p['family']} | {p['variant']} | {p['metric']} | {p['n']} | {mean} | {sd} | {ci} | {pval} | {per} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows, pairs = summarize(load_runs(args.runs_root))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"rows": rows, "pairs": pairs}, indent=1))
    with open(out / "results.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "variant", "preliminary", "seed", "acc_pct", "forgetting_pp", "server_seconds", "run_id"])
        for r in rows:
            for p in r["per_seed"]:
                writer.writerow([r["family"], r["variant"], r["preliminary"], p["seed"], p["acc_pct"],
                                 p["forgetting_pp"], p["server_seconds"], p["run_id"]])
    (out / "results.md").write_text(markdown(rows, pairs))
    print(f"wrote {out}/results.md ({len(rows)} groups, {len(pairs)} paired contrasts)")


if __name__ == "__main__":
    main()
