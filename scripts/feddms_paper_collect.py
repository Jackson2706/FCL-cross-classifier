"""Paper result collection for the FedDMS v2 campaign (scripts/feddms_paper.py --collect). Starts nothing.

A(t, j) = seen-masked global accuracy on task j after the task-t boundary step (global_acc_matrix_post_seen_masked.csv;
each cell is the accuracy over that task's test images, tasks have equal test sizes, so task-balanced = sample-weighted).
Missing measurements stay missing (None / empty cells), never 0.
"""

import csv
import json
import os
import statistics

import feddms_results as R

METRICS = ("FAA", "AIA", "FF", "OldAcc", "NewAcc", "H")


# ---------------------------------------------------------------- metrics
def metrics(A):
    """A: lower-triangular list of rows, A[t][j] for j <= t. Returns FAA, AIA, FF, OldAcc, NewAcc, H."""
    T = len(A)
    if T == 0 or any(len(A[t]) < t + 1 for t in range(T)):
        return {k: None for k in METRICS}
    last = A[T - 1]
    faa = sum(last[:T]) / T
    aia = sum(sum(A[t][:t + 1]) / (t + 1) for t in range(T)) / T
    ff = (sum(max(A[t][j] for t in range(j, T - 1)) - last[j] for j in range(T - 1)) / (T - 1)) if T > 1 else None
    old = sum(last[:T - 1]) / (T - 1) if T > 1 else None
    new = last[T - 1]
    h = None if old is None else (0.0 if old + new == 0 else 2 * old * new / (old + new))
    return {"FAA": faa, "AIA": aia, "FF": ff, "OldAcc": old, "NewAcc": new, "H": h}


def read_matrix(path):
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return [[float(x) for x in row if x != ""] for row in csv.reader(handle) if row]


def _jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_row(run, adir):
    """One canonical run: identity, accuracy metrics, matrices, memory and resource measurements."""
    row = dict(name=run["name"], seed=run["seed"], method=run["method"], dataset=run["dataset"],
               protocol=run["protocol"], memory=run["memory"], cell=run["cell"], variant=run["variant"],
               vary=run["vary"], suites=run["suites"], sci=run["sci"], result_dir=None)
    rdir = R.find_result_dir(adir) if adir else None
    if not rdir:
        return dict(row, **{k: None for k in METRICS})
    row["result_dir"] = rdir
    A = read_matrix(os.path.join(rdir, "global_acc_matrix_post_seen_masked.csv"))
    row.update(metrics(A or []))
    row["matrix"] = A
    s = R.read_json(os.path.join(rdir, "run_summary.json"), {}) or {}
    comm = s.get("communication") or {}
    row.update(runtime_seconds=s.get("wall_seconds"), peak_vram_mib=s.get("peak_gpu_allocated_mib"),
               peak_host_mib=s.get("peak_cpu_rss_mib"), exemplar_bytes=s.get("historical_exemplar_bytes_as_stored"),
               generator_bytes=s.get("generator_bytes"), teacher_bytes=s.get("historical_teacher_bytes"),
               auxiliary_bytes=s.get("total_auxiliary_bytes"),
               communication_bytes=int(comm["total_mb"] * 1024 ** 2) if "total_mb" in comm else None)  # MiB field
    mem = _jsonl(os.path.join(rdir, "v2_memory.jsonl"))
    if mem:
        last = mem[-1]
        per_class = {int(c): n for c, n in last.get("federation_per_class", {}).items()}
        stewards = {}
        for k, classes in last.get("assign", {}).items():
            for c in classes:
                stewards[int(c)] = stewards.get(int(c), 0) + 1
        cfg = run["cfg"]
        n_hist = int(cfg["num_classes"]) - int(cfg["cpt"])  # every class learned before the final task
        hist = sorted(per_class)
        row.update(occupancy=sum(per_class.values()),
                   class_coverage=sum(per_class[c] > 0 for c in hist) / n_hist if n_hist else None, uncovered_classes=n_hist - sum(per_class[c] > 0 for c in hist),
                   effective_stewards=(sum(stewards.values()) / len(stewards)) if stewards else None,
                   assign=last.get("assign"), per_class=per_class)
    ev = _jsonl(os.path.join(rdir, "v2_global_eval.jsonl"))
    last = max((e["task"] for e in ev), default=None)
    row["rec_pre"] = row["rec_post"] = None  # final boundary: pre_rec, then the same round's evaluation after it
    for e, nxt in zip(ev, ev[1:]):
        if e.get("phase") == "pre_rec" and e.get("task") == last and nxt.get("phase") == "round" \
                and nxt.get("global_round") == e.get("global_round"):
            row["rec_pre"], row["rec_post"] = (statistics.fmean(x["task_acc_seen"]) for x in (e, nxt))
    rec = _jsonl(os.path.join(rdir, "v2_reconstruction.jsonl"))
    if rec:
        row["rec_objective"] = [(r["F"][0], r["F"][-1]) for r in rec if r.get("F")]
    return row


# ------------------------------------------------------------ statistics
def aggregate(rows, key=("method", "dataset", "protocol", "memory", "variant")):
    """mean, sample sd (ddof=1, only with >= 2 valid seeds) and valid-seed count per configuration."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key), []).append(r)
    out = []
    for k, rs in groups.items():
        rec = dict(zip(key, k), seeds=sorted(r["seed"] for r in rs))
        for m in METRICS:
            vals = [r[m] for r in rs if r.get(m) is not None]
            rec[f"{m}_n"] = len(vals)
            rec[f"{m}_mean"] = statistics.fmean(vals) if vals else None
            rec[f"{m}_sd"] = statistics.stdev(vals) if len(vals) >= 2 else None
        out.append(rec)
    return out


def paired(rows, reference="FedDMS", metric="FAA"):
    """Per-seed differences reference - other over identical (dataset, protocol, memory, seed) settings."""
    ref = {(r["dataset"], r["protocol"], r["memory"], r["seed"]): r for r in rows
           if r["method"] == reference and r["variant"] == "Full" and r.get(metric) is not None}
    out = {}
    for r in rows:
        k = (r["dataset"], r["protocol"], r["memory"], r["seed"])
        if r["method"] == reference or k not in ref or r.get(metric) is None or "main" not in r["suites"]:
            continue
        out.setdefault((r["method"], r["dataset"], r["protocol"], r["memory"]), []).append(ref[k][metric] - r[metric])
    return [dict(method=m, dataset=d, protocol=p, memory=mem, n=len(v), diff_mean=statistics.fmean(v),
                 diff_sd=statistics.stdev(v) if len(v) >= 2 else None, diffs=v)
            for (m, d, p, mem), v in sorted(out.items())]


# ---------------------------------------------------------------- tables
TABLES = {  # name: (suite, columns)
    "table1_main": ("main", ["method", "dataset", "protocol", "FAA", "FF"]),
    "table2_memory": ("memory", ["method", "memory", "FAA", "FF"]),
    "table3_stewardship": ("stewardship", ["variant", "FAA", "FF", "OldAcc", "NewAcc", "H", "occupancy",
                                           "class_coverage"]),
    "table4_reconstruction": ("reconstruction", ["variant", "FAA", "rec_pre", "rec_post", "FF", "OldAcc", "NewAcc",
                                                 "H"]),
    "table5_sensitivity": ("sensitivity", ["variant", "FAA", "FF", "OldAcc", "NewAcc", "H"]),
    "table6_retention": ("main", ["method", "dataset", "protocol", "FAA", "OldAcc", "NewAcc", "FF", "first_task"]),
    "table7_resources": ("main", ["method", "dataset", "protocol", "exemplar_bytes", "generator_bytes",
                                  "auxiliary_bytes", "communication_bytes", "peak_vram_mib", "runtime_seconds", "FAA"]),
}


def _fmt(v):
    if v is None:
        return ""
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_table(rows, cols, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    with open(stem + ".csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(cols)
        w.writerows([[_fmt(r.get(c)) for c in cols] for r in rows])
    with open(stem + ".json", "w") as handle:
        json.dump([{c: r.get(c) for c in cols} for r in rows], handle, indent=1, default=str)
    with open(stem + ".md", "w") as handle:
        handle.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        handle.writelines("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in rows)
    with open(stem + ".tex", "w") as handle:
        handle.write("\\begin{tabular}{" + "l" * len(cols) + "}\n\\hline\n" + " & ".join(cols).replace("_", "\\_")
                     + " \\\\\n\\hline\n")
        handle.writelines(" & ".join(_fmt(r.get(c)).replace("_", "\\_") for c in cols) + " \\\\\n" for r in rows)
        handle.write("\\hline\n\\end{tabular}\n")


def tables(rows, out):
    for r in rows:
        if "first_task" not in r:
            r["first_task"] = r["matrix"][-1][0] if r.get("matrix") else None
    for name, (suite, cols) in TABLES.items():
        sel = [r for r in rows if suite in r["suites"]]
        extra = [f"{c}_sd" for c in cols if any(f"{c}_sd" in r for r in sel)] + (["n"] if any("n" in r for r in sel) else [])
        write_table(sel, cols + extra, os.path.join(out, name))


NUMERIC = METRICS + ("first_task", "rec_pre", "rec_post", "occupancy", "class_coverage", "runtime_seconds",
                     "peak_vram_mib", "exemplar_bytes", "generator_bytes", "auxiliary_bytes", "communication_bytes")


def grouped(rows):
    """One row per configuration over seeds: means in the metric columns, ``<m>_sd`` (ddof=1, >= 2 seeds), ``n``."""
    groups = {}
    for r in rows:
        groups.setdefault(r["name"].rsplit("_S", 1)[0], []).append(r)
    out = []
    for name, rs in groups.items():
        drop = ("seed", "matrix", "result_dir", "assign", "per_class")  # per-seed stewardship data: seed figures only
        g = {k: v for k, v in rs[0].items() if k not in NUMERIC and k not in drop}
        g.update(name=name, n=len(rs), seeds=sorted(r["seed"] for r in rs))
        mats = [r["matrix"] for r in rs if r.get("matrix")]
        if mats and all(len(m) == len(mats[0]) for m in mats):  # seed-mean trajectory for the figures
            g["matrix"] = [[statistics.fmean(m[t][j] for m in mats) for j in range(t + 1)] for t in range(len(mats[0]))]
        for r in rs:
            r.setdefault("first_task", r["matrix"][-1][0] if r.get("matrix") else None)
        for m in NUMERIC:
            vals = [r[m] for r in rs if r.get(m) is not None]
            g[m] = statistics.fmean(vals) if vals else None
            if m in METRICS:
                g[f"{m}_sd"] = statistics.stdev(vals) if len(vals) >= 2 else None
        out.append(g)
    return out


# --------------------------------------------------------------- figures
def figures(rows, out):
    """Figures computable from logged outputs; returns {figure: path or reason it was not drawn}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    made = {}

    def save(fig, name):
        path = os.path.join(out, name + ".pdf")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        made[name] = path

    main = [r for r in rows if "main" in r["suites"] and r.get("matrix")]
    if main:  # 1 accuracy trajectories: seen-class average after each task
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for r in main:
            ax.plot([sum(row) / len(row) for row in r["matrix"]], marker="o", label=r["name"])
        ax.set(xlabel="task", ylabel="seen-class accuracy")
        ax.legend(fontsize=5)
        save(fig, "fig01_accuracy_trajectories")
    memory = [r for r in rows if "memory" in r["suites"] and r.get("FAA") is not None]
    for metric, name in (("FAA", "fig02_memory_vs_accuracy"), ("FF", "fig03_memory_vs_forgetting")):
        if memory:
            fig, ax = plt.subplots(figsize=(4, 3))
            for m in sorted({r["method"] for r in memory}):
                pts = sorted((r["memory"], r[metric]) for r in memory if r["method"] == m and r[metric] is not None)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=m)
            ax.set(xscale="log", xlabel="memory per client", ylabel=metric)
            ax.legend()
            save(fig, name)
    steward = [r for r in rows if r.get("assign")]
    if steward:  # 4 heatmap, 5 coverage, 6 effective stewards (FedDMS Full runs)
        r = next((x for x in steward if x["variant"] == "Full"), steward[0])
        classes = sorted({c for v in r["assign"].values() for c in v})
        clients = sorted(r["assign"], key=int)
        grid = [[int(c in r["assign"][k]) for c in classes] for k in clients]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.imshow(grid, aspect="auto", cmap="Greys")
        ax.set(xlabel="historical class (index)", ylabel="client", title=r["name"])
        save(fig, "fig04_stewardship_heatmap")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(range(len(r["per_class"])), [r["per_class"][c] for c in sorted(r["per_class"])])
        ax.set(xlabel="historical class (index)", ylabel="retained exemplars (federation)")
        save(fig, "fig05_class_coverage")
        counts = [sum(c in v for v in r["assign"].values()) for c in classes]
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(counts, bins=range(0, max(counts) + 2))
        ax.set(xlabel="stewards per class", ylabel="classes")
        save(fig, "fig06_effective_stewards")
    made.setdefault("fig07_gradient_conflict", "not drawn: per-pair conflict statistics are not logged by v2 runs")
    rec = [r for r in rows if "reconstruction" in r["suites"] and r.get("rec_pre") is not None]
    if rec:  # 8 reconstruction pre/post at the final boundary (v2 pre_rec / post evaluations); no bar = not measured
        fig, ax = plt.subplots(figsize=(5, 3))
        xs = range(len(rec))
        ax.bar([x - 0.2 for x in xs], [r["rec_pre"] for r in rec], 0.4, label="before reconstruction")
        ax.bar([x + 0.2 for x in xs], [r["rec_post"] for r in rec], 0.4, label="after")
        ax.set_xticks(list(xs), [r["variant"] for r in rec], rotation=60, fontsize=6)
        ax.legend()
        save(fig, "fig08_reconstruction_pre_post")
    sp = [r for r in rows if r.get("OldAcc") is not None]
    if sp:  # 9 stability-plasticity
        fig, ax = plt.subplots(figsize=(4, 4))
        for r in sp:
            ax.scatter(r["NewAcc"], r["OldAcc"], s=10)
        ax.set(xlabel="NewAcc", ylabel="OldAcc")
        save(fig, "fig09_stability_plasticity")
    res = [r for r in rows if r.get("runtime_seconds") is not None and r.get("FAA") is not None]
    if res:  # 10 resource-accuracy
        fig, ax = plt.subplots(figsize=(4, 3))
        for r in res:
            ax.scatter(r["runtime_seconds"] / 3600, r["FAA"], s=10)
        ax.set(xlabel="runtime (h)", ylabel="FAA")
        save(fig, "fig10_resource_accuracy")
    return made


# ---------------------------------------------------------------- entry
def collect(runs, seeds, root):
    from feddms_paper import status
    rows = []
    for run in runs:
        if run["seed"] not in seeds:
            continue
        verified_attempt = run.get("verified_attempt")
        st, det = ("completed", verified_attempt) if verified_attempt else status(run, root)
        rows.append(dict(run_row(run, det if st == "completed" else None), status=st))
    cols = ["name", "seed", "method", "dataset", "protocol", "memory", "variant", "status", *METRICS, "result_dir"]
    for seed in seeds:
        mine = [r for r in rows if r["seed"] == seed]
        out = os.path.join(root, f"seed_{seed}")
        os.makedirs(out, exist_ok=True)
        write_table(mine, cols, os.path.join(out, "summary"))
        done = [r for r in mine if r["status"] == "completed"]
        tables(done, os.path.join(out, "paper_tables"))
        figures(done, os.path.join(out, "figures"))
    if len(seeds) > 1:
        out = os.path.join(root, "aggregate")
        done = [r for r in rows if r["status"] == "completed"]
        agg = aggregate(done)
        write_table(agg, list(agg[0]) if agg else ["method"], os.path.join(out, "summary"))
        pairs = paired(done)
        write_table(pairs, ["method", "dataset", "protocol", "memory", "n", "diff_mean", "diff_sd"],
                    os.path.join(out, "paired_comparisons"))
        tables(grouped(done), os.path.join(out, "paper_tables"))
        figures(grouped(done), os.path.join(out, "figures"))
        missing = [r["name"] for r in rows if r["status"] != "completed"]
        R.write_json_atomic(os.path.join(out, "completion_report.json"),
                            {"seeds": seeds, "completed": len(done), "missing": missing})
    print(f"collected {sum(r['status'] == 'completed' for r in rows)}/{len(rows)} runs for seeds {seeds} "
          f"under {os.path.relpath(root, R.REPO)}")
    return 0
