#!/usr/bin/env python
"""Validity-checked aggregation for rebuttal experiment runs."""

import argparse
import csv
import glob
import json
import math
import os
from collections import Counter
from pathlib import Path

try:
    from scripts.aggregate_seeds import aggregate_metrics, flatten, load_manifest_run
except ImportError:  # Support direct execution from the scripts directory.
    from aggregate_seeds import aggregate_metrics, flatten, load_manifest_run


VALIDITY_CONFIG_FIELDS = (
    "dataset",
    "algorithm",
    "num_tasks",
    "cpt",
    "num_clients",
    "class_order_path",
    "participation_schedule_path",
    "custom_schedule_path",
)
AGGREGATE_FIELDS = ("family", "variant", "metric", "mean", "std", "n", "display")


def _hashable(value):
    """Return a stable, hashable representation, including for structured values."""
    if isinstance(value, dict):
        return tuple(sorted((str(key), _hashable(child))
                            for key, child in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(child) for child in value)
    if isinstance(value, set):
        return tuple(sorted((_hashable(child) for child in value), key=repr))
    return value


def validity_key(manifest):
    """Identify run properties that must agree before metrics may be averaged."""
    config = manifest.get("effective_config") or {}
    if not isinstance(config, dict):
        config = {}
    return tuple(_hashable(config.get(field)) for field in VALIDITY_CONFIG_FIELDS) + (
        _hashable(manifest.get("git_commit")),
    )


def _all_finite(value):
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(child) for child in value)
    return True


def collect_runs(output_root, families=None, completed_only=True):
    """Load valid runner directories, recording skipped paths on ``.skipped``."""
    selected = set(families or [])
    runs = []
    skipped = []
    pattern = os.path.join(os.fspath(output_root), "*", "*", "seed_*")
    for run_dir in sorted(path for path in glob.glob(pattern) if os.path.isdir(path)):
        try:
            manifest_path = os.path.join(run_dir, "manifest.json")
            status_path = os.path.join(run_dir, "status.json")
            metrics_path = os.path.join(run_dir, "metrics.json")
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            if selected and manifest.get("family") not in selected:
                continue
            status = {}
            if os.path.isfile(status_path):
                with open(status_path, encoding="utf-8") as handle:
                    status = json.load(handle)
            if completed_only and status.get("status") != "completed":
                skipped.append({"run_dir": run_dir, "reason": "not_completed"})
                continue
            with open(metrics_path, encoding="utf-8") as handle:
                raw_metrics = json.load(handle)
            if not _all_finite(raw_metrics):
                skipped.append({"run_dir": run_dir, "reason": "non_finite_metrics"})
                continue
            run = load_manifest_run(run_dir, completed_only=completed_only)
            if run is None:
                skipped.append({"run_dir": run_dir, "reason": "failed_to_load"})
                continue
            # Keep the check close to the reused flattened representation as well.
            if any(not math.isfinite(value) for value in flatten(raw_metrics).values()):
                skipped.append({"run_dir": run_dir, "reason": "non_finite_metrics"})
                continue
            run["manifest"] = manifest
            run["validity_key"] = validity_key(manifest)
            runs.append(run)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            skipped.append({
                "run_dir": run_dir,
                "reason": "failed_to_load",
                "detail": str(error),
            })
    collect_runs.skipped = skipped
    return runs


collect_runs.skipped = []


def aggregate(runs):
    """Aggregate the largest validity-consistent subset of each run group."""
    groups = {}
    for run in runs:
        groups.setdefault((run["family"], run["variant"]), []).append(run)

    rows = []
    conflicts = []
    for (family, variant), group in sorted(groups.items()):
        counts = Counter(run["validity_key"] for run in group)
        # repr makes ties deterministic without imposing comparability on key values.
        chosen_key = sorted(counts, key=lambda key: (-counts[key], repr(key)))[0]
        chosen = [run for run in group if run["validity_key"] == chosen_key]
        if len(counts) > 1:
            rejected = [run for run in group if run["validity_key"] != chosen_key]
            detail = {
                "selected_count": len(chosen),
                "selected_seeds": sorted(run.get("seed") for run in chosen),
                "excluded_count": len(rejected),
                "excluded_seeds": sorted(run.get("seed") for run in rejected),
                "validity_key_counts": [
                    {"key": repr(key), "count": count}
                    for key, count in sorted(counts.items(), key=lambda item: repr(item[0]))
                ],
            }
            conflicts.append({
                "family": family,
                "variant": variant,
                "reason": "mixed_validity_keys",
                "detail": json.dumps(detail, sort_keys=True),
            })

        stats = aggregate_metrics([run["metrics"] for run in chosen])
        for metric, stat in sorted(stats.items()):
            mean_value = float(stat["mean"])
            std_value = (
                float(stat["std"]) if stat["std"] is not None else None
            )
            n = int(stat["n"])
            if n >= 2:
                display = f"{mean_value:.4f} ± {std_value:.4f}"
            elif n == 1:
                display = f"{mean_value:.4f} (1 seed)"
            else:
                display = "TBD"
            rows.append({
                "family": family,
                "variant": variant,
                "metric": metric,
                "mean": mean_value,
                "std": std_value,
                "n": n,
                "display": display,
            })
    return rows, conflicts


def expected_runs(matrix_path):
    """Return enabled family/variant/seed triples from the runner matrix."""
    try:
        try:
            from scripts.run_rebuttal_experiments import load_matrix
        except ImportError:
            from run_rebuttal_experiments import load_matrix
        _raw, runs = load_matrix(matrix_path)
        return {(run["family"], run["variant"], run["seed"]) for run in runs}
    except ImportError:
        import yaml
        with open(matrix_path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        expected = set()
        for family, spec in (raw.get("families") or {}).items():
            if not spec.get("enabled", False):
                continue
            for variant in (spec.get("variants") or {}):
                for seed in spec.get("seeds", []):
                    expected.add((family, variant, seed))
        return expected


def _write_csv(path, fieldnames, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _completion_state(output_root, families=None):
    selected = set(families or [])
    states = {}
    pattern = os.path.join(os.fspath(output_root), "*", "*", "seed_*")
    for run_dir in sorted(path for path in glob.glob(pattern) if os.path.isdir(path)):
        try:
            with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as handle:
                manifest = json.load(handle)
            family = manifest.get("family")
            if selected and family not in selected:
                continue
            triple = (family, manifest.get("variant"), manifest.get("seed"))
            with open(os.path.join(run_dir, "status.json"), encoding="utf-8") as handle:
                status = json.load(handle)
            states[triple] = status.get("status") == "completed"
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return states


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="outputs/rebuttal")
    parser.add_argument("--matrix", default="configs/rebuttal_experiments.yaml")
    parser.add_argument("--families", nargs="+")
    parser.add_argument(
        "--completed-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    runs = collect_runs(args.output_root, args.families, args.completed_only)
    rows, conflicts = aggregate(runs)
    expected = expected_runs(args.matrix)
    if args.families:
        expected = {item for item in expected if item[0] in set(args.families)}
    states = _completion_state(args.output_root, args.families)
    missing = [
        {
            "family": family,
            "variant": variant,
            "seed": seed,
            "reason": "not_completed" if triple in states else "missing",
        }
        for triple in sorted(expected)
        if not states.get(triple, False)
        for family, variant, seed in [triple]
    ]

    _write_csv(
        os.path.join(args.output_root, "aggregate_results.csv"),
        AGGREGATE_FIELDS,
        rows,
    )
    _write_csv(
        os.path.join(args.output_root, "missing_results.csv"),
        ("family", "variant", "seed", "reason"),
        missing,
    )
    _write_csv(
        os.path.join(args.output_root, "aggregation_conflicts.csv"),
        ("family", "variant", "reason", "detail"),
        conflicts,
    )
    print(
        f"Aggregated {len(runs)} valid run(s); wrote {len(rows)} metric row(s), "
        f"{len(missing)} missing row(s), and {len(conflicts)} conflict row(s)."
    )


if __name__ == "__main__":
    main()
