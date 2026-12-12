#!/usr/bin/env python

import csv
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from aggregate_rebuttal_results import collect_runs, main


class AggregateRebuttalResultsTest(unittest.TestCase):
    def write_run(self, root, family, variant, seed, value, commit="abc",
                  status="completed"):
        run_dir = root / family.lower() / variant / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        manifest = {
            "family": family,
            "variant": variant,
            "seed": seed,
            "git_commit": commit,
            "effective_config": {
                "dataset": "CIFAR100",
                "algorithm": "FedAvg",
                "num_tasks": 10,
                "cpt": 10,
                "num_clients": 5,
                "class_order_path": "orders/a.json",
                "participation_schedule_path": "schedules/p.json",
                "custom_schedule_path": "schedules/c.json",
            },
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
        (run_dir / "metrics.json").write_text(
            json.dumps({"global": {"average_accuracy": value}})
        )
        (run_dir / "status.json").write_text(json.dumps({"status": status}))

    def read_csv(self, path):
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))

    def test_main_aggregates_checks_validity_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "results"
            self.write_run(root, "E1", "full", 0, 0.2)
            self.write_run(root, "E1", "full", 1, 0.4)
            self.write_run(root, "E1", "single", 0, 0.7)
            self.write_run(root, "E2", "mixed", 0, 0.1, commit="old")
            self.write_run(root, "E2", "mixed", 1, 0.9, commit="new")
            self.write_run(root, "E3", "bad", 0, math.inf)

            matrix = {
                "schema_version": 1,
                "family_order": ["E1", "E2", "E3"],
                "families": {
                    "E1": {
                        "enabled": True,
                        "seeds": [0, 1],
                        "variants": {"full": {}, "single": {}},
                    },
                    "E2": {
                        "enabled": True,
                        "seeds": [0, 1],
                        "variants": {"mixed": {}},
                    },
                    "E3": {
                        "enabled": True,
                        "seeds": [0],
                        "variants": {"bad": {}},
                    },
                },
            }
            # Force the documented fallback: this synthetic matrix intentionally
            # omits base configs required by the runner's validating loader.
            import yaml
            matrix_path = base / "matrix.yaml"
            matrix_path.write_text(yaml.safe_dump(matrix))

            # Add minimal base configs so the runner loader is usable.
            for family in matrix["families"].values():
                family["base_config"] = str(base / "base.yaml")
            (base / "base.yaml").write_text("times: 1\n")
            matrix_path.write_text(yaml.safe_dump(matrix))

            main([
                "--output-root", str(root),
                "--matrix", str(matrix_path),
            ])

            aggregate_rows = self.read_csv(root / "aggregate_results.csv")
            with (root / "aggregate_results.csv").open(newline="") as handle:
                self.assertEqual(
                    next(csv.reader(handle)),
                    ["family", "variant", "metric", "mean", "std", "n", "display"],
                )
            by_group = {
                (row["family"], row["variant"], row["metric"]): row
                for row in aggregate_rows
            }
            full = by_group[("E1", "full", "global.average_accuracy")]
            self.assertAlmostEqual(float(full["mean"]), 0.3)
            self.assertAlmostEqual(float(full["std"]), math.sqrt(0.02))
            self.assertEqual(full["n"], "2")
            self.assertEqual(full["display"], "0.3000 ± 0.1414")

            single = by_group[("E1", "single", "global.average_accuracy")]
            self.assertEqual(single["n"], "1")
            self.assertEqual(single["std"], "")
            self.assertEqual(single["display"], "0.7000 (1 seed)")

            mixed = by_group[("E2", "mixed", "global.average_accuracy")]
            self.assertEqual(mixed["n"], "1")
            self.assertIn(mixed["mean"], {"0.1", "0.9"})
            conflicts = self.read_csv(root / "aggregation_conflicts.csv")
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0]["reason"], "mixed_validity_keys")

            missing = self.read_csv(root / "missing_results.csv")
            self.assertIn({
                "family": "E1",
                "variant": "single",
                "seed": "1",
                "reason": "missing",
            }, missing)

            runs = collect_runs(root)
            self.assertNotIn(("E3", "bad"), {
                (run["family"], run["variant"]) for run in runs
            })
            self.assertTrue(any(
                item["reason"] == "non_finite_metrics"
                for item in collect_runs.skipped
            ))


if __name__ == "__main__":
    unittest.main()
