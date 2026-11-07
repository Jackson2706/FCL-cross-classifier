#!/usr/bin/env python

import csv
import re
import sys
import tempfile
import unittest
from pathlib import Path

FIELDS = ("family", "variant", "metric", "mean", "std", "n", "display")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fill_rebuttal_tables import TOKEN_RE, fill_file


def write_aggregate(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class FillRebuttalTablesTest(unittest.TestCase):
    def test_one_match_one_unmatched_and_literal_tbd(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            template = base / "template.md"
            aggregate = base / "aggregate.csv"
            output = base / "result.md"
            template.write_text(
                "| A | B | C |\n"
                "|---|---|---|\n"
                "| {{E1|FULL|global.average_accuracy}} | "
                "{{E1|missing|global.forgetting}} | TBD |\n",
                encoding="utf-8",
            )
            display = "0.1234 ± 0.0056"
            write_aggregate(aggregate, [{
                "family": "e1",
                "variant": "full",
                "metric": "global.average_accuracy",
                "mean": "0.1234",
                "std": "0.0056",
                "n": "5",
                "display": display,
            }])

            self.assertEqual(fill_file(aggregate, template, output), (1, 1))
            result = output.read_text(encoding="utf-8")
            self.assertIn(display, result)
            self.assertNotIn("{{", result)
            self.assertEqual(result.count("TBD"), 2)

            numeric_fragments = set(re.findall(r"\d+(?:\.\d+)?", result))
            csv_numeric_fragments = set(
                re.findall(r"\d+(?:\.\d+)?", display)
            )
            self.assertLessEqual(numeric_fragments, csv_numeric_fragments)

    def test_real_template_tokens_and_empty_aggregate(self):
        template = ROOT / "rebuttal" / "Rebuttal-Results-Template.md"
        text = template.read_text(encoding="utf-8")
        raw_tokens = re.findall(r"\{\{.*?\}\}", text)
        self.assertTrue(raw_tokens)
        self.assertEqual(len(raw_tokens), len(TOKEN_RE.findall(text)))
        for token in raw_tokens:
            parts = token[2:-2].split("|")
            self.assertEqual(len(parts), 3)
            self.assertTrue(all(part.strip() for part in parts))

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            aggregate = base / "empty.csv"
            output = base / "result.md"
            write_aggregate(aggregate, [])
            filled, unmatched = fill_file(aggregate, template, output)
            result = output.read_text(encoding="utf-8")
            self.assertEqual(filled, 0)
            self.assertEqual(unmatched, len(raw_tokens))
            self.assertNotIn("{{", result)
            self.assertNotRegex(result, r"\d+\.\d{4}\s±\s\d+\.\d{4}")


if __name__ == "__main__":
    unittest.main()
