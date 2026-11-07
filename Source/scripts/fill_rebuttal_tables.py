#!/usr/bin/env python
"""Fill aggregate-result tokens in the rebuttal Markdown template."""

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path


TOKEN_RE = re.compile(r"\{\{([^{}|]+)\|([^{}|]+)\|([^{}|]+)\}\}")
PINNED_FIELDS = ("family", "variant", "metric", "mean", "std", "n", "display")


def load_aggregate(path):
    """Return the case-insensitive family/variant aggregate lookup."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("aggregate CSV has no header")
        missing = set(PINNED_FIELDS) - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "aggregate CSV is missing required columns: "
                + ", ".join(sorted(missing))
            )
        lookup = {}
        for row in reader:
            key = (
                row["family"].strip().lower(),
                row["variant"].strip().lower(),
                row["metric"].strip(),
            )
            lookup[key] = row["display"]
        return lookup


def fill_text(template_text, lookup):
    """Replace every valid token, returning text and filled/unmatched counts."""
    filled = 0
    unmatched = 0

    def replace(match):
        nonlocal filled, unmatched
        family, variant, metric = (part.strip() for part in match.groups())
        value = lookup.get((family.lower(), variant.lower(), metric))
        if value is None:
            unmatched += 1
            return "TBD"
        filled += 1
        return value

    return TOKEN_RE.sub(replace, template_text), filled, unmatched


def atomic_write(path, text):
    """Write text through a sibling temporary file and atomically replace path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def fill_file(aggregate, template, output):
    lookup = load_aggregate(aggregate)
    template_text = Path(template).read_text(encoding="utf-8")
    result, filled, unmatched = fill_text(template_text, lookup)
    atomic_write(output, result)
    return filled, unmatched


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aggregate",
        default="outputs/rebuttal/aggregate_results.csv",
        help="aggregate CSV using the pinned rebuttal schema",
    )
    parser.add_argument(
        "--template",
        default="rebuttal/Rebuttal-Results-Template.md",
        help="Markdown template containing aggregate tokens",
    )
    parser.add_argument(
        "--out",
        default="rebuttal/Rebuttal-Results.md",
        help="destination Markdown report",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    filled, unmatched = fill_file(args.aggregate, args.template, args.out)
    print(f"Filled {filled} token(s); left {unmatched} as TBD.")


if __name__ == "__main__":
    main()
