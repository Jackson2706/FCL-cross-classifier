"""Checkpoint 2 recovery screening (FEDDMS_CHECKPOINT2_CRITERIA.md) from diagnostics rows.

    python -B scripts/feddms_screen.py --ref r0_diagnostics.json --run <run_dir>/diagnostics.jsonl [...]

Input: one diagnostics row per boundary 0..4 (diagnostics.boundary_diagnostics). Uses
post-consolidation calibration accuracies only for the criteria; test numbers are
printed alongside but never enter a decision.
"""

import argparse
import json


def load(path):
    text = open(path).read().strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines()]
    return {int(r["boundary"]): r for r in rows}


def forgetting(rows, split):
    last = max(rows)
    acc = {b: rows[b][f"post_{split}"]["per_task"] for b in rows}
    return sum(max(acc[b][j] for b in range(j, last)) - acc[last][j] for j in range(last)) / last


def summary(rows, split="calibration"):
    final = rows[max(rows)][f"post_{split}"]
    return {"avg": final["avg_seen"], "old": final["old"], "task0": final["per_task"][0],
            "task1": final["per_task"][1], "new": final["new"], "forgetting": forgetting(rows, split)}


def criteria(run, ref):
    s, r = summary(run), summary(ref)
    out = {"C1_avg>=0.25": s["avg"] >= 0.25, "C2_old>=0.20": s["old"] >= 0.20,
           "C3_task0,1>=0.10": min(s["task0"], s["task1"]) >= 0.10,
           "C4_new_drop<=0.05": r["new"] - s["new"] <= 0.05,
           "C5_forgetting_drop>=0.10": r["forgetting"] - s["forgetting"] >= 0.10}
    c6 = True
    for b in (1, 3):
        t = run[b].get("teachers_calibration", {}).get("ensemble_per_task", [])
        old = [x for x in t[:b] if x is not None]
        c6 &= bool(old) and sum(old) / len(old) >= 0.20
        c6 &= run[b].get("generator", {}).get("coverage_teacher_agreement_ge_0.5", 0) >= 0.80
    out["C6_teachers_old>=0.20_and_coverage>=0.80"] = c6
    out["ALL"] = all(out.values())
    return out


def _self_test():
    def row(b, acc):
        return {"boundary": b, "post_calibration": {"per_task": acc, "avg_seen": sum(acc) / len(acc),
                                                    "old": sum(acc[:-1]) / max(1, len(acc) - 1), "new": acc[-1]}}
    rows = {0: row(0, [0.5]), 1: row(1, [0.2, 0.5])}
    assert abs(forgetting(rows, "calibration") - 0.3) < 1e-12


def main():
    _self_test()
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--run", nargs="+", required=True)
    args = p.parse_args()
    ref = load(args.ref)
    print("ref", json.dumps({k: round(v, 4) for k, v in summary(ref).items()}))
    for path in args.run:
        run = load(path)
        print(path)
        print("  calibration", json.dumps({k: round(v, 4) for k, v in summary(run).items()}))
        print("  test       ", json.dumps({k: round(v, 4) for k, v in summary(run, "test").items()}))
        print("  criteria   ", json.dumps(criteria(run, ref)))


if __name__ == "__main__":
    main()
