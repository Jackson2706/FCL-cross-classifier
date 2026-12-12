#!/usr/bin/env python3
"""Generate the registered two-group task-stage control.

The two groups use complementary task durations.  Every client remains active,
all clients start at task zero, and every task receives the same total number of
client-round updates as the 50-round lockstep control.
"""

import argparse
import json
from pathlib import Path


GROUP_A_DURATIONS = (30, 70, 30, 70, 50)
GROUP_B_DURATIONS = (70, 30, 70, 30, 50)


def transition_rows(num_clients=20):
    if num_clients <= 0 or num_clients % 2:
        raise ValueError("num_clients must be a positive even integer")
    rows = []
    split = num_clients // 2
    for client_id in range(num_clients):
        durations = GROUP_A_DURATIONS if client_id < split else GROUP_B_DURATIONS
        round_id = 0
        rows.append({
            "client_id": client_id,
            "round": round_id,
            "task_id": 0,
            "active": True,
            "dropped": False,
        })
        for task_id, duration in enumerate(durations[:-1], start=1):
            round_id += duration
            rows.append({
                "client_id": client_id,
                "round": round_id,
                "task_id": task_id,
                "active": True,
                "dropped": False,
            })
    return rows


def validate(rows, num_clients=20, total_rounds=250):
    per_client = {client_id: [] for client_id in range(num_clients)}
    for row in rows:
        per_client[row["client_id"]].append(row)
    if any(not entries for entries in per_client.values()):
        raise ValueError("schedule must cover every client")
    for client_id, entries in per_client.items():
        entries.sort(key=lambda item: item["round"])
        tasks = [item["task_id"] for item in entries]
        if entries[0]["round"] != 0 or tasks != list(range(5)):
            raise ValueError(f"client {client_id} must visit tasks 0 through 4")
        if any(not item["active"] or item["dropped"] for item in entries):
            raise ValueError("registered control keeps every client active")
        boundaries = [item["round"] for item in entries] + [total_rounds]
        durations = tuple(b - a for a, b in zip(boundaries[:-1], boundaries[1:]))
        expected = GROUP_A_DURATIONS if client_id < num_clients // 2 else GROUP_B_DURATIONS
        if durations != expected:
            raise ValueError(f"client {client_id} durations {durations} != {expected}")

    task_client_rounds = []
    for task_id in range(5):
        total = 0
        for client_id, entries in per_client.items():
            boundaries = [item["round"] for item in entries] + [total_rounds]
            total += boundaries[task_id + 1] - boundaries[task_id]
        task_client_rounds.append(total)
    if task_client_rounds != [1000] * 5:
        raise ValueError(f"unmatched task budgets: {task_client_rounds}")
    return task_client_rounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-clients", type=int, default=20)
    args = parser.parse_args()
    rows = transition_rows(args.num_clients)
    budgets = validate(rows, args.num_clients)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "controlled_staggered_v1",
        "total_rounds": 250,
        "group_a_durations": list(GROUP_A_DURATIONS),
        "group_b_durations": list(GROUP_B_DURATIONS),
        "task_client_rounds": budgets,
        "rows": rows,
    }
    output.write_text(json.dumps(payload["rows"], indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
