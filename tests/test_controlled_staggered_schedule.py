#!/usr/bin/env python3
"""Checks for the registered, budget-matched staggered schedule."""

import sys
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "system"))

from scripts.generate_controlled_staggered_schedule import (  # noqa: E402
    GROUP_A_DURATIONS,
    GROUP_B_DURATIONS,
    transition_rows,
    validate,
)
from flcore.scheduler.task_scheduler import TaskScheduler  # noqa: E402


def test_schedule():
    rows = transition_rows(20)
    assert validate(rows, 20, 250) == [1000] * 5
    by_client = {client_id: [] for client_id in range(20)}
    for row in rows:
        by_client[row["client_id"]].append(row)
    assert [row["round"] for row in by_client[0]] == [0, 30, 100, 130, 200]
    assert [row["round"] for row in by_client[10]] == [0, 70, 100, 170, 200]
    assert GROUP_A_DURATIONS == (30, 70, 30, 70, 50)
    assert GROUP_B_DURATIONS == (70, 30, 70, 30, 50)


def test_scheduler_integration():
    rows = transition_rows(20)
    with tempfile.TemporaryDirectory() as temporary_directory:
        path = Path(temporary_directory) / "schedule.json"
        path.write_text(json.dumps(rows))
        scheduler = TaskScheduler(
            num_clients=20,
            num_tasks=5,
            rounds_per_task=50,
            mode="custom_schedule",
            max_task_lag=2,
            custom_schedule_path=str(path),
        )
        task_client_rounds = [0] * 5
        snapshots = {}
        for round_id in range(250):
            states = scheduler.state_for_round(round_id)
            for state in states.values():
                assert state.active and not state.dropped
                task_client_rounds[state.task_id] += 1
            if round_id in {0, 30, 70, 100, 130, 170, 200, 249}:
                snapshots[round_id] = (states[0].task_id, states[10].task_id)
        assert task_client_rounds == [1000] * 5
        assert snapshots == {
            0: (0, 0),
            30: (1, 0),
            70: (1, 1),
            100: (2, 2),
            130: (3, 2),
            170: (3, 3),
            200: (4, 4),
            249: (4, 4),
        }


if __name__ == "__main__":
    test_schedule()
    test_scheduler_integration()
    print("controlled staggered schedule checks passed")
