"""CPU-only tests for paired shared-participation schedules."""

import json
import os
import sys
import tempfile


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from flcore.scheduler.task_scheduler import TaskScheduler
from generate_participation_schedule import (
    build_participation_mask,
    generate_schedule_files,
)


def _load(path):
    with open(path) as handle:
        return json.load(handle)


def _field(payload, field):
    return {
        int(client_id): [entry[field] for entry in entries]
        for client_id, entries in payload["clients"].items()
    }


def test_participation_mask_is_deterministic_and_statistically_plausible():
    first = build_participation_mask(500, 100, 0.25, 71)
    second = build_participation_mask(500, 100, 0.25, 71)
    assert first == second

    full = build_participation_mask(20, 30, 1.0, 71)
    assert all(active for rounds in full.values() for active in rounds)
    fraction = sum(active for rounds in first.values() for active in rounds) / 50_000
    assert 0.23 < fraction < 0.27


def test_shared_mask_divergent_tasks_and_custom_schedule_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        baseline_path, fedrua_path = generate_schedule_files(
            num_clients=12,
            num_tasks=4,
            rounds_per_task=3,
            participation_rate=0.5,
            seed=19,
            out_dir=directory,
        )
        baseline = _load(baseline_path)
        fedrua = _load(fedrua_path)
        assert _field(baseline, "active") == _field(fedrua, "active")
        assert any(
            baseline_tasks != fedrua_tasks
            for baseline_tasks, fedrua_tasks in zip(
                _field(baseline, "task_id").values(),
                _field(fedrua, "task_id").values(),
            )
        )

        for path, payload in ((baseline_path, baseline), (fedrua_path, fedrua)):
            scheduler = TaskScheduler(
                num_clients=12,
                num_tasks=4,
                rounds_per_task=3,
                mode="custom_schedule",
                max_task_lag=3,
                custom_schedule_path=path,
            )
            expected_active = _field(payload, "active")
            expected_tasks = _field(payload, "task_id")
            for round_id in range(12):
                states = scheduler.state_for_round(round_id)
                assert {
                    client_id for client_id, state in states.items() if state.active
                } == {
                    client_id
                    for client_id in range(12)
                    if expected_active[client_id][round_id]
                }
                assert {
                    client_id: state.task_id for client_id, state in states.items()
                } == {
                    client_id: expected_tasks[client_id][round_id]
                    for client_id in range(12)
                }


def test_repeated_generation_is_byte_identical():
    with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
        kwargs = dict(
            num_clients=9,
            num_tasks=3,
            rounds_per_task=4,
            participation_rate=0.25,
            seed=83,
        )
        first_paths = generate_schedule_files(out_dir=first_dir, **kwargs)
        second_paths = generate_schedule_files(out_dir=second_dir, **kwargs)
        for first_path, second_path in zip(first_paths, second_paths):
            with open(first_path, "rb") as first, open(second_path, "rb") as second:
                assert first.read() == second.read()


if __name__ == "__main__":
    test_participation_mask_is_deterministic_and_statistically_plausible()
    test_shared_mask_divergent_tasks_and_custom_schedule_round_trip()
    test_repeated_generation_is_byte_identical()
    print("All participation-schedule generator tests passed.")
