"""Fast CPU-only checks for shared file-driven client participation."""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.scheduler.task_scheduler import ClientRoundState, TaskScheduler
from flcore.servers.serverbase import Server


def _server(scheduler=None, global_round=0):
    server = Server.__new__(Server)
    server.clients = [SimpleNamespace(id=client_id) for client_id in range(4)]
    server._participation_scheduler = scheduler
    server.current_num_join_clients = 2
    server._current_global_round = global_round
    server.random_join_ratio = False
    server.num_join_clients = 2
    return server


def test_select_clients_without_scheduler_uses_existing_random_path():
    server = _server()
    np.random.seed(19)

    selected = server.select_clients()

    assert len(selected) == server.num_join_clients
    assert server.current_num_join_clients == server.num_join_clients
    assert len({client.id for client in selected}) == server.num_join_clients


def test_select_clients_uses_active_non_dropped_schedule_states():
    expected_round = 3
    states = {
        0: ClientRoundState(task_id=0, active=True, dropped=False),
        1: ClientRoundState(task_id=0, active=False, dropped=False),
        2: ClientRoundState(task_id=0, active=True, dropped=True),
        3: ClientRoundState(task_id=0, active=True, dropped=False),
    }

    class StubScheduler:
        def state_for_round(self, round_id):
            assert round_id == expected_round
            return states

    server = _server(StubScheduler(), global_round=expected_round)

    selected = server.select_clients()

    assert [client.id for client in selected] == [0, 3]
    assert server.current_num_join_clients == 2


def test_shared_custom_schedule_produces_identical_active_sets():
    payload = {
        "clients": {
            "0": [
                {"round": 0, "task_id": 0, "active": True},
                {"round": 1, "task_id": 0, "active": False},
                {"round": 2, "task_id": 1, "active": True},
            ],
            "1": [
                {"round": 0, "task_id": 0, "active": False},
                {"round": 1, "task_id": 0, "active": True},
                {"round": 2, "task_id": 1, "active": True, "dropped": True},
            ],
            "2": [
                {"round": 0, "task_id": 0, "active": True},
                {"round": 1, "task_id": 0, "active": True, "dropped": True},
                {"round": 2, "task_id": 1, "active": False},
            ],
        }
    }
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "participation_schedule.json")
        with open(path, "w") as handle:
            json.dump(payload, handle)

        kwargs = dict(
            num_clients=3,
            num_tasks=2,
            rounds_per_task=2,
            mode="custom_schedule",
            custom_schedule_path=path,
        )
        target_scheduler = TaskScheduler(**kwargs)
        dgr_scheduler = TaskScheduler(**kwargs)

        target_active_sets = []
        dgr_active_sets = []
        for round_id in range(3):
            target_states = target_scheduler.state_for_round(round_id)
            dgr_states = dgr_scheduler.state_for_round(round_id)
            target_active_sets.append(
                {
                    client_id for client_id, state in target_states.items()
                    if state.active and not state.dropped
                }
            )
            dgr_active_sets.append(
                {
                    client_id for client_id, state in dgr_states.items()
                    if state.active and not state.dropped
                }
            )

        assert target_active_sets == dgr_active_sets
        assert target_active_sets == [{0, 2}, {1}, {0}]


if __name__ == "__main__":
    test_select_clients_without_scheduler_uses_existing_random_path()
    test_select_clients_uses_active_non_dropped_schedule_states()
    test_shared_custom_schedule_produces_identical_active_sets()
    print("participation gating tests passed")
