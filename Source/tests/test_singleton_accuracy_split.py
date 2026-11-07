"""CPU-only checks for singleton/non-singleton evaluation reporting."""

import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.clients.clientbase import Client
from flcore.reliability.singleton import singleton_owners
from flcore.servers.serverbase import Server


class FakeClient:
    def __init__(self, client_id, classes_so_far, task_metrics):
        self.id = client_id
        self.classes_so_far = list(classes_so_far)
        self.task_metrics = task_metrics

    def test_metrics_by_class(self, task):
        return self.task_metrics[task]


class FixedModel:
    def __init__(self, logits):
        self.logits = logits
        self.eval_called = False

    def eval(self):
        self.eval_called = True

    def __call__(self, inputs):
        del inputs
        return self.logits


def test_client_metrics_by_class():
    client = Client.__new__(Client)
    client.device = torch.device("cpu")
    client.model = FixedModel(
        torch.tensor(
            [
                [4.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 2.0, 1.0],
                [3.0, 0.0, 1.0],
            ]
        )
    )
    batch = (
        torch.zeros(4, 1),
        torch.tensor([0, 1, 2, 2], dtype=torch.long),
    )
    client.load_test_data = lambda task: [batch]

    result = client.test_metrics_by_class(task=0)

    assert client.model.eval_called
    assert result == {0: [1, 1], 1: [1, 1], 2: [0, 2]}


def test_singleton_accuracy_split_and_json():
    clients = [
        FakeClient(
            0,
            [1, 2, 7],
            [
                {1: [1, 2], 7: [2, 2]},
                {1: [2, 2], 7: [1, 2]},
            ],
        ),
        FakeClient(
            1,
            [1, 2],
            [
                {1: [1, 2], 2: [3, 4]},
                {1: [2, 2], 2: [1, 4]},
            ],
        ),
    ]
    assert singleton_owners(clients) == {7: 0}

    with tempfile.TemporaryDirectory() as temp_dir:
        server = Server.__new__(Server)
        server.clients = clients
        server.num_tasks = 2
        server.save_folder = temp_dir
        server.args = SimpleNamespace(record_singleton_accuracy_split=True)

        record = server._singleton_accuracy_split(task=1, glob_iter=25)
        path = os.path.join(
            temp_dir, "Global", "singleton_accuracy_split.json"
        )
        with open(path, "r") as handle:
            payload = json.load(handle)

        expected_singleton = 3 / 4
        expected_non_singleton = ((6 / 8) + (4 / 8)) / 2
        assert math.isclose(record["singleton_accuracy"], expected_singleton)
        assert math.isclose(
            record["non_singleton_accuracy"], expected_non_singleton
        )
        assert record["singleton_class_count"] == 1
        assert record["non_singleton_class_count"] == 2
        assert record["singleton_class_ids"] == [7]
        assert payload == [record]
        assert set(record) == {
            "glob_iter",
            "task",
            "singleton_accuracy",
            "non_singleton_accuracy",
            "singleton_class_count",
            "non_singleton_class_count",
            "singleton_class_ids",
        }


def test_eval_task_flag_off_creates_no_split_file():
    with tempfile.TemporaryDirectory() as temp_dir:
        server = Server.__new__(Server)
        server.clients = [SimpleNamespace(id=0)]
        server.num_tasks = 1
        server.save_folder = temp_dir
        server.args = SimpleNamespace(
            algorithm="test", record_singleton_accuracy_split=False
        )
        server.global_accuracy_matrix = []
        server.tracker = None
        server.offlog = False
        server.test_metrics = lambda task, glob_iter, flag: ([0], [2], [1.0])
        server._record_heterogeneity_accuracy = lambda totals: None
        server._write_metrics_summary = lambda: None
        server._singleton_accuracy_split = lambda task, glob_iter: (_ for _ in ()).throw(
            AssertionError("singleton split must remain disabled")
        )

        server.eval_task(task=0, glob_iter=1, flag="global")

        path = os.path.join(
            temp_dir, "Global", "singleton_accuracy_split.json"
        )
        assert not os.path.exists(path)


if __name__ == "__main__":
    test_client_metrics_by_class()
    test_singleton_accuracy_split_and_json()
    test_eval_task_flag_off_creates_no_split_file()
    print("singleton accuracy split tests passed")
