"""Fast CPU-only checks for the final completion checkpoint."""

import os
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.servers.server_ourv2 import OursV2


class EmptyTaskScheduler:
    def task_sequence(self):
        return ()


class FailingTaskScheduler:
    def task_sequence(self):
        raise RuntimeError("synthetic interruption")


class MinimalTrainingServer(OursV2):
    def __init__(self, save_folder, scheduler):
        self.async_mode = False
        self.task_scheduler = scheduler
        self.global_model = nn.Linear(2, 2)
        self.global_generator = nn.Linear(3, 2)
        self.num_tasks = 2
        self.save_folder = save_folder
        self.args = SimpleNamespace(note="checkpoint-test")
        self.final_summary_called = False

    def _log_final_summary(self):
        self.final_summary_called = True


def test_completed_training_writes_loadable_final_checkpoint():
    with tempfile.TemporaryDirectory() as output_dir:
        server = MinimalTrainingServer(output_dir, EmptyTaskScheduler())
        server.train()
        checkpoint_path = os.path.join(
            output_dir, "checkpoints", "final_model.pt"
        )
        assert server.final_summary_called
        assert os.path.isfile(checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        assert checkpoint["num_tasks_completed"] == 2
        assert checkpoint["note"] == "checkpoint-test"
        assert checkpoint["global_model"].keys() == server.global_model.state_dict().keys()
        assert checkpoint["global_generator"].keys() == server.global_generator.state_dict().keys()
        for key, value in server.global_model.state_dict().items():
            assert torch.equal(checkpoint["global_model"][key], value)
        for key, value in server.global_generator.state_dict().items():
            assert torch.equal(checkpoint["global_generator"][key], value)


def test_interrupted_training_does_not_write_final_checkpoint():
    with tempfile.TemporaryDirectory() as output_dir:
        server = MinimalTrainingServer(output_dir, FailingTaskScheduler())
        try:
            server.train()
        except RuntimeError as error:
            assert str(error) == "synthetic interruption"
        else:
            raise AssertionError("the synthetic training interruption must propagate")
        assert not os.path.exists(
            os.path.join(output_dir, "checkpoints", "final_model.pt")
        )
        assert not server.final_summary_called


if __name__ == "__main__":
    test_completed_training_writes_loadable_final_checkpoint()
    test_interrupted_training_does_not_write_final_checkpoint()
    print("final checkpoint tests passed")
