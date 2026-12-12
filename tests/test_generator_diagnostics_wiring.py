import json
import os
import sys
import tempfile

import torch
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.servers.server_ourv2 import OursV2


class TinyGenerator(nn.Module):
    def forward(self, z, labels):
        del z
        return labels.float().view(-1, 1, 1, 1).expand(-1, 1, 2, 2)


class TinyOracle(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[-1.0] * 4, [1.0] * 4]))
            self.head.bias.copy_(torch.tensor([1.0, -1.0]))

    def forward(self, images):
        return self.head(images.flatten(1))


def test_disabled_generator_diagnostics_is_noop():
    with tempfile.TemporaryDirectory() as save_folder:
        server = OursV2.__new__(OursV2)
        server.generator_diagnostics_enabled = False
        server.save_folder = save_folder

        assert server._record_generator_forgetting_diagnostics(task=1) is None
        assert not any(
            name.startswith("generator_metrics_task_")
            for _, _, names in os.walk(save_folder)
            for name in names
        )


def test_enabled_generator_diagnostics_writes_frozen_oracle_metrics():
    with tempfile.TemporaryDirectory() as save_folder:
        server = OursV2.__new__(OursV2)
        server.generator_diagnostics_enabled = True
        server.generator_diagnostics_samples_per_class = 2
        server.generator_diagnostics_seed = 7
        server._generator_latent_bank = None
        server._generator_diagnostics_seen_classes = [0, 1]
        server._oracle_classifier = TinyOracle()
        server.global_generator = TinyGenerator()
        server.nz = 3
        server.num_classes = 2
        server.device = torch.device("cpu")
        server.save_folder = save_folder
        server.offlog = True
        server.get_seen_classes = lambda: [0, 1]

        server._record_generator_forgetting_diagnostics(
            task=2, global_round=11
        )

        json_path = os.path.join(
            save_folder, "Global", "generator_metrics_task_2.json"
        )
        csv_path = os.path.join(
            save_folder, "Global", "generator_metrics_task_2.csv"
        )
        assert os.path.isfile(json_path)
        assert os.path.isfile(csv_path)
        with open(json_path, "r") as handle:
            record = json.load(handle)
        assert record["task"] == 2
        assert record["global_round"] == 11
        assert record["old_classes"] == [0, 1]
        assert {
            "old_class_oracle_accuracy",
            "accuracy_by_class",
            "mean_uncertainty",
            "mean_bn_distance",
            "class_coverage",
            "generator_forgetting",
        } <= record.keys()
        assert server._oracle_classifier.training is False
        assert all(
            not parameter.requires_grad
            for parameter in server._oracle_classifier.parameters()
        )
        assert all(
            parameter.grad is None
            for parameter in server._oracle_classifier.parameters()
        )


if __name__ == "__main__":
    test_disabled_generator_diagnostics_is_noop()
    test_enabled_generator_diagnostics_writes_frozen_oracle_metrics()
    print("All generator diagnostics wiring tests passed.")
