"""P0 regression: server classifier replay must update the CURRENT global model.

``Server.aggregate_parameters`` replaces ``self.global_model`` with a deep copy.
An optimizer bound once in ``__init__`` then steps orphaned Parameters, so
replay changes nothing that is evaluated or broadcast.  These checks use the
real aggregation and replay methods on a tiny CPU fixture.
"""

import copy
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.servers.serverbase import Server  # noqa: E402
from flcore.servers.server_ourv2 import OursV2  # noqa: E402

NZ, NUM_CLASSES = 8, 4


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, NUM_CLASSES)

    def forward(self, x):
        return self.fc(torch.relu(self.bn(self.conv(x))).mean(dim=(2, 3)))


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(NZ + NUM_CLASSES, 3 * 4 * 4)

    def forward(self, z, labels):
        onehot = torch.nn.functional.one_hot(labels, NUM_CLASSES).float()
        return self.lin(torch.cat([z, onehot], 1)).view(-1, 3, 4, 4)


def _server(policy):
    torch.manual_seed(0)
    server = OursV2.__new__(OursV2)
    server.device = torch.device("cpu")
    server.args = SimpleNamespace(batch_size=8)
    server.global_model = TinyNet()
    server.global_generator = TinyGenerator()
    server.nz = NZ
    server.generated_samples_per_class = 8
    server._current_boundary_prototypes = {}
    server.client_info_dict = {}
    server.boundary_mode = "none"
    server.reliability_scorer = SimpleNamespace(mode="none")
    server.singleton_reliability_mode = "disabled"
    server.classifier_distillation = False
    server.reliability_logger = None
    server.classifier_optimizer_lr = 0.05
    server.classifier_optimizer_name = "adam"
    server.classifier_optimizer_momentum = 0.9
    server.classifier_replay_epochs = 1
    server.classifier_optimizer_policy = policy
    # Exactly what OursV2.__init__ does: bind once to the initial model.
    server.optimizer_c = server._new_classifier_optimizer()
    # One aggregation, as at the end of every ordinary round.
    client_model = copy.deepcopy(server.global_model)
    with torch.no_grad():
        for p in client_model.parameters():
            p.add_(0.1)
    server.uploaded_models = [client_model]
    server.uploaded_weights = [1.0]
    Server.aggregate_parameters(server)
    return server


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _delta(before, model):
    return sum(float((a - p).abs().sum()) for a, p in zip(before, model.parameters()))


def test_aggregation_orphans_initially_bound_optimizer():
    server = _server("legacy_bound_once")
    current = {id(p) for p in server.global_model.parameters()}
    bound = {id(p) for g in server.optimizer_c.param_groups for p in g["params"]}
    assert current.isdisjoint(bound)


def test_legacy_policy_replay_leaves_current_parameters_unchanged():
    """Executed evidence of the historical defect (expected to stay true)."""
    server = _server("legacy_bound_once")
    before = _params(server.global_model)
    server.train_global_classifier(seen_classes=[0, 1, 2])
    assert _delta(before, server.global_model) == 0.0


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_rebuild_policy_replay_updates_current_parameters(name):
    server = _server("rebuild_per_consolidation")
    server.classifier_optimizer_name = name
    before = _params(server.global_model)
    server.train_global_classifier(seen_classes=[0, 1, 2])
    bound = {id(p) for g in server.optimizer_c.param_groups for p in g["params"]}
    assert bound == {id(p) for p in server.global_model.parameters()}
    assert _delta(before, server.global_model) > 0.0


def test_replay_epochs_multiply_optimizer_steps():
    server = _server("rebuild_per_consolidation")
    server.classifier_optimizer_name = "sgd"
    steps = []
    server.classifier_replay_epochs = 3
    original = torch.optim.SGD.step

    def counting_step(self, *a, **k):
        steps.append(1)
        return original(self, *a, **k)

    torch.optim.SGD.step = counting_step
    try:
        server.train_global_classifier(seen_classes=[0, 1, 2])
    finally:
        torch.optim.SGD.step = original
    # 3 classes * 8 samples / batch 8 = 3 batches per epoch.
    assert len(steps) == 9
