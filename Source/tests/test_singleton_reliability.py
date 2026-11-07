"""Fast CPU-only checks for historical singleton reliability routing."""

import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.reliability.logging import ReliabilityLogger
from flcore.reliability.scorer import ReliabilityScorer
from flcore.reliability.singleton import (
    historical_class_owners,
    singleton_owners,
)
from flcore.servers.server_ourv2 import OursV2
from flcore.servers.serverbase import Server


class Client:
    def __init__(self, client_id, classes):
        self.id = client_id
        self.classes_so_far = list(classes)


class ConstantTeacher(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, images):
        return self.fixed_logits.unsqueeze(0).expand(images.shape[0], -1)


class BNTeacher(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.bn = nn.BatchNorm2d(1)
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, images):
        self.bn(images)
        return self.fixed_logits.unsqueeze(0).expand(images.shape[0], -1)


class IdentityScenario:
    @staticmethod
    def teacher_logits(client_id, logits, labels):
        del client_id, labels
        return logits


def fake_server(mode, teachers, owners, trust=None):
    server = OursV2.__new__(OursV2)
    server.device = torch.device("cpu")
    server.singleton_reliability_mode = mode
    server.singleton_class_owners = dict(owners)
    server.singleton_unavailable_count = 0
    server.client_info_dict = {
        client_id: {"model": model, "label": list(labels)}
        for client_id, (model, labels) in teachers.items()
    }
    server.client_trust = dict(trust or {})
    server.robustness_scenario = IdentityScenario()
    server.reliability_scorer = ReliabilityScorer("entropy")
    server.singleton_reliability_scorer = ReliabilityScorer(
        "none" if mode in {"disabled", "uniform"} else mode,
        reliability_beta=1.3,
        reliability_beta_entropy=1.3,
        reliability_beta_bn=0.7,
        reliability_trust_floor=0.0,
    )
    server._update_client_trust = lambda: None
    return server


def test_historical_detection_deduplicates_and_sorts():
    clients = [Client(3, [4, 1, 4]), Client(1, [2, 1]), Client(2, [3, 3])]
    assert historical_class_owners(clients) == {
        1: (1, 3), 2: (1,), 3: (2,), 4: (3,),
    }
    assert singleton_owners(clients) == {2: 1, 3: 2, 4: 3}


def test_dropout_and_current_participation_do_not_change_history():
    clients = [Client(1, [5]), Client(2, [6]), Client(3, [5])]
    current_participants = [clients[1]]
    uploaded_ids = [2]
    assert singleton_owners(clients) == {6: 2}
    assert current_participants[0].id == uploaded_ids[0]


def test_singleton_transition_across_boundary_snapshots():
    clients = [Client(1, [7]), Client(2, [])]
    assert singleton_owners(clients) == {7: 1}
    clients[1].classes_so_far.append(7)
    assert singleton_owners(clients) == {}


def test_four_singleton_modes_match_factor_formulas():
    probabilities = torch.tensor([[0.8, 0.2], [0.6, 0.4]])
    logits = probabilities.log()
    distance = torch.tensor([0.25, 1.5])
    trust = torch.tensor([0.9, 0.4])
    entropy = -(probabilities * probabilities.log()).sum(dim=1)
    entropy_factor = torch.exp(-1.3 * entropy)
    bn_factor = torch.exp(-0.7 * distance)
    expected = {
        "uniform": torch.ones(2),
        "entropy": entropy_factor,
        "entropy_bn": entropy_factor * bn_factor,
        "entropy_bn_trust": entropy_factor * bn_factor * trust,
    }
    for mode in expected:
        if mode == "uniform":
            actual = torch.ones(2)
        else:
            actual = ReliabilityScorer(
                mode,
                reliability_beta=1.3,
                reliability_beta_entropy=1.3,
                reliability_beta_bn=0.7,
            ).score(logits, bn_distance=distance, trust=trust)
        assert torch.allclose(actual, expected[mode], atol=1e-7, rtol=1e-6)


def test_forced_sole_expert_overrides_argmax_source():
    # Keep both logits eligible in this direct override fixture.  If metadata
    # exposes only class 1, unseen-logit masking makes both teachers assign it
    # probability one and the ordinary argmax becomes an uninformative tie.
    teachers = {
        1: (ConstantTeacher([0.0, 0.2]), [0, 1]),
        2: (ConstantTeacher([0.0, 5.0]), [0, 1]),
    }
    server = fake_server("entropy", teachers, {1: 1}, {1: 0.8, 2: 0.9})
    images = torch.zeros(2, 1, 2, 2)
    labels = torch.ones(2, dtype=torch.long)
    ensemble, ordinary_sources, trust, bn = server._reliability_teacher_signals(
        images, labels
    )
    assert ordinary_sources.tolist() == [2, 2]
    ordinary = server.reliability_scorer.score(
        ensemble, targets=labels, bn_distance=bn, trust=trust
    )
    weights, sources, mask, available = server._apply_singleton_reliability(
        images, labels, ordinary, ordinary_sources
    )
    owner_expected = server.singleton_reliability_scorer.score(
        teachers[1][0](images), targets=labels
    )
    assert sources.tolist() == [1, 1]
    assert mask.all() and available.all()
    assert torch.allclose(weights, owner_expected)
    assert not torch.allclose(weights, ordinary)
    assert server._teacher_routing_mask(
        labels, torch.tensor([1]), 2
    ).sum() == 0


def test_missing_owner_falls_back_and_counts_unavailability():
    server = fake_server(
        "entropy", {2: (ConstantTeacher([0.0, 3.0]), [1])}, {1: 1}
    )
    images = torch.zeros(3, 1, 2, 2)
    labels = torch.ones(3, dtype=torch.long)
    ordinary = torch.tensor([0.2, 0.4, 0.6])
    sources = torch.tensor([2, 2, 2])
    actual, actual_sources, mask, available = server._apply_singleton_reliability(
        images, labels, ordinary, sources
    )
    assert torch.equal(actual, ordinary)
    assert torch.equal(actual_sources, sources)
    assert mask.all() and not available.any()
    assert server.singleton_unavailable_count == 3


def test_disabled_is_exact_pass_through_and_mixed_batch_override():
    teacher = ConstantTeacher([2.0, 0.0, 0.0])
    images = torch.zeros(3, 1, 2, 2)
    labels = torch.tensor([0, 1, 2])
    ordinary = torch.tensor([0.25, 0.5, 0.75])
    sources = torch.tensor([9, 9, 9])

    disabled = fake_server("disabled", {1: (teacher, [1])}, {1: 1})
    weights, routed, mask, available = disabled._apply_singleton_reliability(
        images, labels, ordinary, sources
    )
    assert torch.equal(weights, ordinary)
    assert torch.equal(routed, sources)
    assert not mask.any() and not available.any()

    enabled = fake_server("uniform", {1: (teacher, [1])}, {1: 1})
    weights, routed, mask, available = enabled._apply_singleton_reliability(
        images, labels, ordinary, sources
    )
    assert torch.equal(weights, torch.tensor([0.25, 1.0, 0.75]))
    assert routed.tolist() == [9, 1, 9]
    assert mask.tolist() == [False, True, False]
    assert available.tolist() == [False, True, False]


def test_bn_modes_use_owner_model_signal():
    server = fake_server(
        "entropy_bn_trust",
        {4: (BNTeacher([0.3, 1.2]), [1])},
        {1: 4},
        {4: 0.5},
    )
    images = torch.ones(2, 1, 3, 3)
    labels = torch.ones(2, dtype=torch.long)
    weights, sources, _, _ = server._apply_singleton_reliability(
        images, labels, torch.ones(2), torch.full((2,), -1)
    )
    assert sources.tolist() == [4, 4]
    assert torch.isfinite(weights).all()
    assert (weights < 1.0).all()


def test_logging_persists_singleton_correlation_fields():
    with tempfile.TemporaryDirectory() as run_dir:
        logger = ReliabilityLogger(run_dir)
        logger.add_batch(
            torch.tensor([0.2, 1.0, 0.4]),
            torch.tensor([1, 2, 1]),
            torch.tensor([4, -1, 4]),
            torch.tensor([False, True, True]),
            singleton_mask=torch.tensor([True, False, True]),
            singleton_mode="entropy_bn_trust",
            singleton_expert_available=torch.tensor([True, False, False]),
        )
        logger.finish_consolidation("none")
        with open(logger.path, "r") as handle:
            payload = json.load(handle)
        singleton = payload["consolidations"][0]["singleton_reliability"]
        assert singleton["mode"] == "entropy_bn_trust"
        assert singleton["samples"] == 2
        assert singleton["expert_available"] == 1
        assert singleton["expert_unavailable"] == 1
        assert math.isclose(singleton["mean_weight"], 0.3, rel_tol=1e-6)


def test_boundary_history_and_metrics_summary_persistence():
    server = OursV2.__new__(OursV2)
    server.singleton_reliability_mode = "uniform"
    server.singleton_reliability_config = {"mode": "uniform"}
    server.singleton_reliability_history = []
    server.singleton_unavailable_count = 2
    server.clients = [Client(3, [8, 8])]
    server._refresh_singleton_class_owners(0)
    server.clients[0].classes_so_far = []
    server._refresh_singleton_class_owners(1, global_round=4)
    assert server.singleton_reliability_history[0]["owners"] == {"8": 3}
    assert server.singleton_reliability_history[1]["owners"] == {}

    server.communication_accountant = SimpleNamespace(
        as_dict=lambda: {"total_mb": 0.0}
    )
    server.server_compute_timer = SimpleNamespace(
        as_dict=lambda: {"per_task": {}}
    )
    server.global_accuracy_matrix = []
    server.local_accuracy_matrix = []
    server.task_scheduler = None
    server.consolidation_manager = None
    server.reliability_logger = None
    server.reliability_config = {"reliability_mode": "none"}
    server.boundary_metrics = None
    server.robustness_scenario = None
    server.heterogeneity_config = SimpleNamespace(enabled=False)
    server.last_generator_losses = None
    server.last_classifier_losses = None
    server._task_start_time = None
    server.args = SimpleNamespace(async_mode=False)
    summary = Server._build_metrics_summary(server)
    persisted = summary["singleton_reliability"]
    assert persisted["mode"] == "uniform"
    assert persisted["latest_snapshot"]["owners"] == {}
    assert len(persisted["boundary_history"]) == 2
    assert persisted["unavailable_samples"] == 2


if __name__ == "__main__":
    test_historical_detection_deduplicates_and_sorts()
    test_dropout_and_current_participation_do_not_change_history()
    test_singleton_transition_across_boundary_snapshots()
    test_four_singleton_modes_match_factor_formulas()
    test_forced_sole_expert_overrides_argmax_source()
    test_missing_owner_falls_back_and_counts_unavailability()
    test_disabled_is_exact_pass_through_and_mixed_batch_override()
    test_bn_modes_use_owner_model_signal()
    test_logging_persists_singleton_correlation_fields()
    test_boundary_history_and_metrics_summary_persistence()
    print("singleton reliability tests passed")
