"""Fast CPU checks for immutable expert caching and pool construction."""

import math
import os
import sys
from types import SimpleNamespace

import torch
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.experts.cache import ExpertCache, resolve_expert_cache_config
from flcore.servers.server_ourv2 import OursV2


class TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, inputs):
        return self.bn(self.linear(inputs))


class TinyClient:
    def __init__(self, client_id):
        self.id = client_id
        self.model_updates = 0
        self.generator_updates = 0

    def set_parameters(self, _model):
        self.model_updates += 1

    def set_generator_parameters(self, _generator):
        self.generator_updates += 1


class TinyCommunicationAccountant:
    def __init__(self):
        self.calls = []

    def record_downlink(self, model, recipients):
        self.calls.append((model, recipients))


def test_config_defaults_and_validation():
    assert resolve_expert_cache_config(SimpleNamespace()) == {
        "expert_cache_mode": "current_only",
        "expert_cache_staleness_gamma": 0.0,
    }

    for args in (
        SimpleNamespace(expert_cache_mode="unknown"),
        SimpleNamespace(expert_cache_staleness_gamma=-0.1),
    ):
        try:
            resolve_expert_cache_config(args)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid expert cache config was accepted")


def test_current_only_ignores_extra_cached_entries():
    cache = ExpertCache()
    cache.update(3, TinyExpert(), [9], global_round=1)
    current = {
        1: {"model": TinyExpert(), "label": [1], "sample_count": 4},
        2: {"model": TinyExpert(), "label": [2]},
    }

    pool = cache.effective_pool(current, 10, "current_only", 0.5)
    assert set(pool) == set(current)
    for client_id, info in current.items():
        assert pool[client_id] == {**info, "weight_scale": 1.0}


def test_cached_backfills_dropped_client():
    cache = ExpertCache()
    cache.update(3, TinyExpert(), [9], global_round=2)

    pool = cache.effective_pool(
        {1: {"model": TinyExpert(), "label": [1]}},
        global_round=5,
        mode="cached",
        gamma=0.0,
    )
    assert pool[3]["label"] == [9]
    assert pool[3]["weight_scale"] == 1.0


def test_cached_staleness_decay():
    cache = ExpertCache()
    cache.update(3, TinyExpert(), [9], global_round=4)
    gamma = 0.25

    weights = [
        cache.effective_pool({}, round_id, "cached_staleness", gamma)[3][
            "weight_scale"
        ]
        for round_id in (4, 6, 8)
    ]
    assert weights[0] >= weights[1] >= weights[2]
    assert math.isclose(weights[2], math.exp(-gamma * 4))


def test_missing_class_helpers():
    cache = ExpertCache()
    cache.update(3, TinyExpert(), [3], global_round=1)
    current = {1: {"model": TinyExpert(), "label": [1, 2]}}
    seen = [1, 2, 3, 4]

    assert set(cache.missing_expert_classes(current, seen)) == {3, 4}
    assert set(cache.missing_current_or_cached_classes(current, seen)) == {4}


def test_update_deep_copies_and_freezes_model():
    cache = ExpertCache()
    model = TinyExpert()
    cache.update(7, model, [1], global_round=3)

    entry = cache._entries[7]
    assert entry.model is not model
    assert all(not parameter.requires_grad for parameter in entry.model.parameters())
    assert entry.bn_statistics


def _minimal_server(mode, gamma=0.0):
    server = OursV2.__new__(OursV2)
    server.expert_cache_config = {
        "expert_cache_mode": mode,
        "expert_cache_staleness_gamma": gamma,
    }
    server.expert_cache = ExpertCache()
    server._expert_cache_update_counter = 0
    server.client_info_dict = {
        5: {"model": TinyExpert(), "label": [5]},
        2: {"model": TinyExpert(), "label": [2]},
    }
    server.expert_cache.update(9, TinyExpert(), [9], global_round=4)
    return server


def test_server_current_only_pool_is_ordered_noop():
    server = _minimal_server("current_only")
    pool = server._effective_teacher_pool()
    assert list(pool) == list(server.client_info_dict) == [5, 2]
    assert all(info["weight_scale"] == 1.0 for info in pool.values())


def test_server_cached_pool_backfills_missing_client():
    server = _minimal_server("cached")
    assert list(server._effective_teacher_pool()) == [5, 2, 9]


def test_server_cached_staleness_pool_scales_missing_client():
    gamma = 0.25
    server = _minimal_server("cached_staleness", gamma)
    scale = server._effective_teacher_pool(global_round=8)[9]["weight_scale"]
    assert math.isclose(scale, math.exp(-gamma * (8 - 4)))


def test_boundary_versioned_generator_broadcasts_only_new_versions():
    server = OursV2.__new__(OursV2)
    server.distillation_enabled = False
    server.clients = [TinyClient(0), TinyClient(1)]
    server.global_model = object()
    server.global_generator = object()
    server.generator_broadcast_policy = "boundary_versioned"
    server._generator_version = 0
    server._client_generator_version = {0: -1, 1: -1}
    server.communication_accountant = TinyCommunicationAccountant()

    server.send_models()
    server.send_models()
    assert [client.model_updates for client in server.clients] == [2, 2]
    assert [client.generator_updates for client in server.clients] == [1, 1]

    server._generator_version += 1
    server.send_models()
    assert [client.generator_updates for client in server.clients] == [2, 2]
    generator_calls = [
        recipients for model, recipients in server.communication_accountant.calls
        if model is server.global_generator
    ]
    assert generator_calls == [2, 2]


if __name__ == "__main__":
    test_config_defaults_and_validation()
    test_current_only_ignores_extra_cached_entries()
    test_cached_backfills_dropped_client()
    test_cached_staleness_decay()
    test_missing_class_helpers()
    test_update_deep_copies_and_freezes_model()
    test_server_current_only_pool_is_ordered_noop()
    test_server_cached_pool_backfills_missing_client()
    test_server_cached_staleness_pool_scales_missing_client()
    test_boundary_versioned_generator_broadcasts_only_new_versions()
    print("expert cache tests passed")
