"""Fast CPU-only checks for configurable OursV2 replay ratios."""

import os
import sys
from types import SimpleNamespace

import torch
from torch.utils.data import TensorDataset


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.clients.client_ourv2 import (
    ReplayDataset,
    _parse_replay_ratio,
    clientOursV2,
)


class StubGenerator:
    def __call__(self, z, labels):
        return torch.zeros(len(labels), 1)


def _make_client(missing_classes, ratio_marker="absent"):
    client = clientOursV2.__new__(clientOursV2)
    client.generator = StubGenerator()
    client.current_task = 1
    client.batch_size = 4
    client.id = 0
    client.classes_so_far = set(missing_classes)
    client.real_classes = set()
    client.nz = 3
    client.device = torch.device("cpu")
    client.args = SimpleNamespace()
    if ratio_marker != "absent":
        client.args.replay_real_synth_ratio = ratio_marker
    return client


def _make_train_data(length):
    return TensorDataset(torch.zeros(length, 1), torch.zeros(length, dtype=torch.long))


def test_parse_replay_ratio_accepts_positive_components():
    assert _parse_replay_ratio("1:2") == (1.0, 2.0)
    assert _parse_replay_ratio("2:1") == (2.0, 1.0)
    assert _parse_replay_ratio("1:1") == (1.0, 1.0)


def test_parse_replay_ratio_rejects_invalid_values():
    for value in ("0:1", "1:0", "-1:2", "abc", "", "1", "1:2:3"):
        try:
            _parse_replay_ratio(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for replay ratio {value!r}")


def test_default_replay_uses_legacy_samples_per_class_heuristic():
    train_data = _make_train_data(12)
    missing_classes = {2, 3}
    expected_per_class = max(10, len(train_data) // (len(missing_classes) + 1))

    for ratio_marker in ("absent", None):
        client = _make_client(missing_classes, ratio_marker=ratio_marker)
        loader = client.create_augmented_dataset(train_data)

        assert isinstance(loader.dataset, ReplayDataset)
        assert len(loader.dataset.syn_labels) == expected_per_class * len(missing_classes)


def test_configured_replay_uses_closed_form_ratio_budget():
    train_data = _make_train_data(12)
    missing_classes = {2, 3, 4}
    client = _make_client(missing_classes, ratio_marker="1:2")

    loader = client.create_augmented_dataset(train_data)

    synthetic_total = len(train_data) * (2.0 / 1.0)
    expected_per_class = max(1, int(synthetic_total // len(missing_classes)))
    assert expected_per_class == 8
    assert len(loader.dataset.syn_labels) == expected_per_class * len(missing_classes)


if __name__ == "__main__":
    test_parse_replay_ratio_accepts_positive_components()
    test_parse_replay_ratio_rejects_invalid_values()
    test_default_replay_uses_legacy_samples_per_class_heuristic()
    test_configured_replay_uses_closed_form_ratio_budget()
    print("replay ratio tests passed")
