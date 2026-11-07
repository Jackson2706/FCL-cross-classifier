import json
import math
import os
import sys

import torch
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.boundary.generator_diagnostics import (
    FixedLatentBank,
    compute_kid,
    mean_uncertainty,
    run_generator_diagnostics,
)


class TinyGenerator(nn.Module):
    def forward(self, z, labels):
        del z
        return labels.float().view(-1, 1, 1, 1).expand(-1, 1, 2, 2)


class TinyOracle(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.head = nn.Linear(4, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[-1.0] * 4, [1.0] * 4]))
            self.head.bias.copy_(torch.tensor([1.0, -1.0]))

    def forward(self, images):
        return self.head(self.flatten(images))


def test_fixed_latent_bank_determinism():
    first = FixedLatentBank(5, 3, 4, 17)
    second = FixedLatentBank(5, 3, 4, 17)
    different = FixedLatentBank(5, 3, 4, 18)
    for class_id in range(3):
        assert torch.equal(first.latents_for_class(class_id), second.latents_for_class(class_id))
    assert not torch.equal(first.latents_for_class(0), different.latents_for_class(0))
    assert first.latents_for_class(0).data_ptr() == first.latents_for_class(0).data_ptr()


def test_compute_kid_identity_and_separation():
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(32, 6, generator=generator)
    y = x + 5.0
    assert abs(compute_kid(x, x)) < 1e-8
    assert compute_kid(x, y) > 0.0


def test_mean_uncertainty_matches_hand_computation():
    logits = torch.tensor([[0.0, 0.0], [math.log(3.0), 0.0]])
    expected = (
        math.log(2.0)
        - (0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    ) / 2.0
    assert math.isclose(mean_uncertainty(logits), expected, rel_tol=1e-6)


def test_run_generator_diagnostics_is_json_safe_and_restores_rng():
    generator = TinyGenerator()
    oracle = TinyOracle()
    for parameter in oracle.parameters():
        parameter.requires_grad_(False)
    bank = FixedLatentBank(3, 2, 5, 22)

    torch.manual_seed(101)
    before = torch.rand(1)
    result = run_generator_diagnostics(
        generator, oracle, bank, task=2, old_classes=[0, 1], device="cpu"
    )
    after = torch.rand(1)
    torch.manual_seed(101)
    expected_before = torch.rand(1)
    expected_after = torch.rand(1)

    assert torch.equal(before, expected_before)
    assert torch.equal(after, expected_after)
    json.dumps(result)
    expected_keys = {
        "task", "old_classes", "old_class_oracle_accuracy", "mean_uncertainty",
        "mean_bn_distance", "class_coverage", "classwise_kid", "taskwise_kid",
        "kid_note", "generator_forgetting",
    }
    assert expected_keys <= result.keys()
    assert 0.0 <= result["old_class_oracle_accuracy"] <= 1.0
    assert result["taskwise_kid"] is None
    assert result["kid_note"]
    assert all(parameter.grad is None for parameter in oracle.parameters())


if __name__ == "__main__":
    test_fixed_latent_bank_determinism()
    test_compute_kid_identity_and_separation()
    test_mean_uncertainty_matches_hand_computation()
    test_run_generator_diagnostics_is_json_safe_and_restores_rng()
    print("All generator diagnostic tests passed.")
