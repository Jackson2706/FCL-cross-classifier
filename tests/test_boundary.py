"""Fast CPU-only checks for Phase 4a boundary preservation."""

import json
import os
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.boundary.attacks import (
    density_gate,
    density_gated_adversarial_loss,
    fgsm_attack,
    pgd_light_attack,
    random_linf_attack,
)
from flcore.boundary.evaluation import evaluate_robust_accuracy
from flcore.boundary.diagnostics import (
    class_center_distance_matrix,
    classification_margins,
    margin_regularization_loss,
    prototype_drift,
    prototype_margin_loss,
    preserve_diagnostic_state,
    summarize_margins,
)
from flcore.servers.server_ourv2 import OursV2


class TwoClassLinear(nn.Module):
    def forward(self, inputs):
        value = inputs.reshape(inputs.shape[0], -1).sum(dim=1)
        return torch.stack((value, -value), dim=1)


def test_fgsm_matches_exact_sign_gradient_formula():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -0.5], [-0.25, 0.75]]))
    inputs = torch.tensor([[0.4, -0.2], [0.1, 0.3]], requires_grad=True)
    targets = torch.tensor([0, 1])
    epsilon = 0.03
    loss = F.cross_entropy(model(inputs), targets)
    gradient = torch.autograd.grad(loss, inputs)[0]
    expected = inputs.detach() + epsilon * gradient.sign()
    actual = fgsm_attack(
        model, inputs, targets, epsilon, clamp_min=-10.0, clamp_max=10.0
    )
    assert torch.equal(actual, expected)
    assert not actual.requires_grad


def test_pgd_remains_in_linf_epsilon_ball_and_valid_range():
    model = TwoClassLinear()
    inputs = torch.tensor([[0.25], [0.9]])
    targets = torch.tensor([0, 0])
    adversarial = pgd_light_attack(
        model, inputs, targets, epsilon=0.2, steps=4, alpha=0.09,
        clamp_min=0.0, clamp_max=1.0,
    )
    assert torch.max(torch.abs(adversarial - inputs)) <= 0.2 + 1e-7
    assert ((0.0 <= adversarial) & (adversarial <= 1.0)).all()


def test_random_control_matches_linf_budget_and_valid_range():
    torch.manual_seed(17)
    inputs = torch.tensor([[0.25, 0.75], [0.02, 0.98]])
    perturbed = random_linf_attack(
        inputs, epsilon=0.2, clamp_min=0.0, clamp_max=1.0
    )
    assert torch.max(torch.abs(perturbed - inputs)) <= 0.2 + 1e-7
    assert ((0.0 <= perturbed) & (perturbed <= 1.0)).all()
    assert not perturbed.requires_grad


def test_density_gate_uses_strict_threshold_and_batch_median():
    distances = torch.tensor([0.1, 0.4, 0.2])
    fixed, fixed_tau = density_gate(distances, tau=0.3)
    assert torch.equal(fixed, torch.tensor([True, False, True]))
    assert abs(fixed_tau - 0.3) < 1e-6
    median, median_tau = density_gate(distances, tau=None)
    assert torch.equal(median, torch.tensor([True, False, False]))
    assert abs(median_tau - 0.2) < 1e-6


def test_density_gate_omitted_mode_exactly_matches_median_mode():
    distances = torch.tensor([0.5, 0.1, 0.9, 0.3])
    omitted, omitted_tau = density_gate(distances)
    explicit, explicit_tau = density_gate(distances, mode="median")
    assert torch.equal(omitted, explicit)
    assert omitted_tau == explicit_tau


def test_density_gate_all_mode_accepts_every_sample():
    distances = torch.tensor([-100.0, 0.0, 100.0])
    gate, threshold = density_gate(distances, tau=-1000.0, mode="all")
    assert torch.equal(gate, torch.ones(3, dtype=torch.bool))
    assert threshold is None


def test_density_gate_median_mode_preserves_explicit_tau_override():
    distances = torch.tensor([0.1, 0.4, 0.2])
    gate, threshold = density_gate(distances, tau=0.3, mode="median")
    assert torch.equal(gate, torch.tensor([True, False, True]))
    assert abs(threshold - 0.3) < 1e-6


def test_robust_accuracy_matches_hand_built_case():
    model = TwoClassLinear().eval()
    loader = DataLoader(
        TensorDataset(torch.tensor([[0.1]]), torch.tensor([0])), batch_size=1
    )
    correct, total = evaluate_robust_accuracy(
        model, loader, attack="fgsm", epsilon=0.2,
        clamp_min=-1.0, clamp_max=1.0,
    )
    assert (correct, total) == (0, 1)


def test_adversarial_term_is_exactly_zero_when_lambda_is_zero():
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.0]], requires_grad=True)
    targets = torch.tensor([0, 1])
    weights = torch.tensor([0.4, 0.8])
    gate = torch.tensor([True, True])
    term = density_gated_adversarial_loss(
        logits, targets, weights, gate, lambda_adv=0.0
    )
    assert term.item() == 0.0


def test_margin_distribution_and_boundary_ratios_match_hand_built_logits():
    logits = torch.tensor([[3.0, 1.0, 0.0], [1.0, 2.0, 4.0], [0.0, -0.5, -1.0]])
    targets = torch.tensor([0, 1, 2])
    margins = classification_margins(logits, targets)
    assert torch.equal(margins, torch.tensor([2.0, -2.0, -1.0]))
    summary = summarize_margins(margins, threshold=0.0, band=1.0, bins=4, value_range=(-2, 2))
    assert summary["boundary_sample_ratio"] == 2 / 3
    assert summary["near_boundary_ratio"] == 1 / 3
    assert sum(summary["histogram"]["counts"]) == 3


def test_prototype_drift_and_class_center_matrix_geometry():
    previous = {0: torch.tensor([0.0, 0.0]), 1: torch.tensor([1.0, 1.0])}
    current = {0: torch.tensor([3.0, 4.0]), 1: torch.tensor([1.0, 1.0])}
    drift = prototype_drift(previous, current)
    assert drift == {0: 5.0, 1: 0.0}
    labels, matrix = class_center_distance_matrix(current)
    assert labels == [0, 1]
    assert torch.equal(matrix, matrix.T)
    assert torch.equal(matrix.diag(), torch.zeros(2))


def test_margin_regularizer_zero_lambda_and_positive_violation():
    logits = torch.tensor([[0.0, 1.0]], requires_grad=True)
    targets = torch.tensor([0])
    assert margin_regularization_loss(logits, targets, margin_lambda=0.0).item() == 0.0
    assert margin_regularization_loss(
        logits, targets, margin_target=1.0, margin_lambda=0.1
    ).item() > 0.0


def test_prototype_margin_zero_lambda_and_positive_violation():
    features = torch.tensor([[0.9, 0.0]], requires_grad=True)
    targets = torch.tensor([0])
    prototypes = {0: torch.tensor([0.0, 0.0]), 1: torch.tensor([1.0, 0.0])}
    assert prototype_margin_loss(
        features, targets, prototypes, margin_lambda=0.0
    ).item() == 0.0
    assert prototype_margin_loss(
        features, targets, prototypes, margin_target=1.0, margin_lambda=0.1
    ).item() > 0.0


def test_diagnostic_context_restores_rng_and_nested_module_modes():
    model = nn.Sequential(nn.Linear(2, 2), nn.Dropout()).train()
    model[1].eval()
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    with preserve_diagnostic_state(model):
        model.eval()
        random.random()
        np.random.rand()
        torch.rand(3)
    actual = (random.random(), float(np.random.rand()), float(torch.rand(())))
    assert actual == expected
    assert model.training is True
    assert model[1].training is False


def test_boundary_log_persists_density_gate_acceptance_fields():
    with tempfile.TemporaryDirectory() as output_dir:
        server = OursV2.__new__(OursV2)
        server.offlog = True
        server.save_folder = output_dir
        server.boundary_mode = "fgsm"
        server.boundary_diagnostics_enabled = False
        server.boundary_metrics = {
            "consolidations": [{
                "consolidation": 0,
                "accepted": 1,
                "total": 2,
                "adversarial_replay_acceptance_ratio": 0.5,
                "mean_adversarial_loss": 0.25,
                "density_tau": 0.3,
                "density_tau_policy": "fixed",
            }],
            "diagnostics": [],
        }

        server._write_boundary_log()

        with open(os.path.join(output_dir, "boundary_log.json")) as handle:
            payload = json.load(handle)
        consolidation = payload["regularizer_consolidations"][0]
        assert consolidation["adversarial_replay_acceptance_ratio"] == 0.5
        assert consolidation["density_tau"] == 0.3
        assert consolidation["density_tau_policy"] == "fixed"


if __name__ == "__main__":
    test_fgsm_matches_exact_sign_gradient_formula()
    test_pgd_remains_in_linf_epsilon_ball_and_valid_range()
    test_random_control_matches_linf_budget_and_valid_range()
    test_density_gate_uses_strict_threshold_and_batch_median()
    test_density_gate_omitted_mode_exactly_matches_median_mode()
    test_density_gate_all_mode_accepts_every_sample()
    test_density_gate_median_mode_preserves_explicit_tau_override()
    test_robust_accuracy_matches_hand_built_case()
    test_adversarial_term_is_exactly_zero_when_lambda_is_zero()
    test_margin_distribution_and_boundary_ratios_match_hand_built_logits()
    test_prototype_drift_and_class_center_matrix_geometry()
    test_margin_regularizer_zero_lambda_and_positive_violation()
    test_prototype_margin_zero_lambda_and_positive_violation()
    test_diagnostic_context_restores_rng_and_nested_module_modes()
    test_boundary_log_persists_density_gate_acceptance_fields()
    print("boundary tests passed")
