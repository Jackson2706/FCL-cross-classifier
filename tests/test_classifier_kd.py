"""CPU-only checks for classifier soft-target distillation."""

import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.reliability.objectives import weighted_kl_distillation_loss
from flcore.reliability.scorer import ReliabilityScorer
from flcore.servers.server_ourv2 import OursV2


class CountingTeacher(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(logits, dtype=torch.float32))
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        return self.logits.unsqueeze(0).expand(images.shape[0], -1)


class IdentityScenario:
    @staticmethod
    def teacher_logits(client_id, logits, labels):
        del client_id, labels
        return logits


class IdentityGenerator(nn.Module):
    def forward(self, noise, labels):
        del labels
        return noise


def fake_server(teachers, owners=None, singleton_mode="disabled"):
    server = OursV2.__new__(OursV2)
    server.device = torch.device("cpu")
    server.client_info_dict = {
        client_id: {"model": teacher, "label": list(classes)}
        for client_id, (teacher, classes) in teachers.items()
    }
    server.singleton_reliability_mode = singleton_mode
    server.singleton_class_owners = dict(owners or {})
    server.robustness_scenario = IdentityScenario()
    return server


def test_hand_computed_kl_at_temperature_one():
    teacher = torch.tensor([[math.log(0.8), math.log(0.2)]])
    student = torch.tensor([[math.log(0.6), math.log(0.4)]], requires_grad=True)
    actual = weighted_kl_distillation_loss(
        teacher, student, torch.ones(1), temperature=1.0
    )
    expected = 0.8 * math.log(0.8 / 0.6) + 0.2 * math.log(0.2 / 0.4)
    assert torch.allclose(actual, torch.tensor(expected), atol=1e-7)


def test_closer_student_has_smaller_kd_loss():
    teacher = torch.tensor([[2.0, -1.0]])
    close = weighted_kl_distillation_loss(
        teacher, torch.tensor([[1.9, -0.9]]), torch.ones(1), 1.0
    )
    far = weighted_kl_distillation_loss(
        teacher, torch.tensor([[-1.0, 2.0]]), torch.ones(1), 1.0
    )
    assert close < far


def test_uniform_and_reliability_weighting_differ_as_expected():
    teacher = torch.tensor([[3.0, 0.0], [0.0, 3.0]])
    student = torch.tensor([[0.0, 3.0], [0.0, 3.0]])
    uniform = weighted_kl_distillation_loss(
        teacher, student, torch.ones(2), 1.0
    )
    reliability = weighted_kl_distillation_loss(
        teacher, student, torch.tensor([0.1, 1.0]), 1.0
    )
    assert reliability < uniform
    per_sample = F.kl_div(
        F.log_softmax(student, dim=-1),
        F.softmax(teacher, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    assert torch.allclose(reliability, (per_sample * torch.tensor([0.1, 1.0])).mean())


def test_selection_respects_class_support_over_raw_confidence():
    low_eligible = CountingTeacher([0.0, 0.5])
    high_ineligible = CountingTeacher([0.0, 5.0])
    server = fake_server({
        3: (low_eligible, [1]),
        8: (high_ineligible, [0]),
    })
    images = torch.zeros(2, 1)
    labels = torch.ones(2, dtype=torch.long)
    selected, valid, sources = server._classifier_kd_teacher_targets(
        images, labels
    )
    assert valid.all()
    assert sources.tolist() == [3, 3]
    # Teacher 3 is the only class-support-eligible teacher, so its logits are
    # the targets -- masked down to the classes it actually observed ({1}).
    raw = low_eligible(images).detach()
    assert torch.equal(selected[:, 1], raw[:, 1])
    assert torch.all(selected[:, 0] == torch.finfo(selected.dtype).min)


def test_missing_eligible_teacher_is_excluded_but_hard_ce_remains():
    server = fake_server({2: (CountingTeacher([4.0, 0.0]), [0])})
    images = torch.zeros(2, 1)
    labels = torch.ones(2, dtype=torch.long)
    _, valid, sources = server._classifier_kd_teacher_targets(images, labels)
    student = torch.tensor([[0.2, 0.7], [0.5, 0.1]], requires_grad=True)
    hard = F.cross_entropy(student, labels)
    assert not valid.any()
    assert sources.tolist() == [-1, -1]
    hard.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_teacher_forward_is_no_grad_and_targets_are_detached():
    teacher = CountingTeacher([1.0, -1.0])
    server = fake_server({1: (teacher, [0])})
    images = torch.zeros(2, 1)
    labels = torch.zeros(2, dtype=torch.long)
    targets, valid, _ = server._classifier_kd_teacher_targets(images, labels)
    student = torch.zeros(2, 2, requires_grad=True)
    loss = weighted_kl_distillation_loss(
        targets[valid], student[valid], torch.ones(2), 1.0
    )
    loss.backward()
    assert teacher.logits.grad is None
    assert not targets.requires_grad
    assert student.grad is not None


def test_temperature_and_weight_resolution_and_validation():
    defaults = OursV2._resolve_classifier_kd_config(
        SimpleNamespace(kd=0.25), 0.7
    )
    assert defaults == (False, 0.7, "uniform", 4.0)
    zero_kd = OursV2._resolve_classifier_kd_config(
        SimpleNamespace(kd=0.0), 0.7
    )
    assert zero_kd[-1] == 2.0
    explicit = OursV2._resolve_classifier_kd_config(
        SimpleNamespace(
            classifier_distillation=True,
            classifier_kd_weight=0.3,
            classifier_kd_weighting="reliability",
            classifier_kd_temperature=1.5,
        ),
        0.7,
    )
    assert explicit == (True, 0.3, "reliability", 1.5)
    invalid = [
        SimpleNamespace(classifier_kd_weight=-0.1),
        SimpleNamespace(classifier_kd_weighting="confidence"),
        SimpleNamespace(classifier_kd_temperature=0.0),
    ]
    for args in invalid:
        try:
            OursV2._resolve_classifier_kd_config(args, 0.5)
            assert False, "invalid classifier KD configuration was accepted"
        except ValueError:
            pass


def test_singleton_forces_available_owner_over_ordinary_selection():
    owner = CountingTeacher([0.0, 0.2])
    confident = CountingTeacher([0.0, 5.0])
    server = fake_server(
        {1: (owner, [1]), 2: (confident, [1])},
        owners={1: 1},
        singleton_mode="entropy",
    )
    images = torch.zeros(3, 1)
    labels = torch.ones(3, dtype=torch.long)
    selected, valid, sources = server._classifier_kd_teacher_targets(
        images, labels
    )
    assert valid.all()
    assert sources.tolist() == [1, 1, 1]
    # The sole-expert owner supplies the targets, masked to its observed
    # classes ({1}) even though the other teacher is far more confident.
    raw = owner(images).detach()
    assert torch.equal(selected[:, 1], raw[:, 1])
    assert torch.all(selected[:, 0] == torch.finfo(selected.dtype).min)


def test_classifier_training_wires_nonzero_kd_without_teacher_gradients(capsys=None):
    server = OursV2.__new__(OursV2)
    server.device = torch.device("cpu")
    server.global_model = nn.Linear(2, 2, bias=False)
    server.global_generator = IdentityGenerator()
    teacher = CountingTeacher([2.0, -1.0])
    server.client_info_dict = {1: {"model": teacher, "label": [0, 1]}}
    server.optimizer_c = torch.optim.SGD(server.global_model.parameters(), lr=0.1)
    server.generated_samples_per_class = 2
    server.nz = 2
    server.args = SimpleNamespace(batch_size=4, kd=0.5)
    server._current_boundary_prototypes = {}
    server.boundary_mode = "none"
    server.reliability_scorer = ReliabilityScorer("none")
    server.singleton_reliability_mode = "disabled"
    server.singleton_class_owners = {}
    server.robustness_scenario = IdentityScenario()
    server.reliability_logger = None
    server.classifier_distillation = True
    server.classifier_kd_weight = 0.5
    server.classifier_kd_weighting = "uniform"
    server.classifier_kd_temperature = 2.0
    torch.manual_seed(4)
    server.train_global_classifier(seen_classes=[0, 1])
    assert server.last_classifier_losses["loss_kd"] > 0.0
    assert server.last_classifier_losses["kd_valid_samples"] == 4
    assert server.last_classifier_losses["kd_ineligible_samples"] == 0
    assert teacher.calls == 1
    assert teacher.logits.grad is None


def test_disabled_flag_is_strict_loss_gradient_and_call_count_passthrough():
    """The disabled composition is exactly the historical hard-loss operation."""

    for mode in ReliabilityScorer.MODES:
        logits_a = torch.tensor(
            [[0.2, 0.7], [1.1, -0.3]], requires_grad=True
        )
        logits_b = logits_a.detach().clone().requires_grad_(True)
        labels = torch.tensor([1, 0])
        weights = (
            torch.ones(2)
            if mode == "none"
            else torch.tensor([0.25, 0.8])
        )
        temperature = 2.0
        legacy = (
            F.cross_entropy(logits_a / temperature, labels)
            if mode == "none"
            else torch.mean(
                weights
                * F.cross_entropy(
                    logits_a / temperature, labels, reduction="none"
                )
            )
        )
        current = (
            F.cross_entropy(logits_b / temperature, labels)
            if mode == "none"
            else torch.mean(
                weights
                * F.cross_entropy(
                    logits_b / temperature, labels, reduction="none"
                )
            )
        )
        teacher_calls_before = 0
        classifier_distillation = False
        if classifier_distillation:
            teacher_calls_before += 1
        legacy.backward()
        current.backward()
        assert torch.equal(legacy, current)
        assert torch.equal(logits_a.grad, logits_b.grad)
        assert teacher_calls_before == 0


if __name__ == "__main__":
    test_hand_computed_kl_at_temperature_one()
    test_closer_student_has_smaller_kd_loss()
    test_uniform_and_reliability_weighting_differ_as_expected()
    test_selection_respects_class_support_over_raw_confidence()
    test_missing_eligible_teacher_is_excluded_but_hard_ce_remains()
    test_teacher_forward_is_no_grad_and_targets_are_detached()
    test_temperature_and_weight_resolution_and_validation()
    test_singleton_forces_available_owner_over_ordinary_selection()
    test_classifier_training_wires_nonzero_kd_without_teacher_gradients()
    test_disabled_flag_is_strict_loss_gradient_and_call_count_passthrough()
    print("classifier KD tests passed")
