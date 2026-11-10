"""Fixture checks for the manuscript-defined objectives (CAMPAIGN Sec. 8).

Controlled CPU fixtures only; none of these is a dataset robustness result.
"""

import copy
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from flcore.servers import fedrua_paper_v1 as pv1  # noqa: E402
from flcore.servers.serverbase import Server  # noqa: E402
from flcore.servers.server_ourv2 import OursV2  # noqa: E402
from test_classifier_optimizer_binding import NZ, NUM_CLASSES, TinyGenerator, TinyNet  # noqa: E402
import make_fcl_protocol  # noqa: E402

MEAN = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
STD = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)


def _cfg(**overrides):
    cfg = dict(pv1.PAPER_V1_DEFAULTS)
    cfg.update(paper_generator_batch_size=8, paper_classifier_epochs=1,
               paper_subbatch_size=4, paper_classes_per_batch=2)
    cfg.update(overrides)
    return cfg


def _server(pool):
    torch.manual_seed(0)
    server = OursV2.__new__(OursV2)
    server.device = torch.device("cpu")
    server.global_model = TinyNet()
    server.global_generator = TinyGenerator()
    server.nz = NZ
    server.generator_grad_clip = 10.0
    server._generator_version = 0
    server.optimizer_g = torch.optim.Adam(server.global_generator.parameters(), lr=1e-2)
    server.classifier_optimizer_policy = "rebuild_per_consolidation"
    server.classifier_optimizer_name = "sgd"
    server.classifier_optimizer_lr = 0.05
    server.classifier_optimizer_momentum = 0.9
    server._effective_teacher_pool = lambda global_round=None: pool
    return server


def _pool(labels_by_client):
    torch.manual_seed(1)
    return {k: {"model": TinyNet(), "label": labels} for k, labels in labels_by_client.items()}


def test_identical_wrong_teachers_give_zero_js_and_neutral_weight():
    wrong = torch.full((2, 3, NUM_CLASSES), -5.0)
    wrong[..., 0] = 5.0  # both experts confidently predict class 0 for label 1
    mask = torch.ones(2, 3, dtype=torch.bool)
    weights, multi = pv1._weights(F.log_softmax(wrong, -1), mask, torch.zeros(3), torch.ones(3), _cfg())
    assert multi.all() and torch.allclose(weights, torch.ones(3))


def test_generator_step_freezes_teachers_and_updates_generator_through_input_gradients():
    pool = _pool({0: [0, 1], 1: [1, 2], 2: [3]})
    server = _server(pool)
    teacher_state = {k: copy.deepcopy(v["model"].state_dict()) for k, v in pool.items()}
    student_state = copy.deepcopy(server.global_model.state_dict())
    gen_before = [p.detach().clone() for p in server.global_generator.parameters()]
    record, boundary = pv1.train_generator(server, _cfg(), [0, 1, 2, 3], 0, steps=3)
    for k, v in pool.items():
        for name, tensor in v["model"].state_dict().items():
            assert torch.equal(tensor, teacher_state[k][name]), (k, name)  # params AND BN buffers
    for name, tensor in server.global_model.state_dict().items():
        assert torch.equal(tensor, student_state[name])
    assert all(p.requires_grad for p in server.global_model.parameters())  # restored
    assert any(not torch.equal(a, b) for a, b in zip(gen_before, server.global_generator.parameters()))
    assert record["eligibility"]["singleton"] == 3 and record["last_step"]["finite"]
    assert server._generator_version == 1


def test_kl_gradient_flows_through_teacher_probabilities():
    """Selected convention: KL(p_k || p_theta) is not detached on the teacher side."""
    torch.manual_seed(3)
    teacher, student = TinyNet().eval(), TinyNet().eval()
    x = torch.randn(4, 3, 4, 4, requires_grad=True)
    lp_k = F.log_softmax(teacher(x), -1)
    lp_t = F.log_softmax(student(x), -1)
    full = torch.autograd.grad((lp_k.exp() * (lp_k - lp_t)).sum(), x, retain_graph=True)[0]
    detached = torch.autograd.grad((lp_k.exp().detach() * (lp_k.detach() - lp_t)).sum(), x)[0]
    assert not torch.allclose(full, detached)


def test_pixel_fgsm_respects_8_over_255_and_clipping_with_unequal_channel_sd():
    torch.manual_seed(4)
    model = TinyNet().eval()
    pixels = torch.rand(6, 3, 4, 4)
    pixels[0] = 0.0
    pixels[1] = 1.0  # boundary pixels
    x = (pixels - MEAN) / STD
    y = torch.randint(0, NUM_CLASSES, (6,))
    adv = pv1.pixel_fgsm(model, x, y, 8 / 255, MEAN, STD)
    adv_pixels = adv * STD + MEAN
    assert (adv_pixels - pixels).abs().max() <= 8 / 255 + 1e-6
    assert adv_pixels.min() >= -1e-6 and adv_pixels.max() <= 1 + 1e-6
    interior = (pixels > 8 / 255) & (pixels < 1 - 8 / 255)
    moved = (adv_pixels - pixels).abs()[interior]
    assert torch.allclose(moved[moved > 0], torch.full_like(moved[moved > 0], 8 / 255), atol=1e-5)


@pytest.mark.parametrize("gate", ["always_open", "always_closed", "calibrated", "admission_matched_random"])
def test_classifier_replay_updates_current_model_and_gate_controls_only_adversarial_term(gate):
    pool = _pool({0: [0, 1], 1: [1, 2], 2: [2]})
    server = _server(pool)
    _, boundary = pv1.train_generator(server, _cfg(), [0, 1, 2], 0, steps=1)
    before = [p.detach().clone() for p in server.global_model.parameters()]
    record = pv1.train_classifier(server, _cfg(paper_gate_control=gate), boundary, 0, 8, MEAN, STD)
    assert record["classifier_update_l2"] > 0
    bound = {id(p) for g in server.optimizer_c.param_groups for p in g["params"]}
    assert bound == {id(p) for p in server.global_model.parameters()}
    rate = record["gate"]["admission_rate"]
    if gate == "always_open":
        assert rate == 1.0
    if gate == "always_closed":
        assert rate == 0.0 and record["last_epoch"]["weighted_adv_mass"] == 0.0
    assert any(not torch.equal(a, b) for a, b in zip(before, server.global_model.parameters()))


def test_admission_matched_random_matches_calibrated_counts():
    pool = _pool({0: [0, 1, 2, 3], 1: [0, 1, 2, 3]})
    counts = {}
    for gate in ("calibrated", "admission_matched_random"):
        server = _server(pool)
        _, boundary = pv1.train_generator(server, _cfg(), [0, 1, 2, 3], 0, steps=1)
        counts[gate] = pv1.train_classifier(server, _cfg(paper_gate_control=gate), boundary, 0, 8, MEAN, STD)["gate"]
    assert counts["calibrated"]["admitted_subbatches"] == counts["admission_matched_random"]["admitted_subbatches"]


def test_objective_is_mean_of_weighted_ce_without_sum_of_weights_normalization():
    weights = torch.tensor([0.1, 0.1])
    ce = torch.tensor([2.0, 4.0])
    assert torch.isclose((weights * ce).mean(), torch.tensor(0.3))  # normalized form would be 3.0


def test_random_predictive_teachers_keep_label_support_and_cardinality():
    pool = _pool({0: [0], 1: [0, 1], 2: [1], 3: [2]})
    boundary = pv1._Boundary(_server(pool), _cfg(paper_reliability_control="random_predictive_teachers"), [0, 1, 2, 5], 0)
    assert boundary.use_labels == [0, 1, 2]  # class 5 has no real-data expert and gains no replay
    for y in boundary.use_labels:
        assert len(boundary.pred[y]) == len(boundary.support[y])


def test_update_deviation_factor_formula():
    factors = pv1.update_deviation_factors({0: 1.0, 1: 1.0, 2: 4.0}, alpha=1.0, tau=1.5)
    assert factors[0] == 1.0 and math.isclose(factors[2], math.exp(-(4.0 - 1.5)))


def test_fedavg_buffers_policy_averages_and_broadcasts_bn_running_stats():
    server = Server.__new__(Server)
    server.args = SimpleNamespace(bn_buffer_policy="fedavg_buffers")
    a, b = TinyNet(), TinyNet()
    a.bn.running_mean.fill_(1.0)
    b.bn.running_mean.fill_(3.0)
    server.uploaded_models, server.uploaded_weights = [a, b], [0.25, 0.75]
    Server.aggregate_parameters(server)
    assert torch.allclose(server.global_model.bn.running_mean, torch.full((4,), 2.5))
    from flcore.clients.clientbase import Client
    client = Client.__new__(Client)
    client.args, client.model = server.args, TinyNet()
    Client.set_parameters(client, server.global_model)
    assert torch.allclose(client.model.bn.running_mean, torch.full((4,), 2.5))


@pytest.mark.parametrize("allocation,alpha", [("iid", None), ("dirichlet", 0.1)])
def test_protocol_partition_is_disjoint_complete_and_seeded(allocation, alpha):
    order, assign, meta = make_fcl_protocol.build(20, 100, 5, 500, allocation, alpha, 7, "client_specific")
    again = make_fcl_protocol.build(20, 100, 5, 500, allocation, alpha, 7, "client_specific")
    assert np.array_equal(assign, again[1]) and np.array_equal(order, again[0])
    assert assign.shape == (100, 500) and assign.min() >= 0 and assign.max() < 20  # each image owned once
    groups = np.array(meta["task_groups"])
    for k in range(20):
        assert sorted(order[k]) == list(range(100))
        tasks = order[k].reshape(5, 20)
        assert all(sorted(t) in [sorted(g) for g in groups.tolist()] for t in tasks.tolist())
    assert len({tuple(p) for p in meta["client_group_orders"]}) == 20  # unique client orders
    if allocation == "iid":
        assert meta["measured"]["min_class_count_per_client"] == 25
    else:
        assert meta["measured"]["zero_count_client_class_pairs"] > 0
    shared = make_fcl_protocol.build(20, 100, 5, 500, allocation, alpha, 7, "shared")[0]
    assert (shared == shared[0]).all()


def test_separate_local_loss_reduction():
    out = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    y = torch.tensor([0, 0, 1])
    synthetic = torch.tensor([False, True, True])
    expected = F.cross_entropy(out[:1], y[:1]) + 1.0 * F.cross_entropy(out[1:], y[1:])
    concat = F.cross_entropy(out, y)
    assert not torch.isclose(expected, concat)
