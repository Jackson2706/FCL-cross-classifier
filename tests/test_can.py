"""CAN (B09): equations with known answers and an end-to-end CPU smoke on the synthetic world."""

import math

import pytest
import torch
from feddms_fixtures import build_server, genreplay_args, make_world
from flcore.clients.client_can import allocate, alphas
from flcore.servers.server_can import CANGenerator, CANServer, gap_loss

CAN_KEYS = dict(algorithm="CAN", method_id="B09", generator_replay=False, consolidation_kd_weight=0.0,
                compat_visualization_draw=False, replay_mode="matched", global_rounds=2,
                can_lambda=0.67, can_syn_batch=8, can_lr_g=2e-3, can_syn_rounds=3, can_g_steps=2,
                can_warmup=1, can_kd_steps=2, can_ref_T=20.0, can_ref_lr=0.002, can_buffer_size=12,
                can_profile_iters=3, can_eps=1e-3, can_kd_T=2.0, can_alpha_cur=1.0, can_alpha_pre=1.0)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def test_alphas_eq13_14():
    a_new, a_pre = alphas(task=2, cpt=20, base_cur=1.0, base_pre=1.0)
    kappa, delta = math.log2(11), math.sqrt(2)
    assert abs(a_new - (1 + 1 / kappa) / delta) < 1e-12 and abs(a_pre - kappa * delta) < 1e-12


def test_allocate_largest_remainder_and_eq8():
    assert allocate([1.0, 1.0, 1.0], 10) == [4, 3, 3]
    # Eq. 7-8: accuracies 0.5 and 0.25 -> weights 2 and 4 -> 1/3 and 2/3 of the buffer
    assert allocate([1 / 0.5, 1 / 0.25], 9) == [3, 6]


def test_gap_loss_only_where_reference_is_correct():
    ref = torch.tensor([[5.0, 0.0], [5.0, 0.0]])
    srv = torch.tensor([[0.0, 5.0], [0.0, 5.0]])
    y = torch.tensor([0, 1])  # reference right on sample 0 only
    p = torch.softmax(ref[0], 0)
    kl = float((p * (torch.log_softmax(ref[0], 0) - torch.log_softmax(srv[0], 0))).sum())
    assert abs(float(gap_loss(ref, srv, y)) - (-kl / 2)) < 1e-5


def test_generator_table4_shape():
    g = CANGenerator(256, 32, 100)
    assert g(torch.randn(4, 256), torch.tensor([0, 1, 2, 3])).shape == (4, 3, 32, 32)
    assert sum(hasattr(m, "weight_orig") for m in g.modules()) == 3  # three spectral-normed convs


def test_can_end_to_end(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    server = build_server(CANServer, genreplay_args(data_dir, proto_dir, str(tmp_path / "o"), batch_size=64, **CAN_KEYS))
    server.train()
    assert all(c.optimizer.state for c in server.clients)  # sub-batch shards trained
    assert sorted(server.pools) == [0, 1, 2]  # no pool after the final task (never replayed)
    assert all(len(y) == 3 * 8 for _, y in server.pools.values())
    for t, (_, y) in server.pools.items():  # each pool holds only that task's classes
        assert set(y.tolist()) <= set(server.expertise_log[t])
    profiled = [c.profile for c in server.clients if c.profile]
    assert profiled and all(sum(n for _, n in p.values()) == 12 for p in profiled)
    assert server.global_eval.summary()["final_average_accuracy"] >= 0
