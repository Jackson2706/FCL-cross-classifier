"""Reference baselines (real-exemplar / other-memory): FeDMRA (B10), FedCBDR (B13), ReSCENE (B11).
Known answers for their equations and CPU end-to-end smokes on the synthetic world."""

import pytest
import torch
import torch.nn.functional as F
from feddms_fixtures import build_server, genreplay_args, make_world
from flcore.clients.client_exemplar import head_grad_norm, tts_loss
from flcore.servers.server_exemplar import FedCBDRServer, FeDMRAServer, leverage_scores
from flcore.servers.server_rescene import ReSCENEServer, herding

COMMON = dict(generator_replay=False, consolidation_kd_weight=0.0, compat_visualization_draw=False,
              replay_mode="matched", global_rounds=2)
FEDMRA = dict(algorithm="FeDMRA", method_id="B10", fedmra_memory=24, fedmra_m_min=0, fedmra_m_max=16,
              fedmra_a=0.5, fedmra_delta=0.1, fedmra_pim_lambda=0.5, fedmra_pim_lr=0.01, fedmra_pim_epochs=2,
              fedmra_pim_batch=8)
CBDR = dict(algorithm="FedCBDR", method_id="B13", cbdr_per_task=10, cbdr_tau_old=0.9, cbdr_tau_new=1.1,
            cbdr_w_old=1.1, cbdr_w_new=0.9)
RESCENE = dict(algorithm="ReSCENE", method_id="B11", rescene_ipc=2, rescene_dm_steps=2, rescene_rho=5.0,
               rescene_dm_lr=1.0, rescene_dm_momentum=0.5, rescene_server_epochs=1, rescene_server_batch=8,
               rescene_server_lr=0.01, rescene_sample_alpha=0.5, rescene_logit_tau=1.0,
               rescene_buffer_per_class=3, rescene_temporal_fraction=0.75)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def _orth(n, gen):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return q


def test_leverage_invariant_to_isvd_encryption():
    gen = torch.Generator().manual_seed(0)
    blocks = [torch.randn(n, 6, generator=gen, dtype=torch.float64) for n in (5, 7)]
    plain = leverage_scores(blocks)
    Q = _orth(6, gen)
    Ps = [_orth(len(b), gen) for b in blocks]
    U, S, _ = torch.linalg.svd(torch.cat([P @ b @ Q for P, b in zip(Ps, blocks)]), full_matrices=False)
    rows = torch.split(U, [len(b) for b in blocks])
    decrypted = torch.cat([(P.T @ u) for P, u in zip(Ps, rows)])  # each client undoes its own P_k
    assert torch.allclose((decrypted ** 2).sum(1), plain, atol=1e-10)
    assert abs(float(plain.sum()) - 6) < 1e-9  # leverage scores sum to the rank


def test_tts_loss_known_answer():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 3.0]])
    y = torch.tensor([0, 2])  # sample 0 old (class 0), sample 1 new
    scaled = torch.stack([logits[:, 0] / 0.9, logits[:, 1] / 1.1, logits[:, 2] / 1.1], 1)
    expect = 1.1 * F.cross_entropy(scaled[:1], y[:1]) + 0.9 * F.cross_entropy(scaled[1:], y[1:])
    assert torch.allclose(tts_loss(logits, y, {0}, 0.9, 1.1, 1.1, 0.9), expect)


def test_head_grad_norm_matches_autograd():
    head = torch.nn.Linear(4, 3)
    h = torch.randn(2, 4)
    y = torch.tensor([1, 2])
    for i in range(2):
        head.zero_grad()
        F.cross_entropy(head(h[i:i + 1]), y[i:i + 1]).backward()
        g = torch.sqrt(head.weight.grad.pow(2).sum() + head.bias.grad.pow(2).sum())
        assert torch.allclose(head_grad_norm(head(h).detach(), h, y)[i], g, atol=1e-6)


def test_herding_picks_running_mean_closest_to_target():
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    assert herding(z, torch.tensor([0.6, 0.8]), 1).tolist() == [2]
    assert herding(z, torch.tensor([0.5, 0.5]), 2).tolist()[:2] in ([2, 0], [2, 1], [0, 1], [1, 0])
    assert herding(z, torch.tensor([0.5, 0.5]), 5).numel() == 3  # budget above pool size keeps all


def _rows_subset(cache, data_x):
    flat = data_x.reshape(len(data_x), -1)
    return all(bool((flat == row.reshape(1, -1)).all(1).any()) for row in cache)


@pytest.mark.parametrize("cls,keys", [(FeDMRAServer, FEDMRA), (FedCBDRServer, CBDR), (ReSCENEServer, RESCENE)])
def test_reference_end_to_end(world, tmp_path, monkeypatch, cls, keys):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    server = build_server(cls, genreplay_args(data_dir, proto_dir, str(tmp_path / "o"), **{**COMMON, **keys}))
    server.train()
    assert server.global_eval.summary()["final_average_accuracy"] >= 0
    if cls is ReSCENEServer:
        sizes = torch.bincount(torch.cat(server.buffer_y))
        assert len(server.buffer_y) > 0 and int(sizes.max()) <= 3
        return
    caches = [c for c in server.clients if c.cache_x is not None and len(c.cache_y)]
    assert caches
    for c in caches:  # exemplars are real training rows of that client (never calibration / test)
        train_x = torch.cat([c.load_train_data(task=t).dataset.X for t in range(server.num_tasks)])
        assert _rows_subset(c.cache_x, train_x)
    if cls is FeDMRAServer:
        assert sum(len(c.cache_y) for c in caches) <= 24
