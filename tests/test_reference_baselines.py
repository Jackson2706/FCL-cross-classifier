"""Reference baselines (real-exemplar / other-memory): FeDMRA (B10), FedCBDR (B13), FEAT-F (B14),
CLIF-F (B15), ReSCENE (B11).
Known answers for their equations and CPU end-to-end smokes on the synthetic world."""

import pytest
import torch
import torch.nn.functional as F
from feddms_fixtures import build_server, genreplay_args, make_world
from flcore.clients.client_exemplar import ETFHead, gsa_loss, head_grad_norm, projector, tts_loss
from flcore.servers.server_exemplar import (CLIFServer, FEATServer, FedCBDRServer, FeDMRAServer, draw_distinct,
                                            leverage_scores, lewis_weights)
from flcore.servers.server_rescene import ReSCENEServer, herding

COMMON = dict(generator_replay=False, consolidation_kd_weight=0.0, compat_visualization_draw=False,
              replay_mode="matched", global_rounds=2)
FEDMRA = dict(algorithm="FeDMRA", method_id="B10", fedmra_memory=24, fedmra_m_min=0, fedmra_m_max=16,
              fedmra_a=0.5, fedmra_delta=0.1, fedmra_pim_lambda=0.5, fedmra_pim_lr=0.01, fedmra_pim_epochs=2,
              fedmra_pim_batch=8)
CBDR = dict(algorithm="FedCBDR", method_id="B13", cbdr_per_task=10, cbdr_client_cap=100, cbdr_tau_old=0.9, cbdr_tau_new=1.1,
            cbdr_w_old=1.1, cbdr_w_new=0.9)
FEAT = dict(algorithm="FEAT", method_id="B14", cbdr_per_task=10, cbdr_client_cap=100, feat_scale=16.0, feat_lambda=0.1, feat_tau=0.07,
            feat_ema=0.7)
CLIF = dict(algorithm="CLIF", method_id="B15", clif_per_task=3, clif_p=1.0, clif_views=2)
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


def test_etf_prototypes_eq2():
    head = ETFHead(6, 5, 16.0, 0)
    head.set_classes([0, 2, 3, 4], [])
    W = head.W[:, [0, 2, 3, 4]]
    G = W.T @ W
    assert torch.allclose(G.diagonal(), torch.ones(4), atol=1e-5)
    assert torch.allclose(G[~torch.eye(4, dtype=torch.bool)], torch.full((12,), -1 / 3), atol=1e-5)
    assert float(head.W[:, 1].abs().sum()) == 0 and float(head.egc[0]) == 0
    logits = head.eval()(torch.randn(3, 6))
    assert bool((logits[:, 1] == -1e4).all())


def test_projector_and_egc_correction():
    head = ETFHead(6, 4, 1.0, 1)
    head.set_classes([0, 1, 2, 3], [0, 1])
    P = head.PH
    assert torch.allclose(P @ P, P, atol=1e-5) and torch.allclose(P @ head.W[:, 2:], head.W[:, 2:], atol=1e-5)
    assert torch.allclose(projector(head.W[:, :2]), head.PT, atol=1e-6)
    assert float(head.egc[2]) == 1 and float(head.egc[3]) == 1  # max(|C| - 1, 1)
    head.eval()
    x = torch.randn(5, 6)
    plain = head(x).clone()
    head.egc[0], head.egc[1] = 1.0, 1e6  # prior above any energy: gate is 0, no change
    assert torch.allclose(head(x), plain, atol=1e-5)
    head.egc[1] = 0.0
    f = F.normalize(x, dim=1)
    e_h, e_t = (f @ head.PH).pow(2).sum(1), (f @ head.PT).pow(2).sum(1)
    g = (e_h / (e_h + e_t + 1e-8)).unsqueeze(1)
    want = F.normalize(f - g * f @ head.PH + g * f @ head.PT, dim=1) @ head.W
    assert torch.allclose(head(x), want, atol=1e-5)


def test_gsa_loss_known_answer():
    gen = torch.Generator().manual_seed(0)
    h, W = torch.randn(5, 4, generator=gen), F.normalize(torch.randn(4, 3, generator=gen), dim=0)
    y = torch.tensor([0, 0, 1, 2, 2])
    f, w = F.normalize(h, dim=1), W[:, y].T
    rows = []
    for a in range(5):
        pf = F.softmax(f[a] @ f.T / 0.5, 0)
        pp = F.softmax(w[a] @ w.T / 0.5, 0)
        rows.append((pf * (pf / pp).log()).sum())
    want = (torch.stack(rows[:2]).mean() + rows[2] + torch.stack(rows[3:]).mean()) / 3
    assert torch.allclose(gsa_loss(h, y, W, 0.5), want, atol=1e-6)


def test_lewis_weights():
    gen = torch.Generator().manual_seed(0)
    A = torch.randn(40, 5, generator=gen, dtype=torch.float64)
    assert torch.allclose(lewis_weights(A, 2), leverage_scores([A]), atol=1e-6)
    w = lewis_weights(A, 1, iters=500, tol=1e-12)
    s = w ** (1 - 2 / 1)
    fixed = ((A @ torch.linalg.inv(A.T @ (s[:, None] * A))) * A).sum(1) ** 0.5
    assert torch.allclose(w, fixed, rtol=1e-6) and abs(float(w.sum()) - 5) < 1e-6  # sum = rank


def test_draw_distinct():
    gen = torch.Generator().manual_seed(0)
    p = torch.tensor([0.7, 0.1, 0.1, 0.1, 0.0])
    idx, cnt = draw_distinct(p, 3, gen)
    assert len(torch.unique(idx)) == 3 and 4 not in idx.tolist() and bool((cnt >= 1).all())
    assert len(draw_distinct(p, 9, gen)[0]) == 4  # capped at the support
    assert len(draw_distinct(p, 0, gen)[0]) == 0
    assert len(draw_distinct(torch.zeros(3), 2, gen)[0]) == 2  # zero mass -> uniform
    owner = torch.tensor([0, 0, 1, 1, 1])
    idx, _ = draw_distinct(torch.tensor([0.4, 0.4, 0.1, 0.1, 0.0]), 4, gen, owner, [1, 5])
    assert len(idx) == 3 and int((idx < 2).sum()) == 1  # owner 0 capped at 1; owner 1 has 2 drawable rows
    for _ in range(20):  # a capped owner stops accruing repeats
        idx, cnt = draw_distinct(torch.ones(2), 2, gen, torch.tensor([0, 1]), [1, 1])
        assert cnt.tolist() == [1, 1]
    idx, cnt = draw_distinct(torch.tensor([1.0, 1e-20]), 2, gen)
    assert int(cnt[0]) > 1  # extreme skew: repeats are not lost to rounding
    big = torch.tensor([1.0] + [1e-9] * 50)
    assert len(draw_distinct(big, 50, gen)[0]) == 50  # extreme skew stays bounded


def test_draw_distinct_matches_iid_first_appearances():
    """Monte Carlo: first-two-distinct pairs and repeat counts against literal i.i.d. draws."""
    p = torch.tensor([0.5, 0.3, 0.2])
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
    N = 1500
    ref_pairs, ref_rep = {}, 0
    for _ in range(N):
        seen, draws = [], 0
        while len(seen) < 2:
            s = int(torch.multinomial(p, 1, generator=g1))
            draws += 1
            if s not in seen:
                seen.append(s)
        ref_pairs[tuple(seen)] = ref_pairs.get(tuple(seen), 0) + 1
        ref_rep += draws - 2
    pairs, rep = {}, 0
    for _ in range(N):
        idx, cnt = draw_distinct(p, 2, g2)
        pairs[tuple(idx.tolist())] = pairs.get(tuple(idx.tolist()), 0) + 1
        rep += int(cnt.sum()) - 2
    for k in ref_pairs:
        assert abs(ref_pairs[k] - pairs.get(k, 0)) / N < 0.05
    assert abs(ref_rep - rep) / N < 0.1


def test_growing_head_mask():
    from types import SimpleNamespace
    from flcore.clients.client_exemplar import clientExemplar
    c = SimpleNamespace(active=[0, 2])
    out = clientExemplar.grow(c, torch.zeros(2, 4))
    assert bool(torch.isinf(out[:, [1, 3]]).all()) and bool((out[:, [0, 2]] == 0).all())
    assert torch.allclose(F.cross_entropy(out, torch.tensor([0, 2])), torch.log(torch.tensor(2.0)))


@pytest.mark.parametrize("cls,keys", [(FeDMRAServer, FEDMRA), (FedCBDRServer, CBDR), (FEATServer, FEAT),
                                      (CLIFServer, CLIF), (ReSCENEServer, RESCENE)])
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
    if cls in (FedCBDRServer, FEATServer, CLIFServer):
        for c in caches:
            assert len(c.cache_weights) == len(c.cache_y)
            assert torch.isfinite(c.cache_weights).all() and (c.cache_weights > 0).all()
    if cls is FeDMRAServer:
        assert sum(len(c.cache_y) for c in caches) <= 24
    if cls is FedCBDRServer:  # 10 replacement draws per boundary (T - 1 = 3 boundaries)
        assert 0 < sum(len(c.cache_y) for c in caches) <= 30
    if cls is CLIFServer:  # <= 3 distinct per client per boundary; repeats are weights
        for c in caches:
            assert len(torch.unique(c.cache_x.reshape(len(c.cache_x), -1), dim=0)) <= 9
    if cls is FEATServer:
        head = server.global_model.head
        assert bool(head.seen.all()) and float(head.egc[0]) == 1 and float(head.egc[1]) > 0


def test_joint_loader_empty_and_small_shards():
    """Empty Dirichlet shards must not crash RandomSampler; shards below one batch still train (no drop_last)."""
    from types import SimpleNamespace
    from flcore.clients.client_exemplar import clientExemplar
    for n in (0, 5):
        data = SimpleNamespace(X=torch.rand(n, 3, 4, 4), Y=torch.zeros(n), transform=None)
        c = SimpleNamespace(current_data=lambda task, d=data: d, cache_x=None, cache_y=None, batch_size=64)
        batches = list(clientExemplar.joint_loader(c, 0))
        assert sum(len(y) for _, y in batches) == n
