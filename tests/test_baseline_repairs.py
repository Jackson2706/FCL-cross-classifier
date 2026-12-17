"""Mechanism checks independent of the historical model digests."""
from types import SimpleNamespace

import pytest
import torch
from feddms_fixtures import build_server, genreplay_args, make_world
from flcore.clients.clientFedLwF import old_class_kd
from flcore.clients.client_lander import bounding
from flcore.servers.server_exemplar import replay_draws
from flcore.servers.serverfednova import FedNova
from flcore.servers.serverfedprox import FedProx
from flcore.servers.serverFedLwF import FedLwFServer
from flcore.servers.serverdgr import serverDGR
from flcore.servers.servercoplay import serverCoplay
from flcore.servers.serverssi import FedSSI
from flcore.servers.serverrefedplus import ReFedPlus
from flcore.servers.serverGLFC import GLFCServer
from flcore.servers.serverMLCL import MFCLServer
from flcore.servers.serverfedcil import serverFedCIL


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("repair")))


def test_replay_fixed_budget_and_scaling():
    scores = torch.tensor([1., 3.], dtype=torch.double)
    draws = torch.multinomial(scores / 4, 10, replacement=True, generator=torch.Generator().manual_seed(4))
    ids, weights = replay_draws(scores, 10, 2, torch.Generator().manual_seed(4))
    assert ids.unique().numel() == len(ids) == 2
    assert torch.allclose(weights, torch.bincount(draws)[ids] / (10 * scores[ids] / 4).sqrt())


def test_hinge_precedes_reduction():
    assert bounding(torch.tensor([[0.], [2.]]), torch.zeros(2, 1), 2.) == 1


def test_old_class_kd_is_invariant_to_new_logits():
    x, t = torch.randn(2, 5, requires_grad=True), torch.randn(2, 5)
    loss = old_class_kd(x, t, [4, 1], 2)
    loss.backward()
    assert x.grad[:, [0, 2, 3]].count_nonzero() == 0
    assert x.grad[:, [4, 1]].count_nonzero() > 0


def test_nova_uses_accepted_steps_in_upload_order():
    def model(value):
        m = torch.nn.Linear(1, 1, bias=False)
        m.weight.data.fill_(value)
        return m
    s = SimpleNamespace(selected_clients=[SimpleNamespace(id=i, train_steps=t) for i, t in enumerate([1, 3, 7])],
                        uploaded_ids=[1, 0], uploaded_models=[model(6), model(2)],
                        uploaded_weights=[0.5, 0.5], global_model=model(0))
    FedNova.aggregate_parameters(s)
    assert s.global_model.weight.item() == pytest.approx(4.)


@pytest.mark.parametrize("cls,name", [(MFCLServer, "MFCL"), (FedProx, "FedProx"), (FedNova, "FedNova"), (FedLwFServer, "FedLwF"),
                                     (FedSSI, "FedSSI"), (ReFedPlus, "ReFedPlus"), (GLFCServer, "GLFC"),
                                     (serverFedCIL, "FedCIL"), (serverDGR, "FedDGR"), (serverCoplay, "Coplay")])
def test_two_tasks(cls, name, world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = genreplay_args(*world[:2], str(tmp_path / "out"), algorithm=name, teval=False, seval=False,
                          optimizer="sgd", mu=0.1, global_rounds=1, num_tasks=2, debug=False,
                          gen_epochs=1, generator_iterations=1, pim_iterations=1, cache_size=4, glfc_proxy_steps=1, kd_steps=1, g_steps=1)
    s = build_server(cls, args)
    assert [c.id for c in s.clients] == list(range(args.num_clients))
    if cls in (serverDGR, serverCoplay):
        s.batch_size_gen = 2
    s.train()
    c = s.clients[0]
    assert c.current_task == 1
    assert all(torch.isfinite(p).all() for p in s.global_model.parameters())
    if cls in (serverDGR, serverCoplay):
        assert sum(s.uploaded_weights) == pytest.approx(1.)
        assert s.optimizer_c.param_groups[0]["params"][0] is next(s.global_model.parameters())
        assert c.generator is not None and c.previous_model is not None
    if cls is serverFedCIL:
        assert c.local_generator is not s.global_generator
        assert c.local_generator is not s.clients[1].local_generator
        assert s.global_model.critic is s.global_generator.critic
    if cls is ReFedPlus:
        assert len(c.cached_samples) == 4
    if cls is FedSSI:
        assert any((w > 0).any() for w in c.param_importance.values())
    if cls is GLFCServer:
        assert c.exemplar_memory and s.proxy_data


def test_bounded_allocation_redistributes_excess():
    from flcore.servers.server_exemplar import bounded_allocation
    assert bounded_allocation([1, 0, 0], 9, 1, 5) == [5, 2, 2]
    assert bounded_allocation([0, 0], 8, 0, 3) == [3, 3]


def test_prompt_pull_updates_keys():
    from flcore.trainmodel.vit_prompt_l2p import Prompt
    model = Prompt(embed_dim=8)
    result = model(torch.randn(2, 4, 8))
    (result["prompted_embedding"].sum() - 0.1 * result["reduce_sim"]).backward()
    assert model.prompt_key.grad.norm() > 0


def test_weit_knowledge_transfer(world, tmp_path, monkeypatch):
    from flcore.servers.serverweit import FedWeIT
    monkeypatch.chdir(tmp_path)
    args = genreplay_args(*world[:2], str(tmp_path / "out"), algorithm="FedWeIT",
                          optimizer="adam", base_network="lenet", wd=0., lambda_l1=1e-5,
                          lambda_l2=1., global_rounds=1, num_tasks=2, sparse_comm=True,
                          client_sparsity=.3, server_sparsity=.3, join_ratio=1.)
    server = build_server(FedWeIT, args)
    server.train()
    client = server.clients[0]
    state = client.tasks[1]
    assert any(state.bank[0] is weights and owner != client.id for owner, weights in server.bank)
    assert any(a.grad.abs().sum() > 0 for a in state.attention.values())
    assert all(a.grad is not None for a in client.tasks[0].adaptive.values())
    assert (server.global_model[0].weight == 0).any()
