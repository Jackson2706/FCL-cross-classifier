"""PRO / PRO-MAX (B12a/b): key equations and an end-to-end CPU smoke on the synthetic world."""

import pytest
import torch
from feddms_fixtures import build_server, genreplay_args, make_world
from flcore.clients.client_pro import transport
from flcore.common.ssl import average_states, nt_xent
from flcore.servers.server_pro import PROServer

PRO_KEYS = dict(algorithm="PRO", method_id="B12a", generator_replay=False, consolidation_kd_weight=0.0,
                compat_visualization_draw=False, replay_mode="matched", pro_adapter_widths=[8],
                pro_plastic_rounds=1, pro_lambda_prox=1e-2, pro_lambda_aux=0.05, pro_aux_head=[8, 4],
                pro_fit_epochs=1, pro_rehearsal_epochs=1, pro_pseudo_per_class=5, pro_gamma=0.1,
                pro_var_floor=1e-8, global_rounds=2)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def test_transport_known_answer():
    u_before = torch.tensor([[0.0, 0.0], [1.0, 0.0], [10.0, 10.0]])
    drift = torch.tensor([[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]])
    delta, q = transport(u_before, drift, torch.zeros(2), k=2, tau_u=1.0)
    w0, w1 = 1.0, float(torch.exp(torch.tensor(-0.5)))  # d = 0 and 1, the far sample is not a neighbour
    assert torch.allclose(delta, torch.tensor([(w0 * 1 + w1 * 3) / (w0 + w1), 0.0]), atol=1e-6)
    assert abs(q - (w0 + w1)) < 1e-6


def test_transport_median_bandwidth():
    u_before = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    drift = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    delta, q = transport(u_before, drift, torch.zeros(2), k=2, tau_u="median")
    d = torch.tensor([0.0, 4.0])  # torch.median takes the lower middle value -> 0 -> clamped to eps
    tau_sq = d.median().clamp_min(1e-12)
    w = torch.exp(-d / (2 * tau_sq))
    assert torch.allclose(delta, (w[:, None] * drift).sum(0) / w.sum(), atol=1e-6)


def test_average_states_weighted():
    a = {"w": torch.tensor([0.0]), "n": torch.tensor(3)}
    b = {"w": torch.tensor([3.0]), "n": torch.tensor(7)}
    out = average_states([a, b], [1, 2])
    assert torch.allclose(out["w"], torch.tensor([2.0])) and int(out["n"]) == 3


def test_nt_xent_prefers_aligned_views():
    v = torch.eye(4)
    assert nt_xent(v, v, 0.5) < nt_xent(v, v.roll(1, 0), 0.5)


@pytest.mark.parametrize("pro_max", [False, True])
def test_pro_end_to_end(world, tmp_path, monkeypatch, pro_max):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    extra = dict(pro_max=True, pro_max_calib_size=8, pro_max_neighbors=3, pro_max_tau_u="median",
                 ssl_warmup_rounds=1, ssl_warmup_head=[8, 4]) if pro_max else {}
    args = genreplay_args(data_dir, proto_dir, str(tmp_path / "o"), **{**PRO_KEYS, **extra})
    server = build_server(PROServer, args)
    assert server.global_generator is None
    # Eq. 7 check after the first task: aggregated mean equals the mean over all clients' features
    orig = server._refresh_memory
    checked = {}

    def refresh():
        orig()
        if not checked:
            feats, labels = [], []
            for c in server.clients:
                data = c.load_train_data(task=c.current_task).dataset
                feats.append(c.base_features(data.X).cpu())
                labels.append(torch.as_tensor(data.Y).long())
            f, y = torch.cat(feats), torch.cat(labels)
            for cls, (mu, _) in server.memory.items():
                assert torch.allclose(mu, f[y == cls].mean(0), atol=1e-5)
            checked["ok"] = True

    server._refresh_memory = refresh
    frozen_checks = []
    from flcore.clients.client_pro import clientPRO
    orig_train = clientPRO.train

    def train(self, task=None):
        before = {k: v.clone() for k, v in self.model.base.state_dict().items()}
        orig_train(self, task)
        if self.round_in_task >= 1:  # past pro_plastic_rounds: the base must not move
            frozen_checks.append(all(torch.equal(before[k], v) for k, v in self.model.base.state_dict().items()))

    monkeypatch.setattr(clientPRO, "train", train)
    server.train()
    assert checked and len(server.memory) == 8  # every class of the 4 tasks has a memory entry
    assert frozen_checks and all(frozen_checks)
    assert server.global_eval.summary()["final_average_accuracy"] >= 0
