"""FedDMS v2 CPU tests on small artificial tensors (spec §21, items 1-26). No data files except the pinned
protocol metadata in the launcher tests, no GPU, no training run.
Run: python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2.py"""

import copy
import itertools
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "system"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from flcore.clients import clientbase  # noqa: E402
from flcore.clients.client_feddms_v2 import clientFedDMSv2  # noqa: E402
from flcore.feddms_v2 import assignment as A  # noqa: E402
from flcore.feddms_v2 import diagnostics as D  # noqa: E402
from flcore.feddms_v2 import projection as P  # noqa: E402
from flcore.feddms_v2.aggregation import steward_gated_head  # noqa: E402
from flcore.feddms_v2.losses import RowFreezer, loss_terms  # noqa: E402
from flcore.feddms_v2.memory import ExemplarMemory, ResurrectionError  # noqa: E402
from flcore.servers import serverbase  # noqa: E402
from flcore.servers.server_feddms_v2 import FedDMSv2Server, _jsonable, check_v2  # noqa: E402
from flcore.trainmodel.models import BaseHeadSplit  # noqa: E402
from utils.data_utils import Transform_dataset  # noqa: E402

C, D_IN, D_FEAT = 6, 12, 8


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return BaseHeadSplit(nn.Sequential(nn.Flatten(), nn.Linear(D_IN, D_FEAT), nn.BatchNorm1d(D_FEAT), nn.ReLU()),
                         nn.Linear(D_FEAT, C))


def rows(n, c, task=0, seed=0):
    g = torch.Generator().manual_seed(seed * 100 + c)
    return torch.rand(n, D_IN, generator=g) + c, torch.full((n,), c)


def memory_with(task_classes, capacity=12, n=10, seed=0, client=0):
    mem = ExemplarMemory(capacity, client, seed)
    X = torch.cat([rows(n, c)[0] for c in task_classes])
    Y = torch.cat([rows(n, c)[1] for c in task_classes])
    mem.offer(0, X, Y)
    return mem


# ------------------------------------------------------------------ 1-4 memory
def test_01_capacity_enforced():
    mem = memory_with([0, 1], capacity=12)
    with pytest.raises(AssertionError, match="exceeds capacity"):
        mem.apply({0: 7, 1: 6})
    mem.apply({0: 6, 1: 6})
    assert mem.occupied() == 12 and mem.accounting()["unused"] == 0
    res = A.solve("U", {0: {0: 225, 1: 225, 2: 3}}, 0.5, 2, 1, {0: 50})
    assert sum(res["alloc"][0].values()) <= 50 and res["alloc"][0][2] == 3  # capped by availability, leftover re-spread


def test_02_irreversible_eviction():
    mem = memory_with([0, 1])
    mem.apply({0: 6, 1: 6})
    kept = list(mem.ids[0])
    mem.apply({0: 2, 1: 6})  # shrink class 0 (no new exposure)
    assert list(mem.ids[0]) == kept[:2] and len(mem.evicted[0]) == 4
    with pytest.raises(ResurrectionError):
        mem.apply({0: 5, 1: 6})  # cannot grow back without new real exposure
    mem.apply({1: 6})  # class 0 fully evicted
    assert mem.availability().get(0, 0) == 0
    with pytest.raises(ResurrectionError):
        mem.apply({0: 1, 1: 5})
    res = A.solve("R", {0: mem.availability(), 1: {0: 10, 1: 10}}, 1.0, 1, 1, {0: 12, 1: 12})
    assert 0 not in res["assign"][0]  # no longer eligible to steward class 0


def test_03_historical_data_access_blocked(monkeypatch):
    c = make_client(task=1)
    monkeypatch.setattr(clientbase.Client, "load_train_data", lambda self, task, batch_size=None: "loaded")
    with pytest.raises(ResurrectionError, match="task 0"):
        c.load_train_data(task=0)
    assert c.load_train_data(task=1) == "loaded"


def test_04_deterministic_selection():
    a, b, other = memory_with([0, 1]), memory_with([0, 1]), memory_with([0, 1], seed=1)
    for m in (a, b, other):
        m.apply({0: 6, 1: 6})
    assert list(a.ids[0]) == list(b.ids[0]) and list(a.ids[0]) != list(other.ids[0])
    assert torch.equal(a.x[0], b.x[0])
    x1, y1 = a.replay([(0, 9), (1, 4)], seed=5)
    x2, y2 = b.replay([(0, 9), (1, 4)], seed=5)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    # every retained exemplar is used once before any repeat
    xs = x1[y1 == 0][:6]
    assert len({tuple(r.tolist()) for r in xs}) == 6


# ------------------------------------------------------------ 5-8 assignment
def test_05_uniform_allocation():
    avail = {k: {c: 225 for c in range(4)} for k in range(3)}
    res = A.solve("U", avail, 0.5, 2, 1, {k: 50 for k in range(3)})
    for k in range(3):
        assert res["assign"][k] == [0, 1, 2, 3]
        assert res["alloc"][k] == {0: 13, 1: 13, 2: 12, 3: 12}  # largest remainder, sorted ids


def test_06_random_concentration_feasible():
    K, Cn = 20, 6
    avail = {k: {c: 225 for c in range(Cn)} for k in range(K)}
    caps = {k: 50 for k in range(K)}
    r0 = A.solve("R", avail, 0.5, 2, 1, caps, seed=0, boundary=2)
    r0b = A.solve("R", avail, 0.5, 2, 1, caps, seed=0, boundary=2)
    r1 = A.solve("R", avail, 0.5, 2, 1, caps, seed=1, boundary=2)
    assert r0["assign"] == r0b["assign"] and r0["assign"] != r1["assign"]
    rep = r0["report"]
    assert rep["B"] == 3 and all(len(S) == 3 for S in r0["assign"].values())
    assert rep["redundancy_feasible"] and not rep["uncovered_classes"]
    assert set(rep["stewards_per_class"].values()) == {10}  # balance tier: 20*3/6 stewards per class
    assert all(sum(a.values()) == 50 for a in r0["alloc"].values())


def test_07_conflict_aware_exact_and_feasible():
    rng = np.random.default_rng(0)
    for _ in range(15):
        K, Cn = int(rng.integers(2, 5)), int(rng.integers(2, 6))
        avail = {k: {c: int(rng.choice([0, 3, 50])) for c in range(Cn)} for k in range(K)}
        un = {k: {c: float(rng.normal()) for c in range(Cn)} for k in range(K)}
        pr = {k: {(a, b): float(rng.normal()) for a, b in itertools.combinations(range(Cn), 2)} for k in range(K)}
        caps = {k: 50 for k in range(K)}
        ex = A.solve("O", avail, 0.5, 2, 1, caps, un, pr, solver="exact")
        bf = A.solve("O", avail, 0.5, 2, 1, caps, un, pr, solver="bruteforce")
        rnd = A.solve("R", avail, 0.5, 2, 1, caps, seed=3)
        heur = A.solve("O", avail, 0.5, 2, 1, caps, un, pr, solver="heuristic", compare_exact=True)
        assert ex["assign"] == bf["assign"] and ex["report"]["status"] == "OPTIMAL"
        assert ex["report"]["phase1_values"] == rnd["report"]["phase1_values"]  # Phase II never trades coverage
        assert heur["report"]["phase1_values"] == ex["report"]["phase1_values"]
        assert heur["report"]["status"].startswith("HEURISTIC") and heur["report"]["optimality_gap"] >= -1e-9
        for k, S in ex["assign"].items():
            assert all(avail[k][c] >= 1 for c in S)


def test_08_infeasible_redundancy_reported():
    res = A.solve("R", {0: {0: 9, 1: 9, 2: 9}, 1: {0: 9, 1: 0, 2: 0}}, 0.25, 2, 1, {0: 6, 1: 6})
    rep = res["report"]
    assert not rep["redundancy_feasible"] and rep["below_redundancy"]
    assert rep["phase1_values"]["coverage"] == 2  # max attainable: B=1 per client
    assert all(sum(a.values()) <= 6 for a in res["alloc"].values())


# ------------------------------------------------------- client helpers 9-14
def make_client(task=1, capacity=12, mask=False, freeze=False, kd=0.0, retained=(0, 1), current=(2, 3), n=16):
    c = object.__new__(clientFedDMSv2)
    c.id, c.device, c.model = 0, "cpu", tiny_model()
    c.args = types.SimpleNamespace(replay_real_synth_ratio="1:1", local_num_workers=0, global_rounds=2, dataset="CIFAR10")
    c.optimizer = torch.optim.Adam(c.model.parameters(), lr=1e-2)
    c.local_epochs, c.batch_size = 1, 8
    c.current_task = task
    c.classes_so_far = sorted(set(retained) | set(current) | ({0, 1} if task else set()))
    c.current_labels = list(current)
    c.memory = ExemplarMemory(capacity, 0, 0)
    if task and capacity and retained:
        X = torch.cat([rows(n, k)[0] for k in retained])
        Y = torch.cat([rows(n, k)[1] for k in retained])
        c.memory.offer(0, X, Y)
        c.memory.apply({k: capacity // len(retained) for k in retained})
    X = torch.cat([rows(n, k)[0] for k in current])
    Y = torch.cat([rows(n, k)[1] for k in current])
    c.train_data = Transform_dataset(X, Y, None)
    c.train_tf = c.test_tf = (lambda x: x)
    c.replay_source, c.replay_weight, c.kd_weight, c.kd_T = "real", 1.0, kd, 2.0
    c.mask_absent, c.freeze_absent, c.projection, c.gamma = mask, freeze, False, 1.0
    c.teacher = copy.deepcopy(c.model).eval() if kd else None
    c.teacher_on_memory, c.eval_fn, c.grad_diag_rounds, c.kd_classes = None, None, {0}, "historical"
    c.round_in_task, c.global_round, c.replay_seed, c.generator, c.nz = 0, 5, 123, None, 100
    c.train_time_cost = {"num_rounds": 0, "total_cost": 0.0}
    c.learning_rate_scheduler, c.last_replay_plan, c.log = None, [], {}
    return c


@pytest.fixture
def local_loader(monkeypatch):
    monkeypatch.setattr(clientbase.Client, "load_train_data",
                        lambda self, task, batch_size=None: DataLoader(self.train_data, batch_size=8))


def test_09_task0_behaviour(local_loader):
    c = make_client(task=0, current=(0, 1), retained=())
    c.train(task=0)
    assert c.last_replay_plan == [] and c.log["loss_terms_mean"]["replay_ce"] == 0.0
    assert c.historical() == [] and c.absent() == [] and c.log["local_retention"] is None


def test_10_empty_replay_buffer(local_loader):
    c = make_client(task=1, capacity=0, mask=True)
    loader = c.build_local_loader(c.train_data)
    assert len(loader.dataset) == len(c.train_data) and c.last_replay_plan == []
    assert c.absent() == [0, 1]  # nothing retained: both historical classes absent
    c.train(task=1)
    assert c.log["loss_terms_mean"]["replay_ce"] == 0.0


def test_11_replay_batch_composition():
    c = make_client(task=1, capacity=12, retained=(0, 1))
    loader = c.build_local_loader(c.train_data)
    ds = loader.dataset
    assert c.last_replay_plan == [(0, 16), (1, 16)]  # 1:1 with 32 current rows, balanced over retained
    items = [ds[i] for i in range(len(ds))]
    rep = [(x, y) for x, y, f in items if f == 1]
    assert len(rep) == 32 and sorted({int(y) for _, y in rep}) == [0, 1]
    mem_rows = {tuple(r.tolist()) for r in torch.cat(list(c.memory.x.values()))}
    assert all(tuple(x.tolist()) in mem_rows for x, _ in rep)  # replay comes only from the private memory


def test_12_replay_only_kd():
    torch.manual_seed(0)
    logits = torch.randn(6, C, requires_grad=True)
    y = torch.tensor([2, 3, 2, 0, 1, 0])
    is_rep = torch.tensor([False, False, False, True, True, True])
    teacher = torch.randn(3, C)
    t = loss_terms(logits, y, is_rep, teacher, kd_classes=[0, 1], temperature=2.0)
    t["kd"].backward()
    assert logits.grad[~is_rep].abs().max() == 0  # KD touches replay samples only
    assert logits.grad[is_rep][:, 2:].abs().max() == 0  # and only the historical class set
    s = torch.log_softmax(logits.detach()[is_rep][:, :2] / 2, 1)
    p = torch.softmax(teacher[:, :2] / 2, 1)
    assert torch.allclose(t["kd"].detach(), (p * (p.log() - s)).sum(1).mean() * 4)
    # separate means: replay CE does not depend on how many current rows the batch has
    t2 = loss_terms(logits.detach()[2:], y[2:], is_rep[2:])
    assert torch.allclose(t2["replay_ce"], loss_terms(logits.detach(), y, is_rep)["replay_ce"])


def test_13_absent_class_masking_gradients():
    logits = torch.randn(4, C, requires_grad=True)
    y = torch.tensor([2, 3, 0, 0])
    is_rep = torch.tensor([False, False, True, True])
    t = loss_terms(logits, y, is_rep, absent=[1])
    (t["new_ce"] + t["replay_ce"]).backward()
    assert logits.grad[:, 1].abs().max() == 0 and logits.grad[:, 0].abs().max() > 0
    with pytest.raises(AssertionError, match="masked as absent"):
        loss_terms(torch.randn(2, C), torch.tensor([1, 2]), torch.tensor([True, False]), absent=[1])


def test_14_strict_row_freezing_with_adam():
    model = tiny_model()
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    x, y = torch.randn(8, D_IN), torch.randint(0, C, (8,))
    for frozen_from in (0, 2):  # first step creates the Adam state / frozen after momentum built up
        model = tiny_model()
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        for step in range(5):
            rows_ = [1, 4] if step >= frozen_from else []
            w0 = model.head.weight.detach().clone()
            b0 = model.head.bias.detach().clone()
            st0 = {k: v.clone() for k, v in opt.state.get(model.head.weight, {}).items() if torch.is_tensor(v) and v.dim()}
            opt.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            with RowFreezer(model.head, opt, rows_):
                opt.step()
            if rows_:
                assert torch.equal(model.head.weight[rows_], w0[rows_]) and torch.equal(model.head.bias[rows_], b0[rows_])
                st = opt.state[model.head.weight]
                for k, v in st0.items():
                    assert torch.equal(st[k][rows_], v[rows_])
                if not st0:
                    assert st["exp_avg"][rows_].abs().max() == 0
                assert not torch.equal(model.head.weight[0], w0[0])


# --------------------------------------------------------- 15-18 aggregation
def _head(seed):
    torch.manual_seed(seed)
    return nn.Linear(3, 4)


def test_15_17_steward_gated_rows_and_bias():
    g, a, b = _head(0), _head(1), _head(2)
    prev_W, prev_b = g.weight.detach().clone(), g.bias.detach().clone()
    ups = [{"id": 0, "W": a.weight.detach(), "b": a.bias.detach(), "retained": {0: 30}, "current": {2: 10, 3: 10}},
           {"id": 1, "W": b.weight.detach(), "b": b.bias.detach(), "retained": {0: 10, 1: 20}, "current": {2: 30, 3: 10}}]
    log = steward_gated_head(g, prev_W, prev_b, ups, [0, 1], [2, 3])
    assert torch.allclose(g.weight[0], (30 * a.weight[0] + 10 * b.weight[0]) / 40)
    assert torch.allclose(g.bias[0], (30 * a.bias[0] + 10 * b.bias[0]) / 40)  # bias: same rule
    assert torch.allclose(g.weight[1], b.weight[1]) and torch.allclose(g.bias[1], b.bias[1])  # only steward
    assert torch.allclose(g.weight[2], (10 * a.weight[2] + 30 * b.weight[2]) / 40)  # current rows: n_{k,c}
    assert log[1]["clients"] == [1] and log[0]["eligible"] == 2


def test_16_no_steward_fallback():
    g, a = _head(0), _head(1)
    g.weight.data[1] += 5  # FedAvg result differs from the previous global row
    prev_W, prev_b = _head(0).weight.detach().clone(), _head(0).bias.detach().clone()
    log = steward_gated_head(g, prev_W, prev_b, [{"id": 0, "W": a.weight, "b": a.bias, "retained": {0: 5},
                                                   "current": {}}], [0, 1], [])
    assert torch.equal(g.weight[1], prev_W[1]) and torch.equal(g.bias[1], prev_b[1])
    assert log[1]["fallback"] == "previous global row"


def fake_server(models, aggregation="T1", nonfinite=()):
    s = object.__new__(FedDMSv2Server)
    s.args = types.SimpleNamespace(cpt=2, bn_buffer_policy="fedavg_buffers")
    s._class_order = np.arange(C)
    s.v2 = {"v2_aggregation": aggregation}
    s.global_model = tiny_model(9)
    s.clients = []
    for k, m in enumerate(models):
        cl = types.SimpleNamespace(id=k, model=m, train_data=list(range(10)), current_task=1,
                                   train_time_cost={"total_cost": 0.0, "num_rounds": 1},
                                   send_time_cost={"total_cost": 0.0, "num_rounds": 1},
                                   memory=types.SimpleNamespace(counts=lambda k=k: {0: 5} if k == 0 else {1: 5}),
                                   current_counts=lambda: {2: 5, 3: 5})
        s.clients.append(cl)
    for k in nonfinite:
        with torch.no_grad():
            models[k].head.weight[0, 0] = float("nan")
    s.selected_clients, s.client_drop_rate, s.current_num_join_clients = s.clients, 0.0, len(models)
    s.time_threthold = 1e9
    return s


def test_18_accepted_client_filtering():
    models = [tiny_model(1), tiny_model(2), tiny_model(3)]
    s = fake_server(models, nonfinite=(2,))
    serverbase.Server.receive_models(s)
    assert sorted(s.uploaded_ids) == [0, 1]  # order follows random.sample in receive_models
    FedDMSv2Server.aggregate_parameters(s)
    assert torch.isfinite(s.global_model.head.weight).all()
    assert torch.allclose(s.global_model.head.weight[0], models[0].head.weight[0])  # steward of 0 = client 0 only
    assert torch.allclose(s.global_model.head.weight[1], models[1].head.weight[1])
    assert s.steward_log[0]["clients"] == [0]
    t0 = fake_server([tiny_model(1), tiny_model(2)], aggregation="T0")
    serverbase.Server.receive_models(t0)
    FedDMSv2Server.aggregate_parameters(t0)
    assert torch.allclose(t0.global_model.head.weight[0], (tiny_model(1).head.weight[0] + tiny_model(2).head.weight[0]) / 2)
    assert t0.steward_log is None


# ---------------------------------------------------------- 19-22 projection
def _problem(seed, S=(0, 2), N=10):
    rng = np.random.default_rng(seed)
    W = torch.from_numpy(rng.normal(size=(5, 5)))
    y = torch.from_numpy(rng.choice(list(S), N))
    H = P.augment(torch.from_numpy(rng.normal(size=(N, 4))))
    return W, H, y, torch.full((N,), 0.5, dtype=torch.float64)


def test_19_restricted_subspace():
    import cvxpy as cp
    for seed in range(8):
        W, H, y, g = _problem(seed)
        res = P.solve_restricted(W, H, y, g, range(5), [0, 2])
        A_, b_, pairs, S = P.constraints(W.numpy(), H.numpy(), y.numpy(), g.numpy(), range(5), [0, 2])
        assert A_.shape[1] == 2 * 5 and S == [0, 2]
        x = cp.Variable(A_.shape[1])
        prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x)), [A_ @ x >= b_])
        prob.solve()
        if prob.status == "optimal":
            assert res["status"] == P.FEASIBLE and abs(res["cost"] - prob.value) < 1e-6 * max(1, prob.value)
            assert res["delta"][[1, 3, 4]].abs().max() == 0  # rows outside S untouched
            assert (P.margins(W + res["delta"], H, y, range(5)) >= 0.5 - 1e-7).all()
        else:
            assert res["status"] == P.INFEASIBLE_WITHIN_R
    # a violated constraint involving no assigned row cannot be repaired
    W = torch.zeros(3, 3, dtype=torch.float64)
    res = P.solve_restricted(W, P.augment(torch.ones(1, 2)), torch.tensor([0]), torch.tensor([1.0]), range(3), [2])
    assert res["status"] == P.INFEASIBLE_WITHIN_R and res["cost"] is None
    # conflicting constraints inside the subspace: LP infeasible, never a zero-cost success
    H = P.augment(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    res = P.solve_restricted(torch.zeros(2, 3, dtype=torch.float64), H, torch.tensor([0, 1]),
                             torch.tensor([1.0, 1.0]), range(2), [0, 1])
    assert res["status"] == P.INFEASIBLE_WITHIN_R


def test_20_primal_dual_consistency():
    for seed in range(8):
        W, H, y, g = _problem(seed + 20)
        res = P.solve_restricted(W, H, y, g, range(5), [0, 2])
        if res["status"] != P.FEASIBLE or not res["n_constraints"] or res["cost"] == 0:
            continue
        A_, b_, _, _ = P.constraints(W.numpy(), H.numpy(), y.numpy(), g.numpy(), range(5), [0, 2])
        d = np.concatenate([res["delta"][0].numpy(), res["delta"][2].numpy()])
        assert np.allclose(d, A_.T @ res["mu"], atol=1e-8)  # delta* = A^T mu*
        assert (res["mu"] >= -1e-12).all() and res["kkt"]["gap"] < 1e-8 and res["kkt"]["complementarity"] < 1e-8


def test_21_exact_kl_flip_barrier():
    for a, b in ((0.6, 0.3), (0.5, 0.45), (0.9, 0.05)):
        rest = 1 - a - b
        p = torch.tensor([a, b, rest], dtype=torch.float64)
        q = torch.tensor([(a + b) / 2, (a + b) / 2, rest], dtype=torch.float64)  # closest tie
        kl = float((p * (p / q).log()).sum())
        assert abs(kl - float(P.kl_barrier(a, b))) < 1e-12
    assert torch.isnan(P.kl_barrier(0.3, 0.6))  # no barrier for a misclassified reference
    rng = np.random.default_rng(0)
    for _ in range(300):
        zr = torch.from_numpy(rng.normal(size=(1, 4)) * 2)
        zn = zr + torch.from_numpy(rng.normal(size=(1, 4)) * 0.5)
        rep = P.kl_retention_report(zr, zn, torch.tensor([int(zr.argmax())]), range(4))
        assert rep["certified_but_wrong"] == 0


def test_22_local_certificate_does_not_survive_aggregation():
    W = torch.zeros(2, 3, dtype=torch.float64)
    hA, hB = P.augment(torch.tensor([[1.0, 0.0]])), P.augment(torch.tensor([[1.0, 1.0]]))
    gamma = torch.tensor([1.0], dtype=torch.float64)
    rA = P.solve_restricted(W, hA, torch.tensor([0]), gamma, range(2), [0])  # client A stewards class 0
    rB = P.solve_restricted(W, hB, torch.tensor([1]), gamma, range(2), [1])  # client B stewards class 1
    assert P.margins(W + rA["delta"], hA, torch.tensor([0]), range(2))[0] >= 1 - 1e-9
    assert P.margins(W + rB["delta"], hB, torch.tensor([1]), range(2))[0] >= 1 - 1e-9
    fedavg = W + (rA["delta"] + rB["delta"]) / 2  # T0: each row averaged with an uncorrected copy
    gated = W + rA["delta"] + rB["delta"]  # T1: each row from its own steward
    for agg in (fedavg, gated):
        mA = P.margins(agg, hA, torch.tensor([0]), range(2))[0]
        assert mA < 1 - 1e-6  # locally certified, globally violated
    assert P.margins(gated, hA, torch.tensor([0]), range(2))[0] < 0.5  # collateral via logit competition


# ----------------------------------------------------------------- 23-26
def test_23_checkpoint_restoration():
    mem = memory_with([0, 1])
    mem.apply({0: 6, 1: 6})
    mem.apply({0: 3, 1: 6})
    state = copy.deepcopy(mem.state_dict())
    back = ExemplarMemory.from_state(state)
    assert back.counts() == mem.counts() and torch.equal(back.x[0], mem.x[0]) and back.evicted == mem.evicted
    with pytest.raises(ResurrectionError):
        back.apply({0: 4, 1: 6})
    assert torch.equal(back.replay([(0, 5)], 1)[0], mem.replay([(0, 5)], 1)[0])


def test_24_evaluation_and_diagnostics_rng_isolation():
    model = tiny_model()
    model.train()
    data = [(torch.randn(20, D_IN), torch.randint(0, 4, (20,)))]
    params = [p.detach().clone() for p in model.parameters()]
    bufs = [b.detach().clone() for b in model.buffers()]
    x, y = torch.randn(8, D_IN), torch.tensor([2, 3, 2, 3, 0, 1, 0, 1])
    torch.manual_seed(7)
    state = torch.get_rng_state()
    D.eval_metrics(model, data, [0, 1, 2, 3], [0, 1], [2, 3], "cpu")
    rep = D.term_gradients(model, x, y, torch.arange(8) >= 4, copy.deepcopy(model), (), [0, 1], 2.0, 1.0, 1.0,
                           [0, 1], [2, 3])
    assert torch.equal(torch.get_rng_state(), state) and model.training
    assert all(torch.equal(a, b) for a, b in zip(params, model.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(bufs, model.buffers()))
    assert set(rep["blocks"]) == {"backbone", "head", "historical_rows", "current_rows"}
    zero = D.term_gradients(model, x[:4], y[:4], torch.zeros(4, dtype=torch.bool))
    assert zero["blocks"]["backbone"]["cos_new_ce_replay_ce"] is None  # undefined at ~0 norm


def test_25_wandb_and_structured_logging(monkeypatch):
    import feddms_v2_launch as V
    monkeypatch.setenv("WANDB_MODE", "offline")
    cfg = V.resolve("cifar10", "iid", V.run_key("V2-A21", 50, 0.5), 0, "exploratory", "RID")
    w = cfg["wandb"]
    assert w["name"] == "FedDMSv2_CIFAR10_IID_M50_A21_seed0" and w["group"] == "v2_memory_factorial"
    assert (w["entity"], w["project"], w["mode"]) == ("jackson2706", "FedDMS", "offline")
    assert V.resolve("cifar10", "iid", "E00", 0, "e", "R")["wandb"]["group"] == "v2_replay_gate"
    assert V.resolve("cifar10", "dir05", "V2-A00__M50", 0, "e", "R")["wandb"]["group"] == "v2_noniid"
    assert V.resolve("cifar10", "iid", "V2-A00__M20", 0, "e", "R")["wandb"]["group"] == "v2_memory_sensitivity"
    text = json.dumps(cfg).lower()
    assert "api_key" not in text and "netrc" not in text
    assert V.run_key("V2-B00", 50, 0.5) == "V2-A21__M50"  # alias: never a duplicate run
    rec = json.loads(json.dumps({"a": np.int64(3), "b": {1, 2}, "t": torch.tensor([1.0])}, default=_jsonable))
    assert rec == {"a": 3, "b": [1, 2], "t": [1.0]}


def test_26_configs_and_v1_compatibility():
    import feddms_launch as L
    import feddms_v2_launch as V
    for m in V.METHODS:
        key = V.run_key(m, 50, 0.5)
        cfg = V.resolve("cifar10", "iid", key, 0, "exploratory", "RID")
        V.validate_config(cfg)
        V.check_inherited(cfg, "cifar10", "iid", 0)
        assert cfg["algorithm"] == "FedDMSv2" and not cfg["v2_projection"] or m in ("V2-B01", "V2-B03")
    for m in ("V2-A00", "V2-A01", "V2-A10", "V2-A11", "V2-A20", "V2-A21"):
        cfg = V.resolve("cifar10", "iid", V.run_key(m, 50, 0.5), 0, "e", "R")
        assert not cfg["v2_projection"] and not cfg["v2_weight_align"] and cfg["v2_kd_weight"] == 1.0
        assert cfg["v2_mask_absent"] and cfg["v2_memory_budget"] == 50
    bad = types.SimpleNamespace(**dict(V.resolve("cifar10", "iid", "V2-A21__M50", 0, "e", "R"), v2_replay_source="synthetic"))
    with pytest.raises(ValueError):
        check_v2(bad)
    v1 = L.resolve("cifar10", "iid", "A01", 0, "exploratory", "RID")  # v1 path unchanged
    assert v1["algorithm"] == "GenReplay" and v1["note"] == "cifar10__iid__A01__s0"
    import inspect
    assert "resolver" in inspect.signature(L.launch).parameters


# ------------------------------------------------- integration (CPU, tiny)
def test_integration_client_step_and_memory_boundary(local_loader):
    c = make_client(task=1, retained=(0,), mask=True, freeze=True, kd=1.0)
    c.kd_classes = "historical"
    c.projection = True
    head_before = c.model.head.weight.detach().clone()
    c.train(task=1)
    log = c.log
    assert log["absent"] == [1] and log["frozen_rows"] == [1] and log["kd_classes"] == [0, 1]
    assert torch.equal(c.model.head.weight[1], head_before[1])  # frozen absent row
    assert log["update_norms"]["absent_rows"] == 0.0 and log["update_norms"]["historical_rows"] > 0
    assert log["projection"]["status"] in (P.FEASIBLE, P.INFEASIBLE_WITHIN_R, P.NUMERICALLY_INFEASIBLE, P.UNKNOWN)
    assert log["gradients"]["blocks"]["historical_rows"] is not None and log["local_retention"][0]["n"] == 12
    assert log["loss_terms_mean"]["kd"] > 0
    # server boundary: offer -> O summaries -> exact assignment -> irreversible apply
    clients = [make_client(task=1, retained=(0, 1)) for _ in range(3)]
    for k, cl in enumerate(clients):
        cl.id, cl.memory.client_id = k, k
    s = object.__new__(FedDMSv2Server)
    s.clients, s.num_tasks, s.global_rounds, s.tracker, s.offlog = clients, 5, 2, None, False
    s._class_order = np.array([0, 1, 2, 3, 4, 5])
    s.args = types.SimpleNamespace(cpt=2, seed=0, v2_summary_exemplars_per_class=3, v2_infeasible_cost=1e3,
                                   v2_solver="exact", v2_compare_exact=False)
    s.v2 = {"v2_assignment": "O", "v2_concentration": 0.5, "v2_redundancy": 2, "v2_m_min": 1, "v2_memory_budget": 12}
    s.global_model, s.assignment_log, s.summary_floats = clients[0].model, [], 0
    out = FedDMSv2Server.update_memory(s, 1)
    rec = s.assignment_log[-1]
    assert rec["report"]["status"] == "OPTIMAL" and rec["report"]["B"] == 2
    assert all(len(S) == 2 for S in rec["assign"].values()) and rec["conflict_summary"]["n_problems"] == 3 * (4 + 6)
    assert all(cl.memory.occupied() <= 12 for cl in clients)
    # 3 clients x B=2 = 6 slots < 4 classes x q=2: redundancy infeasible, reported; coverage still maximal
    assert out["redundancy_feasible"] is False and rec["report"]["phase1_values"]["coverage"] == 4
    assert s.summary_floats == 3 * (4 + 6)  # unary + pairwise scalars per client: the only uplink
    for k, cl in enumerate(clients):
        assert cl.memory.classes() == rec["assign"][k]


def test_integration_server_round_logging(local_loader, tmp_path, monkeypatch):
    clients = [make_client(task=1, retained=(0, 1), kd=1.0) for _ in range(2)]
    for k, cl in enumerate(clients):
        cl.id = k
    data = {t: (torch.randn(8, D_IN), torch.tensor([2 * t, 2 * t + 1] * 4)) for t in range(3)}
    records = []

    class FakeEval:
        def _task_data(self, t):
            return data[t]

        def evaluate(self, model, phase, task, gr):
            records.append(phase)
            return {"acc": [0.5] * 3, "seen_avg": 0.5}

    s = object.__new__(FedDMSv2Server)
    s.clients, s.global_eval, s.tracker, s.offlog = clients, FakeEval(), None, True
    s.save_folder, s.device, s.local_eval_per_class = str(tmp_path), "cpu", 2
    s.global_model = copy.deepcopy(clients[0].model)
    s.uploaded_ids, s.steward_log, s._class_order = [0, 1], None, np.arange(C)
    s.args = types.SimpleNamespace(cpt=2)
    s.num_clients, s.assignment_log, s.summary_floats, s.global_generator = 2, [], 0, None
    s.v2 = {"v2_kd_weight": 1.0}
    for cl in clients:
        cl.eval_fn = s._local_eval
        cl.train(task=1)
    FedDMSv2Server._global_eval(s, "round", 1, 7)
    rec = json.loads(open(tmp_path / "v2_global_eval.jsonl").read().splitlines()[-1])
    assert rec["scope"] == "global" and set(rec["clients"]["per_client"]) == {"0", "1"}
    assert rec["clients"]["per_client"]["0"]["global_retention"]["0"]["n"] == 6
    m = FedDMSv2Server._round_metrics(rec["clients"] | {"per_client": {int(k): v for k, v in rec["clients"]["per_client"].items()}})
    assert 0 <= m["v2_retention/global_post_aggregation"] <= 1 and "v2_retention/aggregation_damage" in m
    loc = [json.loads(l) for l in open(tmp_path / "v2_local_eval.jsonl")]
    assert {r["tag"] for r in loc} == {"local_after_epoch1", "local_pre_upload"} and loc[0]["scope"] == "local"
    from flcore.common import diagnostics as common_diag
    s.args.data_dir = "unused"
    monkeypatch.setattr(common_diag, "load_rows", lambda d, classes, rows: (torch.randn(4 * len(classes), D_IN),
                                                                           torch.tensor(classes).repeat(4)))
    FedDMSv2Server._global_eval(s, "post", 1, 9)
    cal = json.loads(open(tmp_path / "v2_global_eval.jsonl").read().splitlines()[-1])
    assert cal["phase"] == "post" and cal["calibration"]["n"] == 16 and "clients" not in cal
    summ = FedDMSv2Server._summary_extra(s)
    assert summ["historical_exemplar_bytes_as_stored"] == 2 * 12 * D_IN * 4 and summ["historical_teacher_bytes"] > 0
    assert records == ["round", "post"]
