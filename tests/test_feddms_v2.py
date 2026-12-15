"""FedDMS v2 strict: the 78 mandatory CPU tests of spec §21 (numbered test_NN_*). Small artificial tensors only; no
GPU, no training run, no dataset files (a temporary train_assign.npy is written where needed).
Tolerances: fp64 references 1e-10 relative unless stated; fp32 model paths 1e-5.
Run: python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2.py"""

import copy
import itertools
import math
import os
import random
import subprocess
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
from flcore.feddms_v2 import geometry as G  # noqa: E402
from flcore.feddms_v2 import projection as P  # noqa: E402
from flcore.feddms_v2 import reconstruction as RC  # noqa: E402
from flcore.feddms_v2.aggregation import aggregate_rows  # noqa: E402
from flcore.feddms_v2.losses import RowFreezer, combine, loss_terms, masked_ce  # noqa: E402
from flcore.feddms_v2.memory import ExemplarMemory, ResurrectionError  # noqa: E402
from flcore.servers import serverbase  # noqa: E402
from flcore.servers.server_feddms_v2 import NUMERIC, SWITCHES, FedDMSv2Server, check_v2  # noqa: E402
from flcore.trainmodel.models import BaseHeadSplit  # noqa: E402
from utils.data_utils import Transform_dataset  # noqa: E402

C, D_IN, D_FEAT = 6, 12, 8
REL = 1e-10


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return BaseHeadSplit(nn.Sequential(nn.Flatten(), nn.Linear(D_IN, D_FEAT), nn.BatchNorm1d(D_FEAT), nn.ReLU()),
                         nn.Linear(D_FEAT, C))


def rows(n, c, seed=0):
    g = torch.Generator().manual_seed(seed * 100 + c)
    return torch.rand(n, D_IN, generator=g) + c, torch.full((n,), c)


def offered(classes, n=10, capacity=12, seed=0, client=0, task=0):
    mem = ExemplarMemory(capacity, client, seed)
    X = torch.cat([rows(n, c)[0] for c in classes])
    Y = torch.cat([rows(n, c)[1] for c in classes])
    R = np.concatenate([np.arange(n) * 3 + 1 for _ in classes])  # global row ids (distinct within a class)
    mem.offer(task, X, Y, R)
    return mem


def close(a, b, rel=REL):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).abs().max()) <= rel * max(1.0, float(b.abs().max()))


def rand_instance(rng, K, Cn, M=6, nmax=4):
    avail = {k: {c: int(rng.integers(0, nmax + 1)) for c in range(Cn)} for k in range(K)}
    U = {k: {c: float(rng.random()) for c in range(Cn)} for k in range(K)}
    I = {k: {(a, b): float(rng.random()) for a in range(Cn) for b in range(a + 1, Cn)} for k in range(K)}
    return avail, U, I, {k: M for k in range(K)}


# ================================================================== memory 1-12
def test_01_capacity_never_exceeded():
    mem = offered([0, 1], capacity=12)
    with pytest.raises(AssertionError, match="exceeds capacity"):
        mem.apply({0: 7, 1: 6}, 0)
    assert mem.pool is not None and mem.occupied() == 0  # nothing mutated by the failed apply
    mem.apply({0: 6, 1: 6}, 0)
    assert mem.occupied() == 12
    res = A.solve("uniform", {0: {0: 225, 1: 225, 2: 3}}, [0, 1, 2], {0: 50})
    assert sum(res["alloc"][0].values()) <= 50 and res["alloc"][0][2] == 3


def test_02_assignment_and_counts_agree():
    avail = {k: {c: 20 for c in range(4)} for k in range(5)}
    res = A.solve("random", avail, range(4), {k: 10 for k in range(5)}, seed=3)
    for k, S in res["assign"].items():
        assert sorted(res["alloc"][k]) == S and all(m >= 1 for m in res["alloc"][k].values())
    bad = copy.deepcopy(res["alloc"])
    bad[0][res["assign"][0][0]] = 0
    with pytest.raises(A.AssignmentError):
        A.verify(res["assign"], bad, avail, list(range(4)), {k: 10 for k in range(5)}, res["report"]["caps"], 1, 2, {})


def test_03_unassigned_classes_hold_zero():
    mem = offered([0, 1, 2], capacity=12)
    mem.apply({0: 6, 2: 6}, 0)
    assert mem.counts() == {0: 6, 2: 6} and 1 not in mem.x


def test_04_retained_samples_have_provenance(tmp_path):
    mem = offered([0, 1])
    mem.apply({0: 5, 1: 5}, 0)
    offered_rows = set((np.arange(10) * 3 + 1).tolist())
    for e in mem.manifest_records():
        assert e["row"] in offered_rows and e["acquired"] == 0
    assert mem.verify()
    # client side: global row ids come from train_assign and are checked against the loaded shard
    assign = np.array([[0, 1, 0, 1, 0], [1, 1, 0, 0, 0]])  # class -> owning shard per training row
    np.save(tmp_path / "ta.npy", assign)
    c = make_client(task=0, current=(0, 1), retained=(), n=None)
    c.partition_path, c.args.num_clients, c.id = str(tmp_path / "ta.npy"), 2, 0
    c.train_data = Transform_dataset(torch.rand(6, D_IN), torch.tensor([0, 0, 0, 1, 1, 1]), None)
    assert c.row_ids().tolist() == [0, 2, 4, 2, 3, 4]
    c.train_data = Transform_dataset(torch.rand(5, D_IN), torch.tensor([0, 0, 0, 1, 1]), None)
    with pytest.raises(AssertionError, match="do not match"):
        c.row_ids()


def test_05_evicted_samples_cannot_reappear():
    mem = offered([0, 1])
    mem.apply({0: 6, 1: 6}, 0)
    kept = mem.rid[0].tolist()
    mem.apply({0: 2, 1: 6}, 1)
    assert mem.rid[0].tolist() == kept[:2]
    assert sum(e["evicted_at"] == 1 for e in mem.manifest_records()) == 4
    with pytest.raises(ResurrectionError):
        mem.apply({0: 5, 1: 6}, 2)
    mem.apply({1: 6}, 2)
    assert mem.availability().get(0, 0) == 0
    res = A.solve("random", {0: mem.availability(), 1: {0: 10, 1: 10}}, [0, 1], {0: 12, 1: 12}, q=1)
    assert 0 not in res["assign"][0]  # no longer eligible


def test_06_future_task_data_cannot_enter_memory(monkeypatch):
    c = make_client(task=1)
    monkeypatch.setattr(clientbase.Client, "load_train_data", lambda self, task, batch_size=None: "loaded")
    for other in (0, 2):
        with pytest.raises(ResurrectionError):
            c.load_train_data(task=other)
    assert c.load_train_data(task=1) == "loaded"
    mem = offered([0], task=3)
    with pytest.raises(AssertionError, match="pool of task 3"):
        mem.apply({0: 2}, 2)


def test_07_coverage_and_redundancy():
    assign = {0: [0, 1], 1: [1], 2: [1, 2]}
    zeta, Dd, s = A.deficits(assign, [0, 1, 2, 3], 2, {})
    assert s == {0: 1, 1: 3, 2: 1, 3: 0} and zeta == 1 and Dd == 1 + 0 + 1 + 2
    assert A.deficits(assign, [0, 3], 2, {3: 5.0})[:2] == (5.0, 1 + 10.0)


def test_08_infeasible_assignments_detected():
    with pytest.raises(A.AssignmentError):
        A.solve("uniform", {0: {0: 5, 1: 5}}, [0, 1], {0: 1})
    with pytest.raises(A.AssignmentError):
        A.fill([0, 1, 2], {0: 9, 1: 9, 2: 9}, 2, 1)
    res = A.solve("random", {0: {0: 5}, 1: {0: 5}}, [0, 1], {0: 5, 1: 5})
    assert res["report"]["uncovered_classes"] == [1] and res["report"]["uncoverable_classes"] == [1]
    assert res["report"]["zeta"] == 1.0


def test_09_random_assignment_reproducible():
    avail = {k: {c: 30 for c in range(6)} for k in range(10)}
    M = {k: 20 for k in range(10)}
    a = A.solve("random", avail, range(6), M, seed=0, boundary=2)["assign"]
    assert a == A.solve("random", avail, range(6), M, seed=0, boundary=2)["assign"]
    assert a != A.solve("random", avail, range(6), M, seed=1, boundary=2)["assign"]


def _brute(avail, classes, M, q, m_min, caps, U, pen):
    """Independent lexicographic reference: min zeta, then min D, then max J over ALL assignments."""
    ks = sorted(avail)
    opts = [[S for r in range(caps[k] + 1) for S in itertools.combinations(sorted(c for c, n in avail[k].items()
                                                                                    if n >= m_min), r)] for k in ks]
    best = None
    for combo in itertools.product(*opts):
        assign = {k: list(S) for k, S in zip(ks, combo)}
        if any(M[k] < m_min * len(S) for k, S in assign.items()):
            continue
        z, Dd, _ = A.deficits(assign, classes, q, {})
        J = sum(A.client_value(k, S, avail, M, m_min, U, pen) for k, S in assign.items())
        key = (-z, -Dd, J)
        if best is None or key > best[0]:
            best = (key, assign)
    return best


def test_10_exact_solver_matches_enumeration():
    rng = np.random.default_rng(0)
    for trial in range(25):
        avail, U, I, M = rand_instance(rng, K=3, Cn=3)
        pen = A.pairwise_penalty(I, 0.7)
        res = A.solve("conflict", avail, range(3), M, q=2, U=U, penalty=pen, solver="exact", fraction=0.67)
        caps = res["report"]["caps"]
        key, ref = _brute(avail, list(range(3)), M, 2, 1, caps, U, pen)
        assert (res["report"]["zeta"], res["report"]["D"]) == (-key[0], -key[1]), trial
        assert res["report"]["objective_J"] == pytest.approx(key[2], abs=1e-12), trial


def test_11_heuristic_moves_preserve_feasibility():
    rng = np.random.default_rng(1)
    gaps = []
    for trial in range(25):
        avail, U, I, M = rand_instance(rng, K=4, Cn=4)
        pen = A.pairwise_penalty(I, 0.5)
        res = A.solve("conflict", avail, range(4), M, U=U, penalty=pen, solver="heuristic", seed=trial)
        rp = res["report"]  # solve() already re-verified; check pinning against the exact Phase-I optimum
        assert (rp["zeta"], rp["D"]) == (rp["phase1_optimum"]["zeta"], rp["phase1_optimum"]["D"])
        ex = A.solve("conflict", avail, range(4), M, U=U, penalty=pen, solver="exact")
        gaps.append(ex["report"]["objective_J"] - rp["objective_J"])
    assert min(gaps) >= -1e-12  # a heuristic never beats the exact optimum


def test_12_coverage_first_cannot_trade_coverage_for_utility():
    avail = {0: {0: 5, 1: 5}, 1: {0: 5, 1: 5}}
    U = {0: {0: 100.0, 1: -100.0}, 1: {0: 100.0, 1: -100.0}}  # utility wants nobody to hold class 1
    for solver in ("exact", "heuristic"):
        res = A.solve("conflict", avail, [0, 1], {0: 5, 1: 5}, q=1, fraction=0.5, U=U, solver=solver)
        assert res["report"]["uncovered_classes"] == [] and res["report"]["zeta"] == 0.0
    # Codex R1 #5 trap: the two-client exchange reaches the better matching
    U = {0: {0: 0.0, 1: 1.0}, 1: {0: 1.0, 1: 0.0}}
    res = A.solve("conflict", avail, [0, 1], {0: 5, 1: 5}, q=1, fraction=0.5, U=U)
    assert res["assign"] == {0: [1], 1: [0]}


# ========================================================== gradient geometry 13-20
def _geo_data(seed=0, n=30, d=5, Cc=4):
    g = torch.Generator().manual_seed(seed)
    Hb = torch.cat([torch.randn(n, d, generator=g, dtype=torch.float64), torch.ones(n, 1, dtype=torch.float64)], 1)
    y = torch.randint(0, Cc, (n,), generator=g)
    Wb = torch.randn(Cc + 2, d + 1, generator=g, dtype=torch.float64)
    return Hb, y, Wb, list(range(Cc))


def test_13_analytic_ce_gradient_matches_autograd():
    Hb, y, Wb, seen = _geo_data()
    W = Wb.clone().requires_grad_(True)
    loss = nn.functional.cross_entropy(Hb @ W[seen].T, y)
    loss.backward()
    assert close(G.ce_grad(Hb, y, Wb, seen), W.grad[seen])
    assert close(G.ce_loss(Hb, y, Wb, seen), loss.detach())


def test_14_cosine_similarity():
    a, b = torch.tensor([1.0, 2.0, 2.0]), torch.tensor([2.0, 0.0, 1.0])
    assert G.cosine(a, b) == pytest.approx(4 / (3 * math.sqrt(5)), rel=1e-12)
    assert G.cosine(a, -a) == pytest.approx(-1.0)


def test_15_zero_gradient_cases_explicit():
    assert G.cosine(torch.zeros(3), torch.ones(3)) is None
    grads = {0: (torch.zeros(2, 3, dtype=torch.float64), 4), 1: (torch.ones(2, 3, dtype=torch.float64), 4),
             2: (-torch.ones(2, 3, dtype=torch.float64), 4)}
    I, s, undefined = G.interference(grads)
    assert undefined == [(0, 1), (0, 2)] and s[(0, 1)] is None and I[(0, 1)] == 0.0
    assert I[(1, 2)] == pytest.approx(1.0)


def test_16_gram_symmetric_psd():
    Hb, y, Wb, seen = _geo_data(seed=2, n=60)
    grads = G.class_gradients(Hb, y, Wb, seen)
    H = G.gram(grads, sorted(grads))
    assert torch.equal(H, H.T) and float(torch.linalg.eigvalsh(H).min()) >= -1e-12 * float(H.abs().max())


def test_17_leave_one_client_out_reference():
    rng = torch.Generator().manual_seed(4)
    cg = {k: {c: (torch.randn(3, 2, generator=rng, dtype=torch.float64), n) for c, n in zip((0, 1), (k + 1, 2 * k + 1))}
          for k in range(3)}
    U, missing = G.loo_alignment(cg)
    for k in range(3):
        others = [j for j in range(3) if j != k]
        ref = sum(sum(cg[j][c][1] * cg[j][c][0] for j in others) / sum(cg[j][c][1] for j in others)
                  for c in (0, 1)) / 2
        for c in (0, 1):
            assert U[k][c] == pytest.approx(G.cosine(ref, cg[k][c][0]), rel=1e-12)
        assert missing[k] == []


def test_18_missing_reference_classes_documented():
    g = lambda v: torch.full((2, 2), float(v), dtype=torch.float64)  # noqa: E731
    U, missing = G.loo_alignment({0: {0: (g(1), 3), 1: (g(2), 3)}, 1: {0: (g(-1), 2)}})
    assert missing[0] == [1] and missing[1] == []  # class 1 only at client 0
    assert U[0][1] == pytest.approx(G.cosine(g(-1), g(2)))  # reference over the remaining class only
    U, missing = G.loo_alignment({0: {0: (g(1), 3)}})
    assert U[0][0] is None and missing[0] == [0]


def _summary_client():
    c = make_client(task=1)
    c.memory.offer(1, *torch_rows((2, 3)), np.arange(32))
    return c


def torch_rows(classes, n=16):
    return torch.cat([rows(n, k)[0] for k in classes]), torch.cat([rows(n, k)[1] for k in classes])


def test_19_summaries_do_not_mutate_model():
    c = _summary_client()
    model = c.model
    model.train()
    state = copy.deepcopy(model.state_dict())
    out = c.geometry_summary(model, [0, 1, 2, 3], with_grads=True)
    assert model.training and all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert set(out["Q"]) == {0, 1, 2, 3} and out["gram"].shape == (4, 4)


def test_20_summaries_preserve_rng():
    c = _summary_client()
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    ref = (random.random(), np.random.rand(), torch.rand(1))
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    c.geometry_summary(c.model, [0, 1, 2, 3])
    c.reconstruction_term(c.model)
    assert (random.random(), np.random.rand(), torch.rand(1)) == ref
