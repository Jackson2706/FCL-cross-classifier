"""FedDMS v2 strict: the 78 mandatory CPU tests of spec §21 (numbered test_NN_*). Small artificial tensors only; no
GPU, no training run, no dataset files (a temporary train_assign.npy is written where needed).
Tolerances: fp64 references 1e-10 relative unless stated; fp32 model paths 1e-5.
Run: python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2.py"""

import copy
import itertools
import math
import os
import random
import re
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
    a, b = (torch.as_tensor(v, dtype=torch.float64) if not torch.is_tensor(v) else v.double() for v in (a, b))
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
    c = make_client(task=0, current=(0, 1), retained=(), n=None)
    c.train_assign, c.args.num_clients, c.id = assign, 2, 0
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
    evicted = [e["row"] for e in mem.manifest_records() if e["class"] == 0 and e["evicted_at"] is not None]
    X0, Y0 = rows(10, 0)
    mem.offer(3, X0, Y0, np.arange(10) * 3 + 1)  # the same global rows offered again (a buggy caller)
    picked = (np.arange(10) * 3 + 1)[mem._order(3, 0, 10)[:10]]
    assert set(evicted) & set(picked.tolist())
    with pytest.raises(ResurrectionError, match="cannot be re-admitted"):
        mem.check({0: 10, 1: 2}, 3)  # Codex R3 #4: provenance is never overwritten
    assert mem.counts() == {1: 6}  # check() mutates nothing
    res = A.solve("random", {0: mem.availability(), 1: {0: 10, 1: 10}}, [0, 1], {0: 12, 1: 12}, q=1)
    assert 0 not in res["assign"][0]  # no longer eligible


def test_06_future_task_data_cannot_enter_memory(monkeypatch):
    c = make_client(task=1)
    monkeypatch.setattr(clientbase.Client, "load_train_data", lambda self, task, batch_size=None: "loaded")
    for other in (0, 2):
        with pytest.raises(ResurrectionError):
            c.load_train_data(task=other)
    assert c.load_train_data(task=1) == "loaded"
    with pytest.raises(ResurrectionError, match="staging task 0"):
        c.stage_candidates(0)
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
    out = c.geometry_summary(model, [0, 1, 2, 3], with_grads=True, dual=True)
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


# ============================================================ client fixture
def make_client(task=1, capacity=12, mask="active", freeze=False, kd=0.0, retained=(0, 1), current=(2, 3), n=16):
    n = n or 16
    c = object.__new__(clientFedDMSv2)
    c.id, c.device, c.model = 0, "cpu", tiny_model()
    c.args = types.SimpleNamespace(local_num_workers=0, global_rounds=2, dataset="CIFAR10", num_clients=1)
    c.optimizer = torch.optim.Adam(c.model.parameters(), lr=1e-2)
    c.local_epochs, c.batch_size = 1, 8
    c.current_task = task
    c.old_classes = sorted(retained) if task else []
    c.seen_classes = sorted(set(c.old_classes) | set(current))
    c.classes_so_far, c.current_labels = list(c.seen_classes), list(current)
    c.memory = ExemplarMemory(capacity, 0, 0)
    if task and capacity and retained:
        X, Y = torch_rows(retained, n)
        c.memory.offer(task - 1, X, Y, np.arange(len(Y)))
        c.memory.apply({k: capacity // len(retained) for k in retained}, task - 1)
    c.train_data = Transform_dataset(*torch_rows(current, n), None)
    c.train_tf = c.test_tf = (lambda x: x)
    c.replay_source, c.loss_mask, c.kd_weight, c.kd_T, c.freeze_inactive = "real", mask, kd, 2.0, freeze
    c.teacher = copy.deepcopy(c.model).eval() if kd else None
    if c.teacher is not None:
        for p in c.teacher.parameters():
            p.requires_grad_(False)
    c.round_in_task, c.global_round, c.replay_seed, c.generator, c.nz = 0, 5, 123, None, 100
    c.syn_cursor = 0
    c.train_time_cost = {"num_rounds": 0, "total_cost": 0.0}
    c.learning_rate_scheduler, c.log, c.train_assign, c.assigned = None, {}, None, set()
    return c


@pytest.fixture
def local_loader(monkeypatch):
    monkeypatch.setattr(clientbase.Client, "load_train_data",
                        lambda self, task, batch_size=None: DataLoader(self.train_data, batch_size=8))


# ============================================================== local learning 21-31
def test_21_masked_ce_matches_logsumexp():
    z, y = torch.randn(7, C, dtype=torch.float64), torch.tensor([0, 2, 2, 0, 3, 3, 0])
    A_ = [0, 2, 3]
    manual = (torch.logsumexp(z[:, A_], 1) - z[torch.arange(7), y]).mean()
    assert close(masked_ce(z.float(), y, A_), manual, 1e-6)


def test_22_label_remapping():
    z, y, A_ = torch.randn(5, C), torch.tensor([4, 1, 4, 1, 1]), [1, 4]
    remap = torch.tensor([A_.index(int(v)) for v in y])
    assert close(masked_ce(z, y, A_), nn.functional.cross_entropy(z[:, A_], remap), 1e-6)
    with pytest.raises(ValueError, match="outside"):
        masked_ce(z, torch.tensor([0, 1, 1, 1, 1]), A_)


def test_23_inactive_logits_zero_direct_gradient():
    z = torch.randn(6, C, requires_grad=True)
    masked_ce(z, torch.tensor([0, 2, 0, 2, 2, 0]), [0, 2]).backward()
    assert torch.all(z.grad[:, [1, 3, 4, 5]] == 0) and z.grad[:, [0, 2]].abs().sum() > 0


def test_24_full_class_ce_matches_original():
    z, y = torch.randn(9, C), torch.randint(0, C, (9,))
    assert close(masked_ce(z, y, None), nn.CrossEntropyLoss()(z, y), 1e-6)


def test_25_separate_means():
    z, y = torch.randn(6, C), torch.tensor([2, 3, 2, 0, 1, 0])
    rep = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.bool)
    t = loss_terms(z, y, rep, None)
    z2, y2, rep2 = torch.cat([z, z[3:]]), torch.cat([y, y[3:]]), torch.cat([rep, rep[3:]])
    t2 = loss_terms(z2, y2, rep2, None)  # doubling the replay part must not change any term's weight
    assert close(t["replay_ce"], t2["replay_ce"], 1e-6) and close(t["new_ce"], t2["new_ce"], 1e-6)
    assert close(combine(t, 1.0, 0.0), t["new_ce"] + t["replay_ce"], 1e-6)
    t3 = loss_terms(z[:3], y[:3], rep[:3], None)
    assert float(t3["replay_ce"]) == 0.0  # empty part omitted, not divided by zero


def test_26_replay_counts_match_exposure(local_loader):
    c = make_client(task=1)
    c.train(task=1)
    assert c.log["processed_replay"] == c.log["processed_new"] == 32
    assert c.log["replay_draws"] == 32 and c.log["replay_repeats"] == 32 - 12  # 12 exemplars, 32 draws
    assert c.log["support"] == [0, 1, 2, 3]
    # synthetic gate: the per-batch remainder rotates, so every old class is replayed (Codex R3 #5)
    c.replay_source, c.generator = "synthetic", object()
    c.old_classes = list(range(8))
    c.current_labels = [8, 9]
    got = {}
    import flcore.clients.client_feddms_v2 as CM
    orig = CM.synthesize
    CM.synthesize = lambda gen, plan, nz, dev, seed: (torch.zeros(sum(n for _, n in plan), 1),
                                                     torch.tensor([cl for cl, n in plan for _ in range(n)]))
    try:
        for rnd in range(4):  # the cursor persists across rounds (Codex R4 #3): 4 rounds x 2 batches of 3
            for step in range(2):
                for v in c._replay_batch(3, step)[1].tolist():
                    got[v] = got.get(v, 0) + 1
    finally:
        CM.synthesize = orig
    assert got == {k: 3 for k in range(8)}  # 24 items over 8 old classes -> exactly 3 each


def test_26b_empty_and_singleton_shards(local_loader, monkeypatch):
    # Codex R3 #1: an empty shard (Dir 0.1) neither crashes nor counts as an update; a singleton batch still trains
    # once replay makes the combined batch valid.
    c = make_client(task=1, current=(2,))
    c.train_data = Transform_dataset(torch.zeros(0, D_IN), torch.zeros(0, dtype=torch.long), None)
    # the shared base loader now accepts empty shards itself (test_d32b on the real reader); mirror its rule here
    monkeypatch.setattr(clientbase.Client, "load_train_data", lambda self, task, batch_size=None: DataLoader(
        self.train_data, batch_size=8, shuffle=len(self.train_data) > 0, drop_last=True))
    assert list(c.load_train_data(task=1)) == []  # the inherited train_metrics pass iterates nothing
    c.train(task=1)
    assert c.log["steps"] == 0 and c.log["processed_new"] == 0
    # a one-row shard takes no step whatever the replay source, so paired gate cells stay matched (Codex R4 #1)
    monkeypatch.setattr(clientbase.Client, "load_train_data",
                        lambda self, task, batch_size=None: DataLoader(self.train_data, batch_size=8))
    for source in ("real", "none"):
        c = make_client(task=1, current=(2,))
        c.replay_source = source
        c.train_data = Transform_dataset(*rows(1, 2), None)
        c.train(task=1)
        assert c.log["steps"] == 0 and c.log["processed_new"] == 0 and c.log["processed_replay"] == 0


def test_27_task_zero_no_replay_or_kd(local_loader):
    c = make_client(task=0, current=(0, 1), retained=(), kd=1.0)
    c.train(task=0)
    assert c.log["processed_replay"] == 0 and c.log["loss_terms_mean"]["replay_ce"] == 0.0
    assert c.log["loss_terms_mean"]["kd"] == 0.0 and not c.log["kd"]


def test_28_frozen_teacher_no_gradient(local_loader):
    c = make_client(task=1, kd=1.0, retained=(0, 1))
    before = copy.deepcopy(c.teacher.state_dict())
    c.train(task=1)
    assert c.log["kd"] and c.log["loss_terms_mean"]["kd"] > 0
    assert all(p.grad is None and not p.requires_grad for p in c.teacher.parameters())
    assert all(torch.equal(before[k], v) for k, v in c.teacher.state_dict().items())


def test_29_kd_kl_direction():
    s, t = torch.randn(4, C), torch.randn(4, C)
    rep = torch.ones(4, dtype=torch.bool)
    y = torch.zeros(4, dtype=torch.long)
    kd = loss_terms(s, y, rep, None, t, [0, 1, 2], 1.0)["kd"]
    p, q = torch.softmax(t[:, :3], 1), torch.softmax(s[:, :3], 1)
    assert close(kd, (p * (p.log() - q.log())).sum(1).mean(), 1e-5)  # KL(teacher || student)
    assert not close(kd, (q * (q.log() - p.log())).sum(1).mean(), 1e-5)


def test_30_kd_temperature_squared():
    s, t = torch.randn(4, C), torch.randn(4, C)
    rep, y = torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.long)
    T = 3.0
    kd = loss_terms(s, y, rep, None, t, [0, 1, 2, 3], T)["kd"]
    p, q = torch.softmax(t[:, :4] / T, 1), torch.softmax(s[:, :4] / T, 1)
    assert close(kd, T * T * (p * (p.log() - q.log())).sum(1).mean(), 1e-5)


def test_31_strict_row_freezing_handles_optimizer_state(local_loader):
    c = make_client(task=1, freeze=True, retained=(0,))
    head = c.model.head
    W0, b0 = head.weight.detach().clone(), head.bias.detach().clone()
    c.train(task=1)
    frozen = c.log["frozen_rows"]
    assert frozen == [1, 4, 5]  # complement of A_k = {0} u {2, 3}
    assert torch.equal(head.weight[frozen], W0[frozen]) and torch.equal(head.bias[frozen], b0[frozen])
    st = c.optimizer.state[head.weight]
    assert torch.all(st["exp_avg"][frozen] == 0) and torch.all(st["exp_avg_sq"][frozen] == 0)
    assert not torch.equal(head.weight[[0, 2, 3]], W0[[0, 2, 3]])
    c = make_client(task=1, freeze=True, retained=(0,), mask="seen")  # Codex R3 #9: complement of A_k, not support
    c.seen_classes = [0, 1, 2, 3]  # class 1 is seen but neither retained nor current here
    c.train(task=1)
    assert c.log["support"] == [0, 1, 2, 3] and c.log["frozen_rows"] == [1, 4, 5]


# ================================================================== aggregation 32-42
def _uploads():
    ups = []
    for k, (m, assigned, n_new) in enumerate([({0: 4, 1: 2}, {0, 1}, {2: 10, 3: 5}),
                                              ({0: 1}, {0}, {2: 30}),
                                              ({1: 6}, {1}, {3: 15})]):
        W = torch.arange(C, dtype=torch.float32)[:, None].repeat(1, D_FEAT) * 10 + k  # row c encodes (c, k)
        ups.append({"id": k, "W": W, "b": torch.arange(C, dtype=torch.float32) * 10 + k, "m": m, "assigned": assigned,
                    "n_new": n_new})
    return ups


def _head(val=-1.0):
    h = nn.Linear(D_FEAT, C)
    with torch.no_grad():
        h.weight.fill_(val), h.bias.fill_(val)
    return h


def test_32_classifier_row_mapping():
    h = _head()
    aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), _uploads(), [0, 1], [2, 3], "steward")
    for c in range(4):
        assert torch.all(h.weight[c] // 10 == c)  # row c only ever receives rows c of the uploads


def test_33_historical_rows_use_only_accepted_stewards():
    h = _head()
    ups = _uploads()
    log = aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), ups[:2], [0, 1], [2, 3], "steward")
    assert log[0]["clients"] == [0, 1] and log[1]["clients"] == [0]  # client 2 (a class-1 steward) not accepted
    ups[0]["assigned"] = {0}  # retains class 1 but is not its steward -> excluded
    log = aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), ups, [0, 1], [2, 3], "steward")
    assert log[1]["clients"] == [2]


def test_34_historical_weights_sum_to_one():
    h = _head()
    aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), _uploads(), [0, 1], [2, 3], "steward")
    assert close(h.weight[0], torch.full((D_FEAT,), (4 * 0 + 1 * 1) / 5.0), 1e-6)  # beta = (4, 1)/5 on k = (0, 1)
    assert close(h.weight[1], torch.full((D_FEAT,), 10 + (2 * 0 + 6 * 2) / 8.0), 1e-6)


def test_35_bias_matches_weight_aggregation():
    h = _head()
    aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), _uploads(), [0, 1], [2, 3], "steward")
    for c in range(4):
        assert close(h.bias[c], h.weight[c, 0], 1e-6)


def test_36_new_class_rows_use_counts():
    h = _head()
    aggregate_rows(h, torch.zeros(C, D_FEAT), torch.zeros(C), _uploads(), [0, 1], [2, 3], "ordinary")
    assert close(h.weight[2], torch.full((D_FEAT,), 20 + (10 * 0 + 30 * 1) / 40.0), 1e-6)
    assert close(h.weight[3], torch.full((D_FEAT,), 30 + (5 * 0 + 15 * 2) / 20.0), 1e-6)
    assert torch.all(h.weight[0] == -1)  # ordinary: historical rows stay the FedAvg rows


def test_37_missing_stewards_preserve_previous_rows():
    h = _head()
    prev_W, prev_b = torch.full((C, D_FEAT), 7.0), torch.full((C,), 7.0)
    log = aggregate_rows(h, prev_W, prev_b, _uploads()[1:2], [0, 1], [2, 3], "steward")
    assert log[1]["fallback"] and torch.all(h.weight[1] == 7) and h.bias[1] == 7
    assert log[3]["fallback"] and torch.all(h.weight[3] == 7)
    assert torch.all(h.weight[4:] == 7) and torch.all(h.bias[4:] == 7)  # unseen rows: previous weight AND bias


class _Up:
    def __init__(self, cid, model, n):
        self.id, self.model = cid, model
        self.train_data = list(range(n))
        self.train_time_cost = {"num_rounds": 1, "total_cost": 0.0}
        self.send_time_cost = {"num_rounds": 1, "total_cost": 0.0}
        self.classes_so_far = [0]
        self.log = {"steps": 1}


def _server_for_receive(models, ns):
    s = object.__new__(FedDMSv2Server)
    s.clients = [_Up(i, m, n) for i, (m, n) in enumerate(zip(models, ns))]
    s.selected_clients = list(s.clients)
    s.client_drop_rate, s.current_num_join_clients, s.time_threthold = 0.0, len(models), 1e9
    s.communication_accountant = types.SimpleNamespace(record_uplink=lambda *a: None)
    return s


def test_38_rejected_uploads_cannot_influence_aggregation():
    good, bad_p, bad_b = tiny_model(0), tiny_model(1), tiny_model(2)
    with torch.no_grad():
        bad_p.head.weight[0, 0] = float("nan")
    bad_b.base[2].running_mean[0] = float("inf")
    s = _server_for_receive([good, bad_p, bad_b], [10, 20, 30])
    s.receive_models(keep_uploads=True)
    assert s.uploaded_ids == [0] and s.uploaded_weights == [1.0] and list(s.client_info_dict) == [0]
    s = _server_for_receive([tiny_model(0), tiny_model(1)], [10, 0])
    s.clients[1].log = {"steps": 0}  # empty shard: no local update (Codex R3 #1)
    s.receive_models(keep_uploads=False)
    assert s.uploaded_ids == [0] and s.uploaded_weights == [1.0]


def _agg_server(mode, models, ns, rec="off", where=(1, 0, 2)):
    s = _server_for_receive(models, ns)
    s.args = types.SimpleNamespace(bn_buffer_policy="fedavg_buffers", cpt=2)
    s._class_order = np.arange(C)
    s.global_model = tiny_model(9)
    s.global_rounds = 2
    s.v2 = {"v2_aggregation": mode, "v2_reconstruction": rec, "v2_rec_every": 1, "v2_rec_mu": 0.01, "v2_rec_iters": 5,
            "v2_rec_lr_scale": 1.0, "v2_rec_weighting": "class", "v2_rec_freeze_missing": True}
    s._where = where
    s.rec_log, s.upload_bytes, s.offlog, s.tracker = [], {"reconstruction": 0}, False, None
    s._v2_eval = lambda *a: None
    seenby = set()
    for cl in s.clients:
        cl.memory = ExemplarMemory(0, cl.id, 0)
        cl.old_classes = [0, 1]
        cl.retained = lambda: []
        cl.current_counts = (lambda n: (lambda: {2: n // 2, 3: n - n // 2}))(len(cl.train_data))  # IID: n_kc ~ n_k

        def term(model, _k=cl.id):  # client features under the model the server passes in
            seenby.add(id(model))
            X, Y = torch_rows((0, 1, 2, 3), 6)
            with torch.no_grad():
                model.eval()
                h = model.base(X + _k).double()
            hb = torch.cat([h, torch.ones(len(h), 1, dtype=torch.float64)], 1)
            return RC.ClientTerm({c: hb[Y == c] for c in range(4)}).handle()
        cl.reconstruction_term = term
    s.receive_models(keep_uploads=False)
    s.aggregate_parameters()
    return (s, seenby) if rec != "off" else s


def test_39_ordinary_matches_existing_reference():
    models = [tiny_model(1), tiny_model(2)]
    ref = _server_for_receive(models, [10, 30])
    ref.args, ref.global_model = types.SimpleNamespace(bn_buffer_policy="fedavg_buffers"), tiny_model(9)
    serverbase.Server.receive_models(ref)
    serverbase.Server.aggregate_parameters(ref)
    fed = _agg_server("fedavg", models, [10, 30])
    assert all(torch.equal(a, b) for a, b in zip(fed.global_model.state_dict().values(),
                                                 ref.global_model.state_dict().values()))
    ordn = _agg_server("ordinary", models, [10, 30])
    assert close(ordn.global_model.head.weight[:4], ref.global_model.head.weight[:4], 1e-6)  # I10: IID coincidence
    assert torch.equal(ordn.global_model.head.weight[4:], tiny_model(9).head.weight[4:])  # unseen rows kept


def test_40_backbone_identical_across_variants():
    models = [tiny_model(1), tiny_model(2), tiny_model(3)]
    base = []
    for m in ("fedavg", "ordinary", "steward"):
        random.seed(0)  # receive_models samples the upload order; same order -> same float summation
        base.append(_agg_server(m, models, [5, 9, 13]).global_model.base.state_dict())
    for other in base[1:]:
        assert all(torch.equal(base[0][k], other[k]) for k in base[0])


def test_41_batchnorm_buffers():
    models = [tiny_model(1), tiny_model(2)]
    for i, m in enumerate(models):
        m.base[2].running_mean.fill_(float(i + 1))
        m.base[2].num_batches_tracked.fill_(10 * (i + 1))
    s = _agg_server("steward", models, [10, 30])
    assert close(s.global_model.base[2].running_mean, torch.full((D_FEAT,), 0.25 * 1 + 0.75 * 2), 1e-6)
    first = 10 * (s.uploaded_ids[0] + 1)  # integer counter: the first accepted upload's value, not averaged
    assert int(s.global_model.base[2].num_batches_tracked) == first


def test_42_global_evaluation_uses_actual_global_model():
    # server path: the v2 evaluator scores self.global_model, never a client replica (Codex R3 #12)
    s = _agg_server("steward", [tiny_model(1), tiny_model(2)], [10, 30])
    data = [torch_rows((0, 1), 8), torch_rows((2, 3), 8)]
    s._test_data = lambda task: data
    del s._v2_eval  # the fixture stubs it; this test needs the real evaluator
    s.matrices, s.offlog, s.tracker, s.device = {"all": {"pre": [], "post": []}, "seen": {"pre": [], "post": []}}, \
        False, None, "cpu"
    for cl in s.clients:  # replicas deliberately differ from the global model
        with torch.no_grad():
            cl.model.head.bias.fill_(1e3)
    got = s._v2_eval("post", 1, 2)
    ref = D.eval_metrics(s.global_model, data, [0, 1, 2, 3], [0, 1], "cpu")
    assert got["task_acc_seen"] == ref["task_acc_seen"] and s.matrices["seen"]["post"] == [ref["task_acc_seen"]]
    bad = tiny_model(0)
    with torch.no_grad():
        bad.head.bias[0] = float("nan")
    with pytest.raises(FloatingPointError):  # Codex R4 #5: NaN logits never become an accuracy
        D.eval_metrics(bad, data, [0, 1, 2, 3], [0, 1], "cpu")
    m = tiny_model(0)
    data = [torch_rows((0, 1), 8), torch_rows((2, 3), 8)]
    r1 = D.eval_metrics(m, data, [0, 1, 2, 3], [0, 1], "cpu")
    with torch.no_grad():
        m.head.bias[[0, 1, 2, 3]] += torch.tensor([100.0, 0, 0, 0])  # the model changes -> the metrics change
    r2 = D.eval_metrics(m, data, [0, 1, 2, 3], [0, 1], "cpu")
    assert r2["task_acc_seen"][1] == 0.0 and r2 != r1
    assert all(a <= b for a, b in zip(r1["task_acc_all"], r1["task_acc_seen"]))  # I3: seen >= all outputs
    # [E.2]-[E.4] zero-based task metrics: AA_t = mean of row t; F_t over s in [j, t-1], unclipped; H
    A_ = [[0.9], [0.6, 0.8], [0.7, 0.5, 0.9]]
    assert D.average_accuracy(A_[2]) == pytest.approx(0.7) and D.forgetting(A_[:1]) is None
    assert D.forgetting(A_) == pytest.approx(((0.9 - 0.7) + (0.8 - 0.5)) / 2)
    assert D.forgetting([[0.2], [0.5, 0.9]]) == pytest.approx(-0.3)  # negative kept (backward transfer)
    assert D.harmonic(0.5, 1.0) == pytest.approx(2 / 3) and D.harmonic(0.0, 0.0) == 0.0


# ================================================================ reconstruction 43-56
def _rec_problem(seed=0, d=5, Ctot=7, seen=(0, 1, 2, 3, 4), counts=((6, 0, 3, 9, 0), (1, 8, 0, 2, 0), (4, 4, 4, 0, 0))):
    """Three clients with unequal per-class counts (class 4 seen but without data); row 5, 6 = unseen classes."""
    g = torch.Generator().manual_seed(seed)
    clients, H_all, y_all = [], [], []
    for cnt in counts:
        feats = {}
        for c, n in zip(seen, cnt):
            if n:
                h = torch.cat([torch.randn(n, d, generator=g, dtype=torch.float64) + c,
                               torch.ones(n, 1, dtype=torch.float64)], 1)
                feats[c] = h
                H_all.append(h), y_all.append(torch.full((n,), c))
        clients.append(RC.ClientTerm(feats))
    W0 = torch.randn(Ctot, d + 1, generator=g, dtype=torch.float64)
    return clients, torch.cat(H_all), torch.cat(y_all), W0, list(seen)


def test_43_same_frozen_encoder_for_every_client():
    a, b = make_client(task=1), make_client(task=1)
    model = tiny_model(5)
    x = rows(6, 2)[0]
    assert torch.equal(a._features(model, x), b._features(model, x))  # same encoder, same rows -> same features
    # server wiring (every client gets the server's aggregated model) is asserted in test 55 via ``seenby``


def test_44_encoder_parameters_and_buffers_unchanged():
    c = make_client(task=1)
    model = tiny_model(5)
    model.train()
    state = copy.deepcopy(model.state_dict())
    term = c.reconstruction_term(model)
    assert model.training and all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert sorted(term.stats()) == [0, 1, 2, 3]  # retained memory (0, 1) + current rows (2, 3)
    assert set(vars(term)) == {"stats", "term"}  # the server handle carries no per-example features (Codex R3 #2)


def test_45_reconstruction_uses_all_seen_logits():
    clients, H, y, W0, seen = _rec_problem()
    cfg = RC.setup([c.stats() for c in clients], seen, freeze_missing=False)
    F, g = RC.objective([c.term(W0, seen, cfg["coef"], cfg["free"]) for c in clients], W0, W0, cfg["free"], 0.01)
    assert float(g[4].abs().sum()) > 0  # class 4: no positives, but a competitor in every softmax
    assert torch.all(g[5:] == 0)  # unseen rows: never in the softmax


def _check_distributed_equals_centralized():
    for seed in range(5):
        clients, H, y, W0, seen = _rec_problem(seed)
        W = W0 + 0.1 * torch.randn_like(W0)
        for freeze in (True, False):
            for weighting in ("class", "sample"):
                cfg = RC.setup([c.stats() for c in clients], seen, weighting, freeze)
                Fd, gd = RC.objective([c.term(W, seen, cfg["coef"], cfg["free"]) for c in clients], W, W0, cfg["free"],
                                      0.01)
                Fc, gc = RC.centralized(W, H, y, W0, seen, cfg["coef"], cfg["free"], 0.01)
                assert close(Fd, Fc) and close(gd, gc)
                # and both equal autograd of the defining formula [R.3]
                Wv = W.clone().requires_grad_(True)
                logp = torch.log_softmax(H @ Wv[seen].T, 1)
                Fa = sum(cfg["omega"][c] * -logp[y == c, seen.index(c)].mean() for c in cfg["C_rec"])
                rows_ = torch.as_tensor(cfg["free"])
                Fa = Fa + 0.005 * ((Wv - W0)[rows_] ** 2).sum()
                Fa.backward()
                ga = Wv.grad.clone()
                mask = torch.zeros(len(W), dtype=torch.bool)
                mask[rows_] = True
                ga[~mask] = 0
                assert close(Fd, Fa.detach()) and close(gd, ga)


def test_46_distributed_objective_equals_centralized():
    _check_distributed_equals_centralized()  # objective and gradient are checked together (same solve)


def test_47_distributed_gradient_equals_centralized():
    # an independent oracle for the gradient: finite differences of the pooled objective, no production code
    clients, H, y, W0, seen = _rec_problem(1)
    cfg = RC.setup([c.stats() for c in clients], seen)
    W = W0 + 0.05
    _, g = RC.objective([c.term(W, seen, cfg["coef"], cfg["free"]) for c in clients], W, W0, cfg["free"], 0.01)
    C_rec = sorted(set(y.tolist()))  # by hand: classes with data, class-balanced weights, missing rows frozen

    def pooled(Wv):
        logp = torch.log_softmax(H @ Wv[seen].T, 1)
        return float(sum(-logp[y == c, seen.index(c)].mean() for c in C_rec) / len(C_rec)
                     + 0.005 * ((Wv - W0)[torch.as_tensor(C_rec)] ** 2).sum())
    for (i, j) in [(0, 0), (2, 3), (3, 5), (1, 1)]:
        e = torch.zeros_like(W)
        e[i, j] = 1e-6
        assert (pooled(W + e) - pooled(W - e)) / 2e-6 == pytest.approx(float(g[i, j]), rel=1e-5, abs=1e-9)


def test_48_proximal_gradient_added_once():
    clients, H, y, W0, seen = _rec_problem()
    W, mu = W0 + 1.0, 0.3
    cfg = RC.setup([c.stats() for c in clients], seen)
    outs = [c.term(W, seen, cfg["coef"], cfg["free"]) for c in clients]
    _, g = RC.objective(outs, W, W0, cfg["free"], mu)
    data = sum(gk for _, gk in outs)
    rows_ = torch.as_tensor(cfg["free"])
    assert close((g - data)[rows_], torch.full_like(W[rows_], mu))  # exactly mu (W - W0), not K mu
    assert not close((g - data)[rows_], torch.full_like(W[rows_], len(clients) * mu))


def test_49_no_extra_fedavg_weighting():
    clients, H, y, W0, seen = _rec_problem()
    cfg = RC.setup([c.stats() for c in clients], seen)
    outs = [c.term(W0, seen, cfg["coef"], cfg["free"]) for c in clients]
    n = [sum(s[0] for s in c.stats().values()) for c in clients]
    fedavg = sum(nk / sum(n) * gk for nk, (_, gk) in zip(n, outs))
    _, gc = RC.centralized(W0, H, y, W0, seen, cfg["coef"], cfg["free"], 0.01)
    _, gd = RC.objective(outs, W0, W0, cfg["free"], 0.01)
    assert close(gd, gc) and not close(fedavg, gc - 0.0, 1e-3)


def test_50_bias_gradients_included():
    clients, H, y, W0, seen = _rec_problem()
    cfg = RC.setup([c.stats() for c in clients], seen)
    _, g = RC.objective([c.term(W0, seen, cfg["coef"], cfg["free"]) for c in clients], W0, W0, cfg["free"], 0.01)
    assert float(g[cfg["free"], -1].abs().sum()) > 0  # last column = bias (augmented feature 1)


def test_51_class_balanced_weighting_unequal_counts():
    clients, H, y, W0, seen = _rec_problem()
    cfg = RC.setup([c.stats() for c in clients], seen)
    assert cfg["N"] == {0: 11, 1: 12, 2: 7, 3: 11, 4: 0} and cfg["C_rec"] == [0, 1, 2, 3] and cfg["missing"] == [4]
    assert all(v == pytest.approx(0.25) for v in cfg["omega"].values())
    assert cfg["coef"][2] == pytest.approx(0.25 / 7)
    s = RC.setup([c.stats() for c in clients], seen, weighting="sample")
    assert s["omega"][1] == pytest.approx(12 / 41)


def test_52_full_gradient_descent_decreases_objective():
    for seed in range(4):
        clients, H, y, W0, seen = _rec_problem(seed)
        for scale in (0.5, 1.0, 1.9):
            W, log = RC.reconstruct(W0, clients, seen, mu=0.01, iters=25, lr_scale=scale)
            assert log["descent_violations"] == 0
            assert all(b <= a + 1e-12 for a, b in zip(log["F"], log["F"][1:]))
            if scale <= 1:  # [R.6] decrease >= (eta/2)||g||^2
                for j in range(len(log["F"]) - 1):
                    assert log["F"][j] - log["F"][j + 1] >= 0.5 * log["eta"] * log["grad_norm"][j] ** 2 - 1e-12
    with pytest.raises(ValueError):
        RC.reconstruct(W0, clients, seen, lr_scale=2.0)
    with pytest.raises(ValueError):
        RC.reconstruct(W0, clients, seen, mu=0.0)


def test_53_missing_reconstruction_classes():
    clients, H, y, W0, seen = _rec_problem()
    W, log = RC.reconstruct(W0, clients, seen, iters=5)
    assert log["missing"] == [4] and torch.equal(W[4], W0[4])  # frozen by default, logged
    W2, _ = RC.reconstruct(W0, clients, seen, iters=5, freeze_missing=False)
    assert not torch.equal(W2[4], W0[4])  # ablation: competitor-only row moves
    W3, log3 = RC.reconstruct(W0, [RC.ClientTerm({})], seen)
    assert W3 is None and "skipped" in log3  # C_rec empty -> skipped, not divided by zero
    bad = RC.ClientTerm({0: torch.tensor([[float("nan"), 1.0, 0, 0, 0, 1.0]], dtype=torch.float64)})
    W4, log4 = RC.reconstruct(W0, clients + [bad], seen)  # Codex R3 #3: NaN never becomes the global head
    assert W4 is None and "failed" in log4


def test_54_reconstruction_modifies_only_intended_parameters():
    clients, H, y, W0, seen = _rec_problem()
    W, log = RC.reconstruct(W0, clients, seen, iters=5)
    assert torch.equal(W[5:], W0[5:]) and torch.equal(W[4], W0[4])
    assert not torch.equal(W[:4], W0[:4])


def test_55_reconstruction_disabled_matches_reference():
    assert not any(RC.due("off", r, 5) for r in range(5))
    assert [RC.due("boundary", r, 5) for r in range(5)] == [False] * 4 + [True]
    assert [RC.due("every_J", r, 5, 2) for r in range(5)] == [False, True, False, True, True]  # last always
    models = [tiny_model(1), tiny_model(2)]
    orig = RC.reconstruct
    RC.reconstruct = lambda *a, **k: pytest.fail("reconstruction ran with schedule off")
    try:
        off = _agg_server("steward", models, [10, 30], rec="off")
    finally:
        RC.reconstruct = orig
    # independent Stage I oracle: framework FedAvg, then the row rule applied by hand
    ref = _server_for_receive(models, [10, 30])
    ref.args, ref.global_model = types.SimpleNamespace(bn_buffer_policy="fedavg_buffers"), tiny_model(9)
    serverbase.Server.receive_models(ref)
    serverbase.Server.aggregate_parameters(ref)
    prev = tiny_model(9).head
    with torch.no_grad():  # by hand: no stewards -> historical rows keep the previous head; new rows by n_new;
        h = ref.global_model.head  # unseen rows keep the previous weight and bias
        for c in (0, 1, 4, 5):
            h.weight[c], h.bias[c] = prev.weight[c], prev.bias[c]
        for c in (2, 3):
            n = [10 // 2, 30 // 2] if c == 2 else [10 - 10 // 2, 30 - 30 // 2]
            h.weight[c] = sum(nk * m.head.weight[c] for nk, m in zip(n, models)) / sum(n)
            h.bias[c] = sum(nk * m.head.bias[c] for nk, m in zip(n, models)) / sum(n)
    assert off.rec_record is None and all(torch.allclose(a.float(), b.float(), atol=1e-6) for a, b in
                                          zip(off.global_model.state_dict().values(),
                                              ref.global_model.state_dict().values()))
    # schedule on (last round): reconstruction runs on the server's own aggregated model, changes seen rows only
    on, seenby = _agg_server("steward", models, [10, 30], rec="boundary", where=(1, 1, 3))
    assert on.rec_record and "failed" not in on.rec_record and seenby == {id(on.global_model)}
    assert torch.equal(on.global_model.head.weight[4:], off.global_model.head.weight[4:])
    assert not torch.equal(on.global_model.head.weight[:4], off.global_model.head.weight[:4])
    assert all(torch.equal(a, b) for a, b in zip(on.global_model.base.state_dict().values(),
                                                  off.global_model.base.state_dict().values()))


def test_55b_reconstruction_failures_keep_stage_one(monkeypatch):
    # Codex R4 #5: a client exception or a descent violation never commits; the round continues with the Stage I head
    models = [tiny_model(1), tiny_model(2)]
    off = _agg_server("steward", models, [10, 30], rec="off")
    for fault in ("client", "descent"):
        orig = RC.reconstruct
        if fault == "client":
            monkeypatch.setattr(RC, "reconstruct", lambda *a, **k: (_ for _ in ()).throw(IndexError("bad row")))
        else:
            def violating(W0, *a, **k):
                W, log = orig(W0, *a, **k)
                return W + 1.0, dict(log, descent_violations=1)
            monkeypatch.setattr(RC, "reconstruct", violating)
        on, _ = _agg_server("steward", models, [10, 30], rec="boundary", where=(1, 1, 3))
        monkeypatch.setattr(RC, "reconstruct", orig)
        assert "failed" in on.rec_record, fault
        assert all(torch.allclose(a, b) for a, b in zip(on.global_model.state_dict().values(),
                                                         off.global_model.state_dict().values())), fault


def test_55c_failed_reconstruction_fails_the_run(monkeypatch):
    # Codex R5 #1: a run whose scheduled reconstruction failed must not exit cleanly (else it would be COMPLETED)
    from flcore.servers.server_genreplay import GenReplayServer
    s = object.__new__(FedDMSv2Server)
    monkeypatch.setattr(GenReplayServer, "train", lambda self: None)
    s.rec_log = [{"task": 0, "global_round": 4, "F": [1.0]}]
    s.train()  # all succeeded: no error
    s.rec_log.append({"task": 1, "global_round": 9, "failed": "IndexError: x"})
    with pytest.raises(RuntimeError, match="1 scheduled reconstruction"):
        s.train()


def test_56_memory_round_trip_reproduces_reconstruction():
    # No mid-run training resume exists in the framework (audit §3). Reconstruction keeps no state of its own: it is a
    # pure function of (global head, encoder, private memory). Restoring the memory from its state_dict therefore
    # reproduces the solve bit-for-bit.
    c = make_client(task=1)
    model = tiny_model(3)
    t1 = c.reconstruction_term(model)
    c.memory = ExemplarMemory.from_state(c.memory.state_dict())
    t2 = c.reconstruction_term(model)
    assert t1.stats() == t2.stats()
    W0 = P.head_matrix(model.head)
    a, _ = RC.reconstruct(W0, [t1], [0, 1, 2, 3], iters=3)
    b, _ = RC.reconstruct(W0, [t2], [0, 1, 2, 3], iters=3)
    assert torch.equal(a, b)


# =========================================================== optional QP and KL 57-70
def _loss_qp_numeric(G_, r):
    """Primal reference for the loss-QP via the margin solver: G^T d <= -r  <=>  (-G^T) d >= r."""
    return P.margin_qp(-G_.T, r)


def test_57_primal_dual_sign_conventions():
    rng = np.random.default_rng(0)
    G_ = rng.normal(size=(6, 3))
    r = np.abs(rng.normal(size=3))
    out = P.loss_qp(G_.T @ G_, r)
    d = -G_ @ out["mu"]  # loss-QP: delta* = -G mu*
    assert out["status"] == P.FEASIBLE and (G_.T @ d <= -r + 1e-9).all()
    assert out["cost"] == pytest.approx(0.5 * d @ d, rel=1e-9)
    ref = _loss_qp_numeric(G_, r)
    assert out["cost"] == pytest.approx(ref["cost"], rel=1e-7)
    A_, b_ = rng.normal(size=(4, 5)), rng.normal(size=4) + 1
    m = P.margin_qp(A_, b_)
    assert m["status"] == P.FEASIBLE and np.allclose(m["delta"], A_.T @ m["lam"], atol=1e-8)  # Delta* = A^T lam*
    assert (A_ @ m["delta"] >= b_ - 1e-8).all()


def _two(u1, u2, rho):
    g1 = np.array([1.0, 0.0])
    g2 = np.array([rho, math.sqrt(max(0.0, 1 - rho ** 2))])
    return P.loss_qp(np.array([[1.0, rho], [rho, 1.0]]), np.array([u1, u2])), (g1, g2)


def test_58_two_objective_cost_matches_numerical_reference():
    rng = np.random.default_rng(1)
    for _ in range(200):
        u1, u2, rho = rng.uniform(0.05, 2), rng.uniform(0.05, 2), rng.uniform(-0.99, 0.99)
        out, (g1, g2) = _two(u1, u2, rho)
        assert out["cost"] == pytest.approx(P.two_objective_closed(u1, u2, rho), rel=1e-8)
        ref = _loss_qp_numeric(np.stack([g1, g2], 1), np.array([u1, u2]))
        assert out["cost"] == pytest.approx(ref["cost"], rel=1e-6)
        if rho < 0:  # negative cosine, positive deficits: joint correction costs more than split correction
            assert out["cost"] > 0.5 * (u1 ** 2 + u2 ** 2) - 1e-12
    with pytest.raises(ValueError):
        P.two_objective_closed(-1.0, 0.5, 0.3)  # I2: outside the closed form's domain


def test_59_single_active_constraint_regimes():
    out, _ = _two(2.0, 0.5, 0.6)  # rho u1 = 1.2 >= u2: only constraint 1 active
    assert out["cost"] == pytest.approx(0.5 * 4.0) and out["mu"][1] == 0
    out, _ = _two(-1.0, -0.5, 0.3)  # negative residuals: delta = 0 is feasible (I2 counterexample)
    assert out["cost"] == 0.0


def test_60_singular_gradient_configurations():
    out, _ = _two(1.0, 2.0, 1.0)  # parallel: cost 1/2 max(0, u1, u2)^2
    assert out["status"] == P.FEASIBLE and out["cost"] == pytest.approx(2.0)
    out, _ = _two(1.0, 2.0, -1.0)  # antiparallel, positive residuals: infeasible
    assert out["status"] == P.INFEASIBLE
    out, _ = _two(-3.0, 1.0, -1.0)  # antiparallel: v in [u2, -u1] = [1, 3] -> cost 1/2
    assert out["cost"] == pytest.approx(0.5)
    assert P.loss_qp(np.zeros((1, 1)), np.array([1.0]))["status"] == P.INFEASIBLE  # zero gradient, r > 0
    assert P.loss_qp(np.zeros((1, 1)), np.array([-1.0]))["cost"] == 0.0
    out = P.loss_qp(np.diag([1e12, 1.0]), np.array([1.0, 1.0]))  # Codex R3 #6: per-row feasibility tolerance
    assert out["cost"] == pytest.approx(0.5 + 0.5e-12, rel=1e-12)
    assert P.loss_qp(np.diag([1.0, 0.0]), np.array([1.0, 5e-9]))["status"] == P.INFEASIBLE  # zero gradient, r > 0
    out = P.loss_qp(np.diag([1e12, 1e-6]), np.array([1.0, 1.0]))  # Codex R4 #6: badly scaled but feasible
    assert out["status"] == P.FEASIBLE and out["cost"] == pytest.approx(0.5e-12 + 0.5e6, rel=1e-9)
    H_, r_ = np.diag([1.0, 1e12]), np.array([1.0, 0.005])  # Codex R5 #6: feasibility in original units
    out = P.loss_qp(H_, r_)
    assert out["status"] == P.FEASIBLE and (H_ @ out["mu"] >= r_ - 1e-9).all()
    assert out["cost"] == pytest.approx(0.5 + 0.5 * 0.005 ** 2 / 1e12, rel=1e-9)
    out = P.loss_qp(np.diag([1.0, 1e-19]), np.array([1.0, 9e-9]))  # Codex R6: feasible in both units
    assert out["cost"] == pytest.approx(0.5 + 0.5 * 9e-9 ** 2 / 1e-19, rel=1e-9)


def test_61_restricted_gram_matches_direct():
    g = [torch.randn(4, 3, dtype=torch.float64) for _ in range(3)]
    mask = torch.zeros(4, 3, dtype=torch.bool)
    mask[[0, 2]] = True  # only rows 0 and 2 may move
    Hr = P.restricted_gram(g, mask)
    Gm = torch.stack([(gi * mask).flatten() for gi in g], 1)
    assert close(Hr, Gm.T @ Gm)
    Gf = torch.stack([gi.flatten() for gi in g], 1)
    assert not close(Hr, Gf.T @ Gf, 1e-3)  # not a principal submatrix of the unrestricted Gram


def test_62_margin_constraints_match_logits():
    rng = np.random.default_rng(2)
    W, H = rng.normal(size=(4, 3)), np.c_[rng.normal(size=(5, 2)), np.ones(5)]
    y, gamma = np.array([0, 1, 2, 0, 3]), [0.5] * 5
    A_, b_, pairs, _ = P.constraints(W, H, y, gamma, [0, 1, 2, 3])
    Delta = rng.normal(size=(4, 3))
    lhs = A_ @ Delta.flatten()
    Z = H @ (W + Delta).T
    for r_, (i, j) in enumerate(pairs):
        assert lhs[r_] - b_[r_] == pytest.approx(Z[i, y[i]] - Z[i, j] - 0.5, abs=1e-10)
    assert P.margin_gamma(2.0, 1.0, 0.3) == pytest.approx(0.6) and P.margin_gamma(5.0, 1.0, 0.3) == 1.0
    assert P.margin_gamma(-0.1, 1.0, 0.3) is None and P.margin_gamma(0.0, 1.0, 0.3) is None


def test_63_primal_recovery_from_dual():
    rng = np.random.default_rng(3)
    A_, b_ = rng.normal(size=(6, 8)), rng.normal(size=6) + 0.5
    m = P.margin_qp(A_, b_)
    assert np.allclose(m["delta"], A_.T @ m["lam"], atol=1e-8) and m["kkt"]["gap"] < 1e-8


def test_64_kkt_residuals_verified():
    rng = np.random.default_rng(4)
    A_, b_ = rng.normal(size=(5, 7)), rng.normal(size=5) + 0.5
    k = P.margin_qp(A_, b_)["kkt"]
    assert k["primal_violation"] < 1e-8 and k["dual_negative"] == 0 and k["stationarity"] < 1e-8
    assert k["complementarity"] < 1e-8
    bad = P.kkt(A_, b_, np.zeros(7), np.ones(5))
    assert bad["primal_violation"] > 0 and bad["stationarity"] > 0


def test_65_infeasible_and_unknown_distinguished():
    A_ = np.array([[1.0], [-1.0]])
    assert P.margin_qp(A_, np.array([1.0, 1.0]))["status"] == P.INFEASIBLE  # x >= 1 and x <= -1
    assert P.margin_qp(np.zeros((1, 2)), np.array([1.0]))["status"] == P.INFEASIBLE
    out = P.distributed_dual([(np.eye(3), np.ones(3) * 5)], iters=1, eta=0.1)
    assert out["status"] == P.UNKNOWN  # not converged is not "infeasible"


def test_66_bounded_phase1_lower_bound():
    import cvxpy as cp
    rng = np.random.default_rng(5)
    A_, b_, R = rng.normal(size=(4, 3)), rng.normal(size=4) + 2.0, 0.5
    D_, s = cp.Variable(3), cp.Variable()
    cp.Problem(cp.Minimize(s), [A_ @ D_ + s >= b_, cp.norm(D_) <= R, s >= 0]).solve()
    for _ in range(50):
        y = rng.dirichlet(np.ones(4)) * rng.uniform(0, 1)
        assert P.phase1_bound(A_, b_, R, y) <= s.value + 1e-6  # weak duality
    out = P.bounded_phase1(A_, b_, R)
    assert out["status"] == P.INFEASIBLE_WITHIN_BOUND and out["bound"] == pytest.approx(s.value, abs=1e-4)
    with pytest.raises(ValueError):
        P.phase1_bound(A_, b_, R, np.ones(4))
    assert P.bounded_phase1(np.eye(2), np.array([0.1, 0.1]), 10.0)["status"] == P.UNKNOWN  # feasible within R


def test_67_slack_solutions_not_exact_preservation():
    A_ = np.array([[1.0], [-1.0]])
    out = P.slack_qp(A_, np.array([1.0, 1.0]), 1.0)
    assert out["status"] == "SLACK_VIOLATION" and not out["exact_preservation"] and (out["xi"] >= -1e-9).all()
    ok = P.slack_qp(np.eye(2), np.array([0.5, 0.5]), 100.0)
    assert ok["exact_preservation"]
    with pytest.raises(ValueError):
        P.slack_qp(A_, np.ones(2), 0.0)


def test_68_independent_projection_averaging_counterexample():
    # Client 1: x0 >= 1 ; client 2: x1 >= 1 and x0 <= 0.2 (projected separately from Delta0 = 0, then averaged)
    A1, b1 = np.array([[1.0, 0.0]]), np.array([1.0])
    A2, b2 = np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([1.0, -0.2])
    d1, d2 = P.margin_qp(A1, b1)["delta"], P.margin_qp(A2, b2)["delta"]
    avg = 0.5 * (d1 + d2)
    A_, b_ = np.vstack([A1, A2]), np.r_[b1, b2]
    assert (A_ @ avg < b_ - 1e-9).any()  # the average violates the union of constraints
    joint = P.margin_qp(A_, b_)
    assert joint["status"] == P.INFEASIBLE  # here the union itself is infeasible: averaging hides it
    d = P.distributed_dual([(A1, b1), (np.array([[0.0, 1.0]]), np.array([1.0]))], iters=4000)
    assert d["status"] == P.FEASIBLE and np.allclose(d["delta"], [1.0, 1.0], atol=1e-6)  # joint dual: both satisfied


def test_69_kl_barrier_matches_numerical_reference():
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(6)
    for _ in range(30):
        p = rng.dirichlet(np.ones(4))
        c = int(p.argmax())
        a = p[c]
        j = int(np.argsort(p)[-2])
        b = p[j]

        def kl_tie(t):  # q: c and j tied at t, the rest proportional to p (optimal, data-processing)
            rest = 1 - a - b
            q = p * (1 - 2 * t) / rest if rest > 0 else p * 0
            q[c] = q[j] = t
            return float(np.sum(p * np.log(p / q)))

        ref = minimize_scalar(kl_tie, bounds=(1e-9, 0.5 - 1e-9), method="bounded", options={"xatol": 1e-12}).fun
        assert float(P.kl_barrier(a, b)) == pytest.approx(ref, rel=1e-6)
    assert float(P.kl_barrier(1.0, 0.0)) == pytest.approx(math.log(2))  # 0 log 0 = 0
    assert math.isnan(float(P.kl_barrier(0.3, 0.3)))


def test_70_mean_kl_is_not_a_per_example_guarantee():
    p_ref = torch.tensor([[0.9, 0.1], [0.55, 0.45]], dtype=torch.float64)
    p_new = torch.tensor([[0.9, 0.1], [0.45, 0.55]], dtype=torch.float64)  # example 2 flips
    kappa = P.kl_barrier(p_ref[:, 0], p_ref[:, 1])
    kl = (p_ref * (p_ref / p_new).log()).sum(1)
    assert kl.mean() <= 0.99 * kappa.mean()  # the mean budget holds ...
    cert = P.kl_certificates(p_ref, p_new, torch.tensor([0, 0]))
    assert cert.tolist() == [True, False]  # ... but only example 1 is certified, and example 2 did flip
    assert p_new[1].argmax() != 0


# ============================================================== reproducibility 71-78
def test_71_seeded_assignment_deterministic():
    rng = np.random.default_rng(7)
    avail, U, I, M = rand_instance(rng, K=6, Cn=5, M=10, nmax=6)
    pen = A.pairwise_penalty(I, 0.5)
    runs = [A.solve("conflict", avail, range(5), M, U=U, penalty=pen, seed=3) for _ in range(2)]
    assert runs[0]["assign"] == runs[1]["assign"] and runs[0]["alloc"] == runs[1]["alloc"]


def test_72_evaluation_preserves_training_rng():
    m = tiny_model(0)
    random.seed(2), np.random.seed(2), torch.manual_seed(2)
    ref = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    random.seed(2), np.random.seed(2), torch.manual_seed(2)
    D.eval_metrics(m, [torch_rows((0, 1), 8)], [0, 1], [], "cpu")
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == ref


def test_73_assignment_diagnostics_do_not_touch_optimizer(local_loader):
    c = make_client(task=1)
    c.train(task=1)  # creates Adam state
    st = copy.deepcopy(c.optimizer.state_dict())
    c.memory.offer(1, *torch_rows((2, 3)), np.arange(32))
    c.geometry_summary(c.model, [0, 1, 2, 3], with_grads=True)
    c.reconstruction_term(c.model)
    new = c.optimizer.state_dict()
    assert all(torch.equal(st["state"][k][n], new["state"][k][n]) for k in st["state"] for n in st["state"][k]
               if torch.is_tensor(st["state"][k][n]))


# ------------------------------------------------------------- launcher 74-77 (resolve + dry-run only)
def _launcher(monkeypatch, status="PENDING"):
    import feddms_launch as L
    import feddms_v2_launch as V
    calls = []
    monkeypatch.setattr(L, "launch", lambda *a, **k: calls.append(a) or 0)
    real = subprocess.Popen

    def guarded(cmd, *a, **k):  # git queries are fine; a training process is not
        if "main.py" in " ".join(map(str, cmd if isinstance(cmd, (list, tuple)) else [cmd])):
            pytest.fail("a training process was started")
        return real(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", guarded)
    monkeypatch.setattr(L, "gpu_free_mib", lambda gpu: 0)
    monkeypatch.setattr(L, "disk_free_gib", lambda path: 1e6)  # host disk space must not decide a unit test
    monkeypatch.setattr(L, "key_status", lambda *a: (status, {}))
    monkeypatch.setattr(L, "check_data", lambda d: None)
    return V, calls


def test_74_existing_baseline_configurations_unchanged(monkeypatch):
    diff = subprocess.run(["git", "diff", "-U0", "a9eda65", "--", "configs/experiments", "configs/datasets",
                           "configs/protocols", "configs/hardware"], cwd=REPO, capture_output=True, text=True).stdout
    changed = [ln for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    # v2 never edits v1/baseline configs; the only changes since a9eda65 (applied to every method alike):
    # protocol folder path -> protocol id, and 5 -> 20 rounds per task (100 in total)
    allowed = re.compile(r"^[-+](protocol_dir: outputs/feddms_v1_protocols/\S+|protocol: (iid|dir05|dir01)|"
                         r"global_rounds: (5|20)|#.*)$")
    assert all(allowed.match(ln) for ln in changed), [ln for ln in changed if not allowed.match(ln)][:3]
    V, _ = _launcher(monkeypatch)
    for m in V.METHODS:
        cfg = V.resolve("cifar10", "iid", V.run_key(m, 50, V.DEFAULT_CONC), 0, "exploratory", "t")
        V.check_inherited(cfg, "cifar10", "iid", 0)  # optimizer, lr, epochs, rounds, BN policy ... inherited unchanged
        V.validate_config(cfg)
    # Codex R3 #7: uniform cells that cannot hold every eligible class are refused before launch
    cfg_u = V.resolve("cifar10", "iid", "V2-A01__M50", 0, "exploratory", "t")
    assert V.uniform_capacity_problem(cfg_u) is None
    cfg_u["v2_memory_budget"] = 7  # IID: 8 seen classes with data at the boundary closing task 3
    assert "closing task 3" in V.uniform_capacity_problem(cfg_u)
    with pytest.raises(SystemExit, match="uniform memory needs 8"):
        V.validate_config(cfg_u)
    a01 = V.a01_config("cifar10", "iid", 0)
    cfg["local_learning_rate"] = a01["local_learning_rate"] * 2
    with pytest.raises(SystemExit, match="verified settings"):
        V.check_inherited(cfg, "cifar10", "iid", 0)


def test_75_manifests_identify_every_mechanism(monkeypatch):
    V, _ = _launcher(monkeypatch)
    cfg = V.resolve("cifar10", "dir05", "V2-R21__M50", 1, "exploratory", "rid")
    mech = cfg["mechanisms"]
    for sw in SWITCHES:
        if sw not in ("v2_consolidation", "v2_rec_freeze_missing"):
            assert sw.replace("v2_", "") in mech, sw
    assert mech["assignment"] == "conflict" and mech["reconstruction"] == "boundary" and mech["global_margin_qp"] is False
    wid = cfg["wandb"]["id"]
    for part in ("v2-r21", "cifar10", "dir05", "m50", "seed1", V.BASE["config_version"].split()[0], V.L.git("rev-parse", "--short=8", "HEAD")):
        assert part in wid, part
    assert "key" not in str(cfg["wandb"]).lower() or "api" not in str(cfg["wandb"]).lower()  # no credential fields
    assert V.run_key("V2-R20", 50, 0.5) == V.run_key("V2-A21", 50, 0.5) == "V2-A21__M50"  # aliases share one run
    assert V.run_key("G00", 50, 0.5) == "G00"  # no real memory -> no budget in the key


def test_76_dry_run_starts_nothing(monkeypatch, capsys):
    V, calls = _launcher(monkeypatch)
    assert V.main(["--suite", "feddms_v2_replay_gate,feddms_v2_memory_factorial", "--memory-budget", "50",
                   "--dry-run"]) == 0
    assert calls == [] and "nothing started" in capsys.readouterr().out
    root = REPO + "/outputs/__nonexistent__"
    assert V.print_status(root, None) == 0  # no root: no crash
    out = subprocess.run(["bash", "-n", os.path.join(REPO, "run.sh")])
    assert out.returncode == 0
    with pytest.raises(SystemExit):  # Codex R3 #11: materialize writes files, so it refuses --dry-run
        V.main(["--method", "V2-A11", "--materialize", "--dry-run"])
    assert "--suite=feddms_v2_*" in open(os.path.join(REPO, "run.sh")).read()


def test_77b_completed_attempts_must_match_config_and_evidence(monkeypatch, tmp_path):
    # Codex R3 #8, R4 #2: a completed attempt counts only for the same config, protocol and phase, and only if the
    # v2 logs show every intervention ran
    import json as _j

    import feddms_results as Rm
    import yaml as _y
    V, _ = _launcher(monkeypatch)
    cfg = V.resolve("cifar10", "iid", "V2-R21__M50", 0, "exploratory", "t")
    att, res = tmp_path / "attempt", tmp_path / "attempt" / "res"
    res.mkdir(parents=True)
    (res / "run_summary.json").write_text("{}")
    rec = dict(cfg, launch={"scientific_config_sha256": Rm.scientific_hash(cfg), "phase": "exploratory",
                            **{k: cfg[k] for k in V.L.PROTOCOL_PINS}})
    (att / "resolved_config.yaml").write_text(_y.safe_dump(rec))

    R = int(cfg["global_rounds"])  # rounds per task

    def write(name, rows_):
        (res / name).write_text("".join(_j.dumps(r) + "\n" for r in rows_))
    for f in ("v2_global_eval.jsonl", "v2_reconstruction.jsonl", "v2_memory.jsonl", "v2_memory_manifest.jsonl"):
        write(f, [])
    assert V.evidence_problem(str(att), cfg, "exploratory")[0] == "FAILED"  # empty logs are not evidence
    write("v2_global_eval.jsonl", [{"phase": "post", "task": t, "task_acc_all": [], "task_acc_seen": []}
                                   for t in range(5)])
    assert "post-boundary" in V.evidence_problem(str(att), cfg, "exploratory")[1]  # empty vectors (Codex R5 #1)
    post = [{"phase": "post", "task": t, "global_round": R * t + R - 1, "task_acc_all": [0.5] * (t + 1),
             "task_acc_seen": [0.6] * (t + 1)} for t in range(5)]
    write("v2_global_eval.jsonl", post + [post[0]])
    assert "post-boundary" in V.evidence_problem(str(att), cfg, "exploratory")[1]  # duplicate record (Codex R6)
    write("v2_global_eval.jsonl", post)
    write("v2_memory.jsonl", [{"boundary": b, "assign": {}, "alloc": {k: {} for k in range(20)}} for b in range(4)])
    write("v2_memory_manifest.jsonl", [{"boundary": b, "clients": {}} for b in range(4)])
    write("v2_reconstruction.jsonl", [{"task": t, "global_round": R * t + R - 1, "F": [1.0]} for t in range(5)])
    assert "v2_memory" in V.evidence_problem(str(att), cfg, "exploratory")[1]  # manifest without clients
    write("v2_memory_manifest.jsonl", [{"boundary": b, "clients": {k: [] for k in range(20)}} for b in range(4)])
    ok_rec = [{"task": t, "global_round": R * t + R - 1, "F": [1.0, 0.9]} for t in range(5)]
    write("v2_reconstruction.jsonl", ok_rec[:4] + [{"task": 4, "global_round": 5 * R - 1, "failed": "x"}])
    assert "reconstruction ran 4/5" in V.evidence_problem(str(att), cfg, "exploratory")[1]
    write("v2_reconstruction.jsonl", ok_rec[:4] + [ok_rec[3]])  # a duplicate cannot stand in for a missing boundary
    assert V.evidence_problem(str(att), cfg, "exploratory")[0] == "FAILED"
    write("v2_reconstruction.jsonl", ok_rec)
    assert V.evidence_problem(str(att), cfg, "exploratory") == (None, None)
    assert V.evidence_problem(str(att), cfg, "final")[0] == "STALE"
    assert V.evidence_problem(str(att), dict(cfg, v2_rec_mu=0.1), "exploratory")[0] == "STALE"
    (att / "resolved_config.yaml").write_text(": not yaml :")
    assert V.evidence_problem(str(att), cfg, "exploratory")[0] == "FAILED"  # unreadable -> invalid, no crash


def test_77c_status_skips_registry_files(monkeypatch, tmp_path, capsys):
    V, _ = _launcher(monkeypatch)  # Codex R5 #2: the launcher writes registry.jsonl at the root
    (tmp_path / "registry.jsonl").write_text("{}\n")
    (tmp_path / "cifar10" / "iid" / "V2-A11__M50" / "seed_0").mkdir(parents=True)
    (tmp_path / "cifar10" / "iid" / "V2-A11__M50" / "notes.txt").write_text("")
    assert V.print_status(str(tmp_path), None) == 0
    assert "cifar10/iid/V2-A11__M50/seed_0" in capsys.readouterr().out


def test_77_resume_does_not_overwrite_completed(monkeypatch, capsys):
    V, calls = _launcher(monkeypatch, status="COMPLETED")
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "feddms")
    assert V.main(["--method", "V2-A11", "--resume", "--yes"]) == 0
    assert calls == [] and "skip" in capsys.readouterr().out
    V, calls = _launcher(monkeypatch, status="FAILED")
    V.main(["--method", "V2-A11", "--resume", "--yes"])
    assert len(calls) == 1 and [r[2] for r in calls[0][0]] == ["V2-A11__M50"]  # only the failed key, as a new attempt


def _args(**over):
    base = dict(v2_replay_source="real", v2_assignment="random", v2_aggregation="steward", v2_loss_mask="active",
                v2_freeze_inactive_rows=False, v2_reconstruction="off", v2_rec_weighting="class",
                v2_rec_freeze_missing=True, v2_interference="pairwise", v2_solver="heuristic", v2_consolidation=False,
                v2_memory_budget=50, v2_kd_weight=0.0, v2_kd_temperature=2.0, v2_concentration=0.5, v2_redundancy=2,
                v2_m_min=1, v2_lambda_I=1.0, v2_alpha=1.0, v2_beta=1.0, v2_rho_r=0.1, v2_rec_iters=10, v2_rec_mu=0.01,
                v2_rec_lr_scale=1.0, v2_rec_every=1, generator_replay=False, global_eval=True)
    base.update(over)
    return types.SimpleNamespace(**base)


def test_78_config_validation_rejects_unsupported():
    check_v2(_args())
    assert set(_args().__dict__) >= set(SWITCHES) | set(NUMERIC)
    for bad in (dict(v2_assignment="O"), dict(v2_replay_source="synthetic"),  # generator flag mismatch
                dict(v2_replay_source="synthetic", generator_replay=True),  # active mask needs real memory
                dict(v2_replay_source="none", v2_loss_mask="seen", v2_aggregation="ordinary", v2_assignment="uniform",
                     v2_kd_weight=1.0),
                dict(v2_reconstruction="boundary", v2_rec_mu=0.0), dict(v2_reconstruction="boundary", v2_rec_lr_scale=2.0),
                dict(v2_reconstruction="every_J", v2_rec_every=0), dict(v2_kd_temperature=0.0),
                dict(v2_interference="dualqp", v2_assignment="random"), dict(v2_interference="dualqp",
                                                                              v2_assignment="conflict", v2_solver="exact"),
                dict(replay_real_synth_ratio="2:1"), dict(v2_memory_budget=0), dict(v2_concentration=0.0),
                dict(v2_kd_weight=float("nan"))):
        with pytest.raises(ValueError):
            check_v2(_args(**bad))
