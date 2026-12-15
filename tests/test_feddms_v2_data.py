"""FedDMS v2 pre-training data-pipeline tests (spec "Pre-Training Data Pipeline" §29), numbered test_dNN_*.

CPU only, no training, no model inference on datasets. Behavioural loader tests use a tiny artificial dataset whose
pixel values encode the sample id (class, row), pushed through the real reader (utils.data_utils, the
partitioned_normalized path main.py selects). Partition tests use scripts/make_fcl_protocol.build at the real
CIFAR-10/100 and ImageNet-100 sizes (metadata only). Checks already covered by tests/test_feddms_v2.py are listed in
docs/FedDMS_V2_PRETRAINING_DATA_AUDIT.md (§Tests) and not duplicated here.
Run: python -B -m pytest -q -p no:cacheprovider tests/test_feddms_v2_data.py"""

import glob
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(REPO, "system"), os.path.join(REPO, "scripts")]
import feddms_v2_data_audit as AUD  # noqa: E402
import make_fcl_protocol as G  # noqa: E402
from flcore.common import protocol as PR  # noqa: E402
from flcore.common.global_eval import GlobalEvaluator  # noqa: E402
from flcore.feddms_v2 import assignment as A  # noqa: E402
from flcore.feddms_v2 import diagnostics as DG  # noqa: E402
from flcore.feddms_v2.losses import masked_ce  # noqa: E402
from flcore.feddms_v2.memory import ExemplarMemory, ResurrectionError  # noqa: E402
from test_feddms_v2 import make_client  # noqa: E402
from utils import data_utils as DU  # noqa: E402

K, Cn, T, NTR, TRAIN_ROWS, TEST_ROWS = 4, 6, 3, 10, 12, 4  # 2 classes per task; rows: 10 train, 2 cal, 4 test


def encode(c, r):
    return (c * 100 + r + 1) / 10000.0  # exact in float32, distinct per sample id


def decode(x):
    v = int(round(float(x.reshape(-1)[0]) * 10000)) - 1
    return v // 100, v % 100


@pytest.fixture
def restore_loader():
    keep = {k: getattr(DU, k) for k in ("_CIFAR_DATA_MODE", "_CIFAR_NUM_CLIENTS", "_CIFAR_TRAIN_ASSIGN", "_PROTOCOL")}
    DU._class_array.cache_clear()
    yield
    for k, v in keep.items():
        setattr(DU, k, v)
    DU._class_array.cache_clear()
    from flcore.common import diagnostics
    diagnostics.set_dataset((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), (450, 500), (500, 600))


def tiny_protocol(tmp, allocation="dirichlet", alpha=0.5, seed=0, assign=None):
    """Writes class files + protocol arrays; returns (dir, class_order, train_assign) and configures the reader."""
    data = os.path.join(tmp, "data")
    os.makedirs(data, exist_ok=True)
    for c in range(Cn):
        x = np.stack([np.full((3, 32, 32), encode(c, r), np.float32) for r in range(TRAIN_ROWS + TEST_ROWS)])
        np.save(os.path.join(data, f"{c}.npy"), x)
    order, a, meta = G.build(K, Cn, T, NTR, allocation, alpha, seed, "shared")
    if assign is not None:
        a = assign
    proto = os.path.join(tmp, f"proto_{allocation}_{alpha}_{seed}")
    os.makedirs(proto, exist_ok=True)
    np.save(os.path.join(proto, "class_order.npy"), order)
    np.save(os.path.join(proto, "train_assign.npy"), a)
    DU.set_cifar_data_mode("partitioned_normalized", K, os.path.join(proto, "train_assign.npy"))
    DU.set_protocol_dataset("CIFAR10", data, os.path.join(proto, "class_order.npy"), TRAIN_ROWS, TEST_ROWS, NTR)
    DU._class_array.cache_clear()
    return proto, order, a


def load_ids(train=True):
    """{(client, task): [(class, row, label)]} through the real reader."""
    out = {}
    for t in range(T):
        for k in range(K):
            d = DU.read_client_data("CIFAR10", k, task=t, classes_per_task=Cn // T, train=train)
            out[(k, t)] = [(*decode(d.X[i]), int(d.Y[i])) for i in range(len(d))]
    return out


def task_classes(order, t):
    P = Cn // T
    return [int(c) for c in order[0][t * P:(t + 1) * P]]


# ===================================================================== task construction 1-7
def test_d01_one_shared_global_permutation():
    for alloc, alpha in (("iid", None), ("dirichlet", 0.1)):
        order, _, meta = G.build(20, 10, 5, 4500, alloc, alpha, 0, "shared")
        assert (order == order[0]).all() and meta["order"] == "shared"
        assert sorted(order[0].tolist()) == list(range(10))  # a permutation of all classes


def test_d02_identical_task_schedule_across_clients(tmp_path, restore_loader):
    _, order, _ = tiny_protocol(str(tmp_path))
    ids = load_ids()
    for t in range(T):
        allowed = set(task_classes(order, t))
        assert all({lab for _, _, lab in ids[(k, t)]} <= allowed for k in range(K))


def test_d03_d04_disjoint_and_complete_task_class_sets():
    order, _, _ = G.build(20, 100, 5, 450, "dirichlet", 0.5, 1, "shared")
    sets = [set(order[0][t * 20:(t + 1) * 20].tolist()) for t in range(5)]
    assert all(not (sets[i] & sets[j]) for i in range(5) for j in range(i + 1, 5))
    assert set().union(*sets) == set(range(100))


def test_d05_no_future_class_leakage(tmp_path, restore_loader):
    _, order, _ = tiny_protocol(str(tmp_path), alpha=0.1)
    ids = load_ids()
    for (k, t), items in ids.items():
        future = {c for s in range(t + 1, T) for c in task_classes(order, s)}
        assert not ({c for c, _, _ in items} & future)


def test_d06_zero_based_task_indexing_and_seen_counts(tmp_path):
    order, _, _ = G.build(20, 10, 5, 4500, "iid", None, 0, "shared")
    seen = [len({c for s in range(t + 1) for c in order[0][s * 2:(s + 1) * 2]}) for t in range(5)]
    assert seen == [2, 4, 6, 8, 10]
    np.save(tmp_path / "order.npy", order)
    with pytest.raises(ValueError, match="out of bounds"):  # task index 5 does not exist (0..4)
        DU.read_client_data_FCL_cifar100(0, task=5, classes_per_task=2,
                                         class_order_path=str(tmp_path / "order.npy"), datadir="/nonexistent/")


def test_d07_same_schedule_across_iid_and_dirichlet():
    for seed in (0, 1, 2):
        orders = [G.build(20, 10, 5, 4500, a, al, seed, "shared")[2]["sha256_class_order"]
                  for a, al in (("iid", None), ("dirichlet", 0.5), ("dirichlet", 0.1))]
        assert len(set(orders)) == 1


# ===================================================================== partition integrity 8-14
@pytest.mark.parametrize("alloc,alpha", [("iid", None), ("dirichlet", 0.5), ("dirichlet", 0.1)])
def test_d08_to_d12_sample_ids_through_the_real_reader(tmp_path, restore_loader, alloc, alpha):
    _, order, a = tiny_protocol(str(tmp_path), alloc, alpha)
    ids = load_ids()
    owner = {}
    for (k, t), items in ids.items():
        own = [(c, r) for c, r, _ in items]
        assert len(own) == len(set(own))  # d08 no duplicate within a client
        assert all(c == lab for c, _, lab in items)  # d12 labels match the source class
        for sid in own:
            assert sid not in owner  # d09 no duplicate across clients (and tasks)
            owner[sid] = k
            assert a[sid[0], sid[1]] == k  # rows are exactly the manifest's
    assert set(owner) == {(c, r) for c in range(Cn) for r in range(NTR)}  # d10 none missing, none unexpected
    for c in range(Cn):  # d11 exact per-class conservation
        assert sum(1 for (cc, _) in owner if cc == c) == NTR


def test_d13_d14_source_split_provenance_and_isolation(tmp_path, restore_loader):
    tiny_protocol(str(tmp_path), alpha=0.1)
    train = {(c, r) for items in load_ids(True).values() for c, r, _ in items}
    test = {(c, r) for items in load_ids(False).values() for c, r, _ in items}
    assert all(r < NTR for _, r in train)  # training rows only from the training range
    assert test == {(c, r) for c in range(Cn) for r in range(TRAIN_ROWS, TRAIN_ROWS + TEST_ROWS)}  # every test row once
    cal = {(c, r) for c in range(Cn) for r in range(NTR, TRAIN_ROWS)}
    assert not (train & test) and not (train & cal) and not (test & cal)


# ===================================================================== IID 15-20
def test_d15_iid_does_not_replicate():
    _, a, _ = G.build(20, 10, 5, 4500, "iid", None, 0, "shared")
    counts = AUD.counts_matrix(a, 20)
    assert counts.sum() == 45000 and (counts == 225).all()  # 1/K of each class, not a copy of the dataset


@pytest.mark.parametrize("n", [4500, 450, 817])
def test_d16_d17_balanced_iid_and_remainder_preserved(n):
    _, a, _ = G.build(20, 100 if n != 4500 else 10, 5, n, "iid", None, 0, "shared")
    counts = AUD.counts_matrix(a, 20)
    assert (counts.sum(0) == n).all()
    assert (counts.max(0) - counts.min(0) <= 1).all()


def test_d18_iid_local_label_distribution():
    for n, C in ((4500, 10), (450, 100), (817, 100)):
        order, a, _ = G.build(20, C, 5, n, "iid", None, 0, "shared")
        counts = AUD.counts_matrix(a, 20)
        for t in range(5):
            st = AUD.task_stats(counts[:, order[0][t * (C // 5):(t + 1) * (C // 5)]])
            assert st["tv_max"] == 0.0 and st["empty_clients"] == 0  # every client mirrors the task distribution
    # documented property of np.array_split: the remainder goes to the low-index clients for every class
    counts = AUD.counts_matrix(G.build(20, 100, 5, 450, "iid", None, 0, "shared")[1], 20)
    assert (counts[:10] == 23).all() and (counts[10:] == 22).all()


def test_d19_iid_reproducible():
    a1, a2 = (G.build(20, 10, 5, 4500, "iid", None, 3, "shared")[2] for _ in range(2))
    assert a1["sha256_train_assign"] == a2["sha256_train_assign"]


def test_d20_seed_changes_ownership_order_uses_its_own_stream():
    m0, m1 = (G.build(20, 10, 5, 4500, "iid", None, s, "shared") for s in (0, 1))
    assert m0[2]["sha256_train_assign"] != m1[2]["sha256_train_assign"]
    for s in (0, 1, 2):  # the order is stream 0 of the seed only: allocation can never change it
        expect = np.random.default_rng([s, 0]).permutation(10)
        assert (G.build(20, 10, 5, 4500, "dirichlet", 0.1, s, "shared")[0][0] == expect).all()


# ===================================================================== non-IID 21-34
class _Spy:
    """Wraps numpy Generators created by build() and records every dirichlet call."""

    def __init__(self, monkeypatch):
        self.created, self.calls = [], []
        real = np.random.default_rng
        spy = self

        class Wrapped:
            def __init__(self, seed):
                self._g = real(seed)
                spy.created.append(seed)

            def dirichlet(self, alpha, size=None):
                p = self._g.dirichlet(alpha, size)
                spy.calls.append((np.array(alpha), p))
                return p

            def __getattr__(self, name):
                return getattr(self._g, name)

        monkeypatch.setattr(G.np.random, "default_rng", Wrapped)


def test_d21_d22_d26_d27_alpha_axis_classwise_no_reset(monkeypatch):
    spy = _Spy(monkeypatch)
    _, a, _ = G.build(20, 10, 5, 4500, "dirichlet", 0.1, 0, "shared")
    assert len(spy.created) == 3  # one generator per stream, created once: no reseeding inside the class loop
    assert len(spy.calls) == 10  # d26 one draw per class
    for alpha, p in spy.calls:
        assert alpha.shape == (20,) and np.allclose(alpha, 0.1)  # d21 configured alpha, d22 K-dim (over clients)
        assert p.shape == (20,)
    assert len({tuple(np.round(p, 12)) for _, p in spy.calls}) == 10  # d27 distinct per class


def test_d21_alpha_reaches_the_partition_from_the_configs():
    for proto, alpha in (("dir05", 0.5), ("dir01", 0.1), ("iid", None)):
        sp = AUD.spec("cifar10", proto)
        assert sp["alpha"] == alpha and sp["allocation"] == ("iid" if alpha is None else "dirichlet")
        cfg = AUD.effective("cifar10", proto, 0)
        assert cfg["protocol"] == proto  # the runtime rebuilds the arrays from configs/protocols/<proto>.yaml


def test_d23_proportions_nonnegative_and_sum_to_one():
    rng = np.random.default_rng([0, 2])
    for alpha in (0.1, 0.5):
        P_ = np.stack([rng.dirichlet(alpha * np.ones(20)) for _ in range(2000)])
        assert (P_ >= 0).all() and np.allclose(P_.sum(1), 1.0, atol=1e-12)


def test_d24_d25_largest_remainder_allocation():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p, n = rng.dirichlet(rng.uniform(0.05, 2) * np.ones(20)), int(rng.integers(1, 5000))
        c = G.largest_remainder_counts(p, n)
        raw = p * n
        assert c.sum() == n and (c >= 0).all() and (np.abs(c - raw) < 1).all()
        frac, extra = raw - np.floor(raw), c - np.floor(raw)
        if 0 < extra.sum() < 20:  # every client given +1 has a fractional part >= every client that was not
            assert frac[extra == 1].min() >= frac[extra == 0].max() - 1e-12


def test_d28_raw_dirichlet_moments():
    for alpha in (0.5, 0.1):
        r = AUD.mc_raw(alpha, n=5000, seed=99)
        assert max(abs(v) for v in r["z"].values()) < 5 and r["z_mean_components_max"] < 5
        assert r["sum_to_one_max_err"] < 1e-12 and r["min_value"] >= 0


def test_d29_effective_partition_statistics():
    for alpha in (0.5, 0.1):
        r = AUD.mc_effective(alpha, 450, classes=1500, seed=5)
        assert r["within"] and r["conserved"] and r["identical_class_allocations"] == 0
        assert r["K_eff_mean"] > r["one_over_EH"]  # Jensen: E[1/H] >= 1/E[H]; never substitute one for the other


def test_d30_alpha_specific_cache_identity():
    for ds in ("cifar10", "cifar100", "imagenet100_64"):
        for seed in (0, 1, 2):
            pins = {p: {v[2] for v in AUD.pins(ds, p, seed).values()} for p in AUD.PROTOCOLS}
            assert all(len(v) == 1 for v in pins.values()) and len(set().union(*pins.values())) == 3


def test_d31_d32_empty_local_class_and_empty_client_task(tmp_path, restore_loader):
    a = np.zeros((Cn, NTR), np.int64)  # client 0 owns everything except 3 rows of class 0
    a[0, :3] = 1  # client 1: 3 rows of class 0, none of class 0's task partner; clients 2-3 empty everywhere
    _, order, _ = tiny_protocol(str(tmp_path), assign=a)
    d = DU.read_client_data("CIFAR10", 2, task=0, classes_per_task=2)
    assert len(d) == 0 and tuple(d.X.shape) == (0, 3, 32, 32)  # d32 empty shard: no error, no foreign rows
    t = next(t for t in range(T) if 0 in task_classes(order, t))
    d1 = DU.read_client_data("CIFAR10", 1, task=t, classes_per_task=2)
    assert d1.Y.tolist() == [0, 0, 0]  # d31 empty local class skipped, the class itself stays in the task


def test_d33_d34_no_conditioning_rebalancing_or_duplication(monkeypatch):
    spy = _Spy(monkeypatch)
    _, a, meta = G.build(20, 10, 5, 4500, "dirichlet", 0.1, 0, "shared")
    counts = AUD.counts_matrix(a, 20)
    for c, (_, p) in enumerate(spy.calls):  # realised counts are exactly the rounding of the single draw
        assert (counts[:, c] == G.largest_remainder_counts(p, 4500)).all()
    assert meta["measured"]["min_client_task_samples"] == 0  # empty client-tasks survive: no minimum-size policy
    assert ((a >= 0) & (a < 20)).all()  # one owner per sample


# ===================================================================== FedDMS memory 35-46 (new ones only)
def test_d35_task_zero_memory_is_empty():
    c = make_client(task=0, retained=(), current=(0, 1))
    assert c.memory.occupied() == 0 and c.retained() == [] and c._replay_batch(8, 0) == (None, None)


def test_d37_assignment_only_at_task_boundaries():
    src = open(os.path.join(REPO, "system/flcore/servers/server_feddms_v2.py")).read()
    callers = [ln for ln in src.splitlines() if "update_memory(" in ln and "def update_memory" not in ln]
    assert len(callers) == 1 and "server_boundary_step" in src.split("update_memory(task)")[0].rsplit("def ", 1)[1]
    c = make_client(task=1, retained=(0, 1), current=(2, 3))
    with pytest.raises(ResurrectionError):  # candidates can be staged only for the task that is closing
        c.stage_candidates(0)


def test_d38_assigned_only_replay():
    c = make_client(task=2, retained=(0,), current=(4, 5))
    c.old_classes = [0, 1, 2, 3]  # classes 1-3 are historical but not assigned to this client
    c.memory.start_round(0)
    _, y = c._replay_batch(64, 0)
    assert set(y.tolist()) == {0}


def test_d43_no_foreign_rows(tmp_path):
    c = make_client(task=0, retained=(), current=(0,), n=4)
    a = np.ones((6, 16), np.int64)  # every row of class 0 belongs to client 1, not to this client (id 0)
    c.train_assign, c.args.num_clients = a, 2
    with pytest.raises(AssertionError, match="do not match train_assign"):
        c.row_ids()


def test_d44_d45_stewardship_eligibility_and_insufficient_redundancy():
    avail = {0: {0: 5, 1: 0}, 1: {0: 3, 1: 0}, 2: {0: 0, 1: 2}, 3: {0: 0, 1: 0}}  # class 1: one holder; class 2: none
    out = A.solve("random", avail, [0, 1, 2], {k: 10 for k in avail}, q=2, m_min=1, seed=0)
    for k, S in out["assign"].items():
        assert all(avail[k].get(c, 0) >= 1 for c in S)  # never a steward without legitimate exemplars
    assert out["report"]["uncoverable_classes"] == [2] and set(out["report"]["below_redundancy"]) >= {1, 2}
    assert all(m <= avail[k][c] for k, al in out["alloc"].items() for c, m in al.items())  # nothing fabricated


# ===================================================================== preprocessing / reconstruction 47-52
def test_d47_d48_representation_and_single_normalisation(tmp_path, restore_loader):
    tiny_protocol(str(tmp_path))
    d = DU.read_client_data("CIFAR10", 0, task=0, classes_per_task=2, train=False)
    assert d.X.dtype == torch.float32 and tuple(d.X.shape[1:]) == (3, 32, 32) and 0 <= float(d.X.min())
    assert float(d.X.max()) <= 1
    x = torch.rand(3, 32, 32)
    x = torch.round(x * 255) / 255  # source pixels are k/255 (prepare_*_classes.py), exact through PIL uint8
    mean, std = DU.PROTOCOL_DATASETS["CIFAR10"]["mean"], DU.PROTOCOL_DATASETS["CIFAR10"]["std"]
    ref = (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]
    out = DU.PROTOCOL_DATASETS["CIFAR10"]["transforms"][1](x)
    assert float((out - ref).abs().max()) < 1e-5  # normalised exactly once


def test_d49_preprocessing_independent_of_protocol(tmp_path, restore_loader):
    reps = []
    for alloc, alpha in (("iid", None), ("dirichlet", 0.1)):
        tiny_protocol(str(tmp_path), alloc, alpha)
        d = DU.read_client_data("CIFAR10", 0, task=0, classes_per_task=2, train=False)  # test shards: same rows
        reps.append(torch.stack([d[i][0] for i in range(len(d))]))
    assert torch.equal(reps[0], reps[1])


def test_d50_d51_reconstruction_uses_memory_and_current_rows_only(monkeypatch):
    c = make_client(task=1, retained=(0, 1), current=(2, 3), n=8)
    seen = []
    monkeypatch.setattr(type(c), "_features", lambda self, model, rows: seen.append(rows.clone()) or
                        torch.ones(len(rows), 3, dtype=torch.float64))
    stats = c.reconstruction_term(c.model).stats()
    used = torch.cat(seen)
    allowed = torch.cat([c.memory.x[k] for k in c.memory.classes()] + [c.train_data.X])
    assert all(any(torch.equal(u, a) for a in allowed) for u in used)
    expect = {**c.memory.counts(), **{k: int((c.train_data.Y == k).sum()) for k in (2, 3)}}
    assert {k: v[0] for k, v in stats.items()} == expect  # N_k,c = actual reconstruction rows per class


# ===================================================================== evaluation / reproducibility 53-62
def test_d54_nonconsecutive_class_ids():
    z = torch.randn(4, 10)
    y = torch.tensor([7, 3, 3, 7])
    ref = torch.nn.functional.cross_entropy(z[:, [7, 3]], torch.tensor([0, 1, 1, 0]))
    assert torch.allclose(masked_ce(z, y, [7, 3]), ref)  # local index 0 = global class 7, semantics kept


def _toy_evaluator(tmp):
    data = {0: (torch.eye(4)[:2], torch.tensor([7, 3])), 1: (torch.eye(4)[2:], torch.tensor([1, 5]))}

    class M(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(len(x), 10)
            out[:, 1] = 5.0  # the unseen future class 1 has the largest logit
            out[:, 7], out[:, 3] = x[:, 0] * 3, x[:, 1] * 3
            return out
    read = lambda k, task, train: list(zip(*data[task]))
    return GlobalEvaluator(read, 1, 2, 2, 1, "cpu", tmp), M()


def test_d55_d56_seen_masked_global_evaluation(tmp_path):
    ev, m = _toy_evaluator(str(tmp_path))
    r = ev.evaluate(m, "post", 0, 0)
    assert r["acc"][0] == 0.0  # all-output argmax is captured by the unseen class
    assert r["acc_seen_masked"] == [1.0] and r["seen_avg_masked"] == 1.0  # unseen classes excluded
    r = ev.evaluate(m, "post", 1, 1)
    assert len(r["acc_seen_masked"]) == 2  # every seen task slot evaluated
    assert ev.summary()["final_average_accuracy_seen_masked"] == pytest.approx(np.mean(r["acc_seen_masked"]))
    assert os.path.isfile(tmp_path / "global_acc_matrix_post_seen_masked.csv")
    # v2's own evaluator: same masking rule
    rec = DG.eval_metrics(m, [(torch.eye(4)[:2], torch.tensor([7, 3]))], [3, 7], [], "cpu")
    assert rec["task_acc_seen"] == [1.0] and rec["task_acc_all"] == [0.0]


def test_d59_protocol_rng_streams_isolated():
    state = np.random.get_state()
    torch_state = torch.get_rng_state()
    G.build(20, 10, 5, 4500, "dirichlet", 0.5, 0, "shared")
    assert torch.equal(torch.get_rng_state(), torch_state)  # partition generation consumes no training RNG
    assert all((a == b).all() if isinstance(a, np.ndarray) else a == b for a, b in zip(state, np.random.get_state()))


def test_d60_every_method_uses_the_same_manifest():
    for ds in AUD.DATASETS:
        for p in AUD.PROTOCOLS:
            for s in AUD.SEEDS:
                pins = AUD.pins(ds, p, s)
                assert len(pins) >= 20 and len(set(pins.values())) == 1
    import feddms_v2_launch as V  # v2 cells inherit the A01 protocol fields unchanged
    for cell in ("G00", "V2-A11", "V2-R21", "FedDMS-v2-Full"):
        cfg = V.v2_config(cell, "cifar10", "dir01", 0, 50, 0.5)
        a01 = AUD.effective("cifar10", "dir01", 0)
        assert all(cfg[k] == a01[k] for k in ("protocol", "protocol_sha256_class_order",
                                              "protocol_sha256_train_assign", "data_dir", "required_n_train"))


def test_d61_manifest_checksum_is_enforced(tmp_path):
    proto = tmp_path / "p"
    proto.mkdir()
    order, a, meta = G.build(4, 4, 2, 6, "iid", None, 0, "shared")
    np.save(proto / "class_order.npy", order)
    np.save(proto / "train_assign.npy", a)
    (proto / "protocol.json").write_text(json.dumps(meta))
    args = types.SimpleNamespace(cifar_data_mode="partitioned_normalized", join_ratio=1.0, random_join_ratio=False,
                                 client_drop_rate=0.0, protocol_dir=str(proto), num_clients=4, num_tasks=2,
                                 num_classes=4, cpt=2, required_n_train=6, dataset="CIFAR10", nz=None,
                                 protocol_sha256_class_order=meta["sha256_class_order"],
                                 protocol_sha256_train_assign=meta["sha256_train_assign"])
    PR.validate(args, PR.COMMON_SWITCHES, legacy=True)
    a[0, 0] = (a[0, 0] + 1) % 4  # one sample moved to another client
    np.save(proto / "train_assign.npy", a)
    with pytest.raises(PR.ProtocolError, match="does not match"):
        PR.validate(args, PR.COMMON_SWITCHES, legacy=True)
    # real runs: no files; the arrays are rebuilt from configs/protocols and must equal the config pins
    cfg = types.SimpleNamespace(**AUD.effective("cifar10", "dir01", 0))
    PR.validate(cfg, sorted(vars(cfg)), legacy=True)
    cfg.protocol_sha256_train_assign = "0" * 64
    with pytest.raises(PR.ProtocolError, match="!= pinned"):
        PR.validate(cfg, sorted(vars(cfg)), legacy=True)
    cfg = types.SimpleNamespace(**dict(AUD.effective("cifar10", "dir01", 0), protocol="dir05"))  # alpha swapped
    with pytest.raises(PR.ProtocolError, match="!= pinned"):
        PR.validate(cfg, sorted(vars(cfg)), legacy=True)


def test_d32b_shared_loaders_accept_empty_shards(tmp_path, restore_loader):
    # Codex data review: the base and GenReplay loaders built a shuffled sampler over 0 rows (ValueError) for every
    # comparison method on CIFAR-10 Dir 0.1 (e.g. seed 0 client 0 task 2). Non-empty shards are unchanged.
    from flcore.clients.clientbase import Client
    from flcore.clients.client_genreplay import clientGenReplay
    a = np.zeros((Cn, NTR), np.int64)
    tiny_protocol(str(tmp_path), assign=a)  # clients 1-3 own nothing
    c = object.__new__(Client)
    c.args, c.id, c.batch_size = types.SimpleNamespace(dataset="CIFAR10", cpt=2), 1, 4
    assert len(c.load_train_data(0)) == 0 and list(c.load_train_data(0)) == []
    c.id = 0
    assert c.load_train_data(0).sampler.__class__.__name__ == "RandomSampler"  # non-empty: still shuffled
    g = object.__new__(clientGenReplay)
    g.args, g.batch_size = types.SimpleNamespace(local_num_workers=0), 4
    assert list(g._loader(DU.Transform_dataset(torch.zeros(0, 3, 32, 32), torch.zeros(0), None))) == []


def test_d61b_launch_refuses_changed_class_files(tmp_path, monkeypatch):
    import feddms_launch as L
    root = tmp_path / "data"
    root.mkdir()
    for c in range(2):
        np.save(root / f"{c}.npy", np.zeros((3, 1), np.float32) + c)
    man = {"files": {f"{c}.npy": L.sha256_file(str(root / f"{c}.npy")) for c in range(2)}}
    (root / "MANIFEST.json").write_text(json.dumps(man))
    rec = {"root": str(root), "manifest_sha256": L.sha256_file(str(root / "MANIFEST.json")), "num_classes": 2}
    monkeypatch.setitem(L.M.DATASETS, "toy", {"record": rec})
    assert L.check_data("toy") is None
    np.save(root / "1.npy", np.ones((3, 1), np.float32) * 7)  # same name, same manifest, different pixels
    assert "differ from MANIFEST.json" in L.check_data("toy")
