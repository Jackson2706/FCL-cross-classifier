"""FedDMS probes and head projections: known answers, torch vs Clarabel, Phase-I certificate."""

import math

import pytest
import torch
import feddms_fixtures  # noqa: F401  (puts system/ on sys.path)
from flcore.feddms import probes as P
from flcore.feddms.projection import (FEASIBLE, apply_delta, augment, coverage_fp32, head_matrix, solve_kl,
                                      solve_margin, spectrum)


def random_problem(seed, C=8, D=6, N=10):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(C, D + 1, generator=g, dtype=torch.float64)
    H = augment(torch.randn(N, D, generator=g, dtype=torch.float64))
    y = torch.randint(C, (N,), generator=g)
    gam = torch.rand(N, generator=g, dtype=torch.float64) * 2 + 0.01
    return W, H, y, gam


# ---------------------------------------------------------------- probes
def test_gamma_kappa_validity_known_answers():
    a, b = torch.tensor([0.6], dtype=torch.float64), torch.tensor([0.3], dtype=torch.float64)
    g, floor = P.gamma(a, b, rho=0.5)
    assert float(g) == pytest.approx(0.5 * math.log(2)) and floor == 0
    _, floor = P.gamma(torch.tensor([0.5000001]).double(), torch.tensor([0.4999999]).double())
    assert floor == 1  # clipped at 0.01
    k = float(P.kappa(a, b))
    assert k == pytest.approx(0.6 * math.log(1.2 / 0.9) + 0.3 * math.log(0.6 / 0.9))
    p = torch.tensor([[0.5, 0.5, 0.0], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1]], dtype=torch.float64)
    assert P.validity(p, torch.tensor([0, 0, 0])).tolist() == [False, True, False]  # a - b >= 1e-6 required


def test_kappa_barrier_keeps_top1():
    """KL(t || q) < kappa(t) implies argmax q = argmax t (spot check on random q near the barrier)."""
    g = torch.Generator().manual_seed(0)
    t = torch.tensor([0.55, 0.35, 0.10], dtype=torch.float64)
    kap = float(P.kappa(t[:1], t[1:2]))
    for _ in range(2000):
        q = torch.softmax(torch.log(t) + 0.8 * torch.randn(3, generator=g, dtype=torch.float64), 0)
        if float((t * (t / q).log()).sum()) < kap:
            assert int(q.argmax()) == 0


def test_probe_bank_freeze_and_targets_are_deterministic_and_eligibility_masked():
    class Gen(torch.nn.Module):
        def forward(self, z, y):
            return z[:, :12].view(len(z), 3, 2, 2) + y.view(-1, 1, 1, 1).float()

    class Net(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            torch.manual_seed(seed)
            self.f = torch.nn.Linear(12, 4)

        def forward(self, x):
            return self.f(x.flatten(1)) * 10

    x1, y1 = P.freeze_probes(Gen(), [2, 1], task=0, seed=3, nz=16, device="cpu", per_class=5)
    x2, _ = P.freeze_probes(Gen(), [1, 2], task=0, seed=3, nz=16, device="cpu", per_class=5)
    assert torch.equal(x1, x2) and y1.tolist() == [1] * 5 + [2] * 5
    bank = P.ProbeBank(num_clients=3, num_classes=4)
    log = bank.add(x1, y1, task=0, uploads={0: Net(0), 1: Net(1), 2: Net(2)}, eligible_of={1: {0, 1}, 2: {1}},
                   device="cpu")
    assert not bank.eligible[2].any() and not bank.eligible[0, 5:].any() and bank.eligible[1].all()
    assert (bank.valid <= bank.eligible).all()
    assert torch.allclose(bank.T[bank.eligible].sum(-1), torch.ones(int(bank.eligible.sum())), atol=1e-6)
    assert log["probes"] == 10 and len(log["images_sha256"]) == 64
    Tbar, ok = bank.barycenter()
    # a mean of strictly correct targets is strictly correct: every covered probe keeps a barycenter,
    # including those some clients are ineligible for (their T rows are zero)
    assert torch.equal(ok, bank.valid.any(0)) and torch.isfinite(Tbar[ok]).all()


# ------------------------------------------------------------- projections
def test_margin_known_answer():
    W = torch.zeros(2, 1, dtype=torch.float64)
    H = torch.ones(1, 1, dtype=torch.float64)
    r = solve_margin(W, H, torch.tensor([0]), torch.tensor([1.0], dtype=torch.float64))
    assert r["label"] == FEASIBLE
    assert torch.allclose(r["delta"], torch.tensor([[0.5], [-0.5]], dtype=torch.float64))
    assert r["cost"] == pytest.approx(0.25)


def test_margin_already_satisfied_gives_zero():
    W, H, y, g = random_problem(1)
    first = solve_margin(W, H, y, g)
    again = solve_margin(W + first["delta"] + 0, H, y, g * 0.5)  # the corrected head satisfies weaker margins
    assert again["label"] == FEASIBLE and float(again["delta"].abs().max()) == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_margin_matches_clarabel(seed):
    from flcore.feddms.projection_offline import solve_margin_cvx
    W, H, y, g = random_problem(seed)
    r = solve_margin(W, H, y, g)
    ref = solve_margin_cvx(W, H, y, g)
    assert r["label"] == FEASIBLE, r["verify"]
    assert ref["status"] == "optimal"
    assert r["cost"] == pytest.approx(ref["cost"], rel=1e-6)
    assert torch.allclose(r["delta"], ref["delta"], atol=1e-5)
    v = r["verify"]
    assert v["max_violation"] <= 1e-8 and v["gap"] <= 1e-8 and v["complementarity"] <= 1e-8


def test_margin_constraint_generation_adds_missed_competitors():
    W, H, y, g = random_problem(5, C=20, D=30, N=12)
    r = solve_margin(W, H, y, g * 3, top_m=1)
    assert r["label"] == FEASIBLE and r["rounds"] >= 1
    assert r["working_set"] >= 12


@pytest.mark.parametrize("seed", [0, 3])
def test_kl_matches_clarabel_and_keeps_top1(seed):
    from flcore.feddms.projection_offline import solve_kl_cvx
    W, H, y, _ = random_problem(seed, C=5, D=6, N=6)
    g = torch.Generator().manual_seed(seed)
    T = torch.softmax(torch.randn(6, 5, generator=g, dtype=torch.float64) * 2, 1)
    T = T[P.validity(T, T.argmax(1))]
    H = H[: len(T)]
    a, b, _ = P.top_and_competitor(T, T.argmax(1))
    bound = 0.5 * P.kappa(a, b)
    r = solve_kl(W, H, T, bound)
    ref = solve_kl_cvx(W, H, T, bound)
    assert r["label"] == FEASIBLE, r["verify"]
    assert r["cost"] == pytest.approx(ref["cost"], rel=1e-4, abs=1e-8)
    assert bool(((H @ (W + r["delta"]).T).argmax(1) == T.argmax(1)).all())


def test_phase1_certificate_feasible_and_infeasible():
    from flcore.feddms.projection_offline import phase1_margin
    W, H, y, g = random_problem(0, C=4, D=3, N=5)
    R = 10 * float(W.norm())
    assert phase1_margin(W, H, y, g, R)["label"] == "FEASIBLE"
    # the same feature with two different labels cannot have both margins positive
    H2 = torch.cat([H[:1], H[:1]])
    bad = phase1_margin(W, H2, torch.tensor([0, 1]), torch.tensor([1.0, 1.0], dtype=torch.float64), R)
    assert bad["label"] == "INFEASIBLE_WITHIN_R" and bad["certificate_bound"] > 1e-6


def test_apply_delta_in_place_keeps_parameters_and_coverage():
    lin = torch.nn.Linear(3, 4)
    w_id, b_id = id(lin.weight), id(lin.bias)
    feats = torch.randn(6, 3)
    y = torch.randint(4, (6,))
    W = head_matrix(lin)
    r = solve_margin(W, augment(feats), y, torch.full((6,), 0.1, dtype=torch.float64))
    apply_delta(lin, r["delta"])
    assert id(lin.weight) == w_id and id(lin.bias) == b_id
    assert coverage_fp32(lin, feats, y) == 1.0
    s = spectrum(augment(feats))
    assert s["rank"]["0.001"] == 4
