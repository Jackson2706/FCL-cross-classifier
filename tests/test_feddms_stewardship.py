"""Stewardship: min-cost-flow random assignment, conflict-aware search, replay shares."""

import numpy as np
import pytest
import feddms_fixtures  # noqa: F401  (puts system/ on sys.path)
from flcore.feddms import stewardship as S


def toy_valid(seed=0, K=5, N=40, p=0.5):
    rng = np.random.default_rng(seed)
    v = rng.random((K, N)) < p
    v[:, 0] = False  # one unprotected probe
    v[:, 1] = False
    v[2, 1] = True  # one single-holder probe
    return v


def test_random_flow_assigns_each_coverable_probe_once_to_a_valid_holder():
    v = toy_valid()
    owner, log = S.random_flow(v, seed=3)
    assert owner[0] == -1 and owner[1] == 2
    cov = v.any(0)
    assert (owner[cov] >= 0).all() and all(v[owner[i], i] for i in np.nonzero(cov)[0])
    assert log["unprotected"] == int((~cov).sum()) and log["single_holder"] >= 1
    assert sum(log["loads"]) == int(cov.sum())


def test_random_flow_balances_and_is_seeded():
    v = np.ones((4, 40), dtype=bool)
    o1, log = S.random_flow(v, seed=1)
    o2, _ = S.random_flow(v, seed=1)
    o3, _ = S.random_flow(v, seed=2)
    assert np.array_equal(o1, o2) and not np.array_equal(o1, o3)
    assert log["loads"] == [10, 10, 10, 10]  # exact balance is optimal when everyone holds everything


def test_random_flow_matches_brute_force_objective():
    """Convex slot costs: the flow optimum equals the best load vector over all assignments."""
    import itertools
    v = toy_valid(seed=4, K=3, N=7, p=0.7)
    v[:, 0] = v[:, 1] = True
    owner, log = S.random_flow(v, seed=0)
    cover = np.nonzero(v.any(0))[0]
    elig = np.nonzero(v[:, cover].any(1))[0]
    mean = len(cover) / len(elig)
    best = min(sum((np.bincount(a, minlength=3)[elig] - mean) ** 2)
               for a in itertools.product(*[np.nonzero(v[:, i])[0] for i in cover]))
    assert log["load_objective"] == pytest.approx(best)


def test_conflict_search_lowers_cost_keeps_loads_and_rejects_unknown():
    v = np.ones((3, 9), dtype=bool)
    owner, _ = S.random_flow(v, seed=0)
    group = np.arange(9) // 3  # cost is low when each client holds one whole group

    def cost_fn(k, probes):
        return float(len(set(group[list(probes)]))) ** 2, "FEASIBLE"

    new, log = S.conflict_search(v, owner, cost_fn)
    assert log["cost_end"] < log["cost_start"] and log["cost_end"] == pytest.approx(3.0)
    assert sorted(np.bincount(new, minlength=3)) == sorted(np.bincount(owner, minlength=3))
    assert log["stop"] in {"no_improvement", "max_passes"}

    def unknown_fn(k, probes):
        return 0.0, "UNKNOWN"

    same, log = S.conflict_search(v, owner, unknown_fn)
    assert np.array_equal(same, owner) and log["stop"] == "initial_unknown"


def test_conflict_search_candidate_cap_and_determinism():
    v = np.ones((3, 9), dtype=bool)
    owner, _ = S.random_flow(v, seed=0)
    fn = lambda k, p: (float(sum(p)) ** 2, "FEASIBLE")
    a, la = S.conflict_search(v, owner, fn, candidate_cap=2)
    b, lb = S.conflict_search(v, owner, fn, candidate_cap=2)
    assert np.array_equal(a, b) and la["stop"] == "candidate_cap" and la["evaluated"] == 2


def test_replay_weights_follow_assigned_probe_counts():
    O = np.array([[True, True, False, True], [False, False, True, False]])
    cls = np.array([5, 5, 7, 9])
    assert S.replay_weights(O, cls, 0) == {5: 2.0, 9: 1.0}
    assert S.replay_weights(np.zeros_like(O), cls, 1) is None
