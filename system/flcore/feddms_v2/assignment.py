"""Stewardship assignment (FedDMS v2, docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §3).

Given availability n[k][c] (eligible real exemplars client k could keep), per-client class budgets B_k,
a redundancy target q and m_min, choose S_k (the classes client k retains):

  eligible:   c in S_k  =>  n[k][c] >= m_min                         (no resurrection of evicted data)
  fill:       |S_k| = B'_k = min(B_k, #eligible classes of k)          (concentration policies)
  Phase I  (lexicographic, exact):  max  sum_c min(s_c, 1)   (coverage)
                                    then sum_c min(s_c, q)   (redundancy)
                                    then sum_c min(s_c, q_bal), q_bal = floor(sum_k B'_k / #coverable classes)
                                                              (balance; the same for every policy)
  Phase II (among Phase-I optima):  min  sum_k [ sum_{c in S_k} u[k][c] + sum_{c<c' in S_k} p[k][c,c'] ]
                                    + a deterministic tie-break (1e-9 x rank of (k, c))

Policies: U = every eligible class (no B, no solver); R = the same two-phase solver with seeded random unary
costs (a uniformly random Phase-I-optimal assignment: a strong feasible control); O = the solver with the
clients' conflict summaries (unary + pairwise restricted-projection costs, client.py).

Solvers: ``exact`` = MILP (scipy/HiGHS) for every tier and Phase II (status + MIP gap reported);
``heuristic`` = exact Phase I, unary-exact Phase II, then pairwise local search that keeps the Phase-I values
(labelled HEURISTIC; no optimality claim); ``bruteforce`` = enumeration, for tiny instances (tests, reference).
Exemplar counts m[k][c] then split M_k equally over S_k (largest remainder, capped by n, leftover re-spread).
"""

import itertools
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

TIE_EPS = 1e-9


def class_budget(n_classes, fraction):
    """B = max(1, ceil(fraction * C_old)); fraction 0.5 = the initial ~2x concentration."""
    if not 0 < float(fraction) <= 1:
        raise ValueError("concentration fraction must be in (0, 1]")
    return max(1, math.ceil(float(fraction) * int(n_classes) - 1e-12))


def eligible(avail, m_min):
    return {k: sorted(c for c, n in a.items() if n >= m_min) for k, a in avail.items()}


def phase1_values(assign, classes, q, q_bal):
    s = {c: sum(c in S for S in assign.values()) for c in classes}
    return (sum(min(v, 1) for v in s.values()), sum(min(v, q) for v in s.values()),
            sum(min(v, q_bal) for v in s.values())), s


def phase2_cost(assign, unary, pair):
    total = 0.0
    for k, S in assign.items():
        total += sum(unary.get(k, {}).get(c, 0.0) for c in S)
        for a, b in itertools.combinations(sorted(S), 2):
            total += pair.get(k, {}).get((a, b), 0.0)
    return total


def _tiebreak(ks, cs):
    n = max(1, len(ks) * len(cs))
    return {(k, c): TIE_EPS * (i * len(cs) + j) / n for i, k in enumerate(ks) for j, c in enumerate(cs)}


# ------------------------------------------------------------------ MILP
class _Model:
    def __init__(self, elig, budget, classes, q, q_bal, unary, pair):
        self.elig, self.budget, self.classes, self.q, self.q_bal = elig, budget, classes, q, q_bal
        self.z = [(k, c) for k in sorted(elig) for c in elig[k]]
        self.zi = {e: i for i, e in enumerate(self.z)}
        nz, C = len(self.z), len(classes)
        self.t = {tier: [nz + tier * C + j for j in range(C)] for tier in range(3)}
        self.pairs = [(k, a, b, pair[k][(a, b)]) for k in sorted(elig) for a, b in itertools.combinations(elig[k], 2)
                      if pair.get(k, {}).get((a, b), 0.0) != 0.0]
        self.y0 = nz + 3 * C
        self.n = self.y0 + len(self.pairs)
        rows, lo, hi = [], [], []

        def add(coefs, l, h):
            r = np.zeros(self.n)
            for i, v in coefs:
                r[i] += v
            rows.append(r), lo.append(l), hi.append(h)

        for k in sorted(elig):  # fill
            add([(self.zi[(k, c)], 1.0) for c in elig[k]], budget[k], budget[k])
        for j, c in enumerate(classes):  # t_tier <= s_c
            members = [self.zi[(k, c)] for k in sorted(elig) if c in elig[k]]
            for tier in range(3):
                add([(self.t[tier][j], 1.0)] + [(i, -1.0) for i in members], -np.inf, 0.0)
        for p, (k, a, b, v) in enumerate(self.pairs):  # y = z_a * z_b (exact at the optimum, sign-dependent side)
            y, za, zb = self.y0 + p, self.zi[(k, a)], self.zi[(k, b)]
            if v > 0:
                add([(y, 1.0), (za, -1.0), (zb, -1.0)], -1.0, np.inf)
            else:
                add([(y, 1.0), (za, -1.0)], -np.inf, 0.0)
                add([(y, 1.0), (zb, -1.0)], -np.inf, 0.0)
        self.A, self.lo, self.hi = np.array(rows), np.array(lo), np.array(hi)
        caps = [1.0, float(q), float(q_bal)]
        ub = np.ones(self.n)
        for tier in range(3):
            ub[self.t[tier]] = caps[tier]
        self.bounds = Bounds(np.zeros(self.n), ub)
        self.integrality = np.zeros(self.n)
        self.integrality[:nz] = 1
        self.unary = unary

    def solve(self, c, extra):
        cons = [LinearConstraint(self.A, self.lo, self.hi)] + extra
        res = milp(c=c, constraints=cons, bounds=self.bounds, integrality=self.integrality,
                   options={"disp": False, "mip_rel_gap": 0.0})
        return res

    def tier_objective(self, tier):
        c = np.zeros(self.n)
        c[self.t[tier]] = -1.0
        return c

    def tier_floor(self, tier, value):
        r = np.zeros(self.n)
        r[self.t[tier]] = 1.0
        return LinearConstraint(r[None, :], value - 0.5, np.inf)

    def phase2_objective(self, tie):
        c = np.zeros(self.n)
        for (k, cl), i in self.zi.items():
            c[i] = self.unary.get(k, {}).get(cl, 0.0) + tie[(k, cl)]
        for p, (_, _, _, v) in enumerate(self.pairs):
            c[self.y0 + p] = v
        return c

    def decode(self, x):
        assign = {k: [] for k in self.elig}
        for (k, c), i in self.zi.items():
            if x[i] > 0.5:
                assign[k].append(c)
        return {k: sorted(v) for k, v in assign.items()}


def _milp_lex(model, tie):
    tiers, extra, statuses, gaps = [], [], [], []
    for tier in range(3):
        res = model.solve(model.tier_objective(tier), extra)
        if res.status != 0:
            return None, {"status": f"MILP_FAILED_phase1_tier{tier}", "message": res.message}
        v = round(-res.fun)
        tiers.append(v)
        extra.append(model.tier_floor(tier, v))
        statuses.append(res.status), gaps.append(getattr(res, "mip_gap", None))
    res = model.solve(model.phase2_objective(tie), extra)
    if res.status != 0:
        return None, {"status": "MILP_FAILED_phase2", "message": res.message}
    gaps.append(getattr(res, "mip_gap", None))
    return model.decode(res.x), {"status": "OPTIMAL", "phase1_tiers": tiers, "mip_gaps": gaps}


def _local_search(assign, elig, classes, q, q_bal, unary, pair, max_iter=1000):
    """Single swaps inside a client that keep all Phase-I values and lower the Phase-II cost."""
    target, _ = phase1_values(assign, classes, q, q_bal)
    cost = phase2_cost(assign, unary, pair)
    for _ in range(max_iter):
        best = None
        for k in sorted(assign):
            for out in assign[k]:
                for inn in elig[k]:
                    if inn in assign[k]:
                        continue
                    cand = dict(assign)
                    cand[k] = sorted([c for c in assign[k] if c != out] + [inn])
                    if phase1_values(cand, classes, q, q_bal)[0] != target:
                        continue
                    v = phase2_cost(cand, unary, pair)
                    if v < cost - 1e-12 and (best is None or v < best[0]):
                        best = (v, cand)
        if best is None:
            break
        cost, assign = best
    return assign


def _bruteforce(elig, budget, classes, q, q_bal, unary, pair, tie, limit=200000):
    ks = sorted(elig)
    choices = [list(itertools.combinations(elig[k], budget[k])) for k in ks]
    if math.prod(len(c) for c in choices) > limit:
        raise ValueError("instance too large for brute force")
    best = None
    for combo in itertools.product(*choices):
        assign = {k: sorted(S) for k, S in zip(ks, combo)}
        tiers, _ = phase1_values(assign, classes, q, q_bal)
        cost = phase2_cost(assign, unary, pair) + sum(tie[(k, c)] for k, S in assign.items() for c in S)
        key = (tiers, -cost)
        if best is None or key > best[0]:
            best = (key, assign)
    return best[1]


# --------------------------------------------------------------- entry point
def solve(policy, avail, budget_fraction, q, m_min, capacity, unary=None, pair=None, seed=0, boundary=0,
          solver="exact", compare_exact=False):
    """Returns {"assign": {k: [c]}, "alloc": {k: {c: m}}, "report": {...}}. ``avail`` {k: {c: n}};
    ``capacity`` {k: M_k}."""
    t0 = time.perf_counter()
    elig = eligible(avail, m_min)
    classes = sorted({c for a in avail.values() for c in a})
    coverable = sorted({c for v in elig.values() for c in v})
    report = {"policy": policy, "solver": solver, "q": int(q), "m_min": int(m_min), "classes": classes,
              "uncoverable_classes": sorted(set(classes) - set(coverable))}
    unary, pair = dict(unary or {}), dict(pair or {})
    if policy == "U":
        assign = {k: list(v) for k, v in elig.items()}
        budget = {k: len(v) for k, v in elig.items()}
        report["status"] = "NO_SOLVER (uniform: every eligible class)"
    elif policy in ("R", "O"):
        B = class_budget(len(classes), budget_fraction)
        budget = {k: min(B, len(v)) for k, v in elig.items()}
        report["B"] = B
        if policy == "R":
            rng = np.random.default_rng([int(seed), 31337, int(boundary)])
            unary = {k: {c: float(rng.random()) for c in elig[k]} for k in sorted(elig)}
            pair = {}
        q_bal = sum(budget.values()) // max(1, len(coverable))
        report["q_bal"] = int(q_bal)
        tie = _tiebreak(sorted(elig), classes)
        if solver == "bruteforce":
            assign = _bruteforce(elig, budget, classes, q, q_bal, unary, pair, tie)
            report["status"] = "OPTIMAL (enumeration)"
        else:
            model = _Model(elig, budget, classes, q, q_bal, unary, pair if solver == "exact" else {})
            assign, info = _milp_lex(model, tie)
            report.update(info)
            if assign is None:  # deterministic fallback: uniform-coverage greedy, flagged
                assign = {k: list(v[:budget[k]]) for k, v in elig.items()}
                report["fallback"] = "first B eligible classes (MILP failed)"
            elif solver == "heuristic":
                assign = _local_search(assign, elig, classes, q, q_bal, unary, pair)
                report["status"] = "HEURISTIC (exact Phase I, unary-exact Phase II, pairwise local search)"
            if compare_exact and solver == "heuristic":
                ex, _ = _milp_lex(_Model(elig, budget, classes, q, q_bal, unary, pair), tie)
                if ex is not None:
                    report["exact_phase2_cost"] = phase2_cost(ex, unary, pair)
        report["phase2_cost"] = phase2_cost(assign, unary, pair) if policy == "O" else None
        report["random_cost"] = phase2_cost(assign, unary, {}) if policy == "R" else None
        if report.get("exact_phase2_cost") is not None:
            report["optimality_gap"] = report["phase2_cost"] - report["exact_phase2_cost"]
    else:
        raise ValueError(f"unknown assignment policy {policy!r} (U, R, O)")
    q_bal = report.get("q_bal", 0)
    tiers, s = phase1_values(assign, classes, q, q_bal)
    report.update({"phase1_values": {"coverage": tiers[0], "redundancy": tiers[1], "balance": tiers[2]},
                   "stewards_per_class": s, "uncovered_classes": [c for c in classes if s[c] == 0],
                   "below_redundancy": [c for c in classes if s[c] < q],
                   "redundancy_feasible": all(s[c] >= q for c in classes)})
    alloc = {k: split_capacity(assign[k], avail[k], capacity[k], m_min) for k in sorted(assign)}
    report["runtime_s"] = time.perf_counter() - t0
    return {"assign": assign, "alloc": alloc, "report": report}


def split_capacity(S, avail, M, m_min):
    """m[c] for c in S: equal split of M (largest remainder, sorted ids), capped by avail[c]; leftover
    capacity goes to classes with spare availability, in the same order."""
    S = sorted(S)
    if not S:
        return {}
    if M < m_min * len(S):
        raise ValueError(f"capacity {M} cannot hold m_min={m_min} for {len(S)} classes")
    base, extra = divmod(int(M), len(S))
    m = {c: min(base + (i < extra), int(avail[c])) for i, c in enumerate(S)}
    left = int(M) - sum(m.values())
    while left > 0:
        spare = [c for c in S if m[c] < avail[c]]
        if not spare:
            break
        for c in spare:
            if left == 0:
                break
            m[c] += 1
            left -= 1
    if any(v < m_min for v in m.values()):
        raise AssertionError("allocation below m_min")
    return m
