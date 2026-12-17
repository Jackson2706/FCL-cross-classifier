"""Stewardship assignment [M1.4]-[M1.8] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §2).

Inputs: availability n[k][c] (int >= 0), the class set to cover (all classes that become historical: classes no
client can hold are still reported), capacities M[k], class caps B[k], redundancy q, m_min >= 1, weights nu.

  eligible        c may be assigned to k only if n[k][c] >= m_min
  effective cap   |S_k| <= Bt_k = min(B_k, floor(M_k / m_min))                       (Codex R1 #3)
  fill [M1.4]     m(S_k): equal split of M_k over S_k, capped by n, leftover re-spread  (``fill``)
  Phase I [M1.6]  zeta* = min sum nu_c zeta_c  s.t. sum_k a_kc + zeta_c >= 1          (coverage)
                  D*    = min sum nu_c xi_c    s.t. sum_k a_kc + xi_c >= q, coverage pinned
  Phase II [M1.7] max J(a) = sum_{k,c} a U_kc f(m_kc(S_k)) - penalty_k(S_k), f(m) = log(1+m)/log(1+M_k),
                  pairwise penalty lambda_I sum_{c<d in S_k} I_k(c,d)  (or a callable, e.g. the dual-QP cost)

Policies: uniform (every eligible class; raises if M_k cannot hold m_min for each), random (seeded random-objective
MILP over the pinned Phase-I set: feasible, reproducible, not uniform over that set), conflict / aggregation
(Phase II with the supplied utility and penalty; solver ``exact`` = enumeration, ``heuristic`` = seeded local search,
a neighbourhood optimum). Every result passes ``verify`` before it is returned; failures raise (no fallback).
"""

import itertools
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

POLICIES = ("uniform", "random", "conflict", "aggregation")
TOL = 1e-9


class AssignmentError(RuntimeError):
    """Solver failure or an assignment that violates a constraint: nothing may be committed."""


def class_budget(n_classes, fraction):
    """B = max(1, ceil(fraction * |C_old|)) (spec §18; fraction 0.5)."""
    if not 0 < float(fraction) <= 1:
        raise ValueError("concentration fraction must be in (0, 1]")
    return max(1, math.ceil(float(fraction) * int(n_classes) - 1e-12))


def fill(S, avail, M, m_min):
    """[M1.4] m[c] for c in S (sorted ids): largest-remainder equal split of M capped by avail[c], leftover
    re-spread one by one in id order over classes with spare availability. S empty -> {}."""
    S = sorted(int(c) for c in S)
    if not S:
        return {}
    if int(M) < int(m_min) * len(S):
        raise AssignmentError(f"capacity {M} cannot hold m_min={m_min} for {len(S)} classes")
    base, extra = divmod(int(M), len(S))
    m = {c: min(base + (i < extra), int(avail[c])) for i, c in enumerate(S)}
    left = int(M) - sum(m.values())
    while left > 0:
        spare = [c for c in S if m[c] < int(avail[c])]
        if not spare:
            break
        for c in spare[:left]:
            m[c] += 1
        left = int(M) - sum(m.values())
    if any(v < int(m_min) for v in m.values()):
        raise AssignmentError(f"fill below m_min: {m}")
    return m


def deficits(assign, classes, q, nu):
    """Realised Phase-I values (zeta, D) and steward counts of an assignment."""
    s = {c: sum(c in S for S in assign.values()) for c in classes}
    zeta = sum(nu.get(c, 1.0) * max(0, 1 - s[c]) for c in classes)
    D = sum(nu.get(c, 1.0) * max(0, q - s[c]) for c in classes)
    return zeta, D, s


def pairwise_penalty(I, lam):
    """penalty_k(S) = lam * sum_{c<d in S} I[k][(c, d)] (missing pairs: 0)."""
    def pen(k, S):
        Ik = I.get(k, {})
        return float(lam) * sum(Ik.get((a, b), Ik.get((b, a), 0.0)) for a, b in itertools.combinations(sorted(S), 2))
    return pen


def client_value(k, S, avail, M, m_min, U, penalty):
    """J_k(S) = sum_{c in S} U[k][c] f(m_c) - penalty(k, S) [M1.7]; requires a feasible fill."""
    if not S:
        return 0.0
    m = fill(S, avail[k], M[k], m_min)
    denom = math.log1p(M[k])
    util = sum(U.get(k, {}).get(c, 0.0) * math.log1p(m[c]) / denom for c in S)
    return util - (penalty(k, S) if penalty else 0.0)


# --------------------------------------------------------------------- Phase I
def _milp(elig, caps, classes, q, nu, c_assign, pinned=None):
    """Variables: a_kc (eligible pairs, binary), zeta_c, xi_c (continuous >= 0). Minimise c_assign . a +
    tier objective. ``pinned`` = (zeta*, D*) adds sum nu zeta <= zeta* and sum nu xi <= D* (tolerance 1e-7)."""
    pairs = [(k, c) for k in sorted(elig) for c in elig[k]]
    P, C = len(pairs), len(classes)
    n = P + 2 * C
    rows, lo, hi = [], [], []

    def add(coefs, l, h):
        r = np.zeros(n)
        for i, v in coefs:
            r[i] += v
        rows.append(r), lo.append(l), hi.append(h)

    for k in sorted(elig):
        idx = [i for i, (kk, _) in enumerate(pairs) if kk == k]
        if idx:
            add([(i, 1.0) for i in idx], -np.inf, caps[k])
    for j, c in enumerate(classes):
        idx = [i for i, (_, cc) in enumerate(pairs) if cc == c]
        add([(i, 1.0) for i in idx] + [(P + j, 1.0)], 1.0, np.inf)          # coverage
        add([(i, 1.0) for i in idx] + [(P + C + j, 1.0)], float(q), np.inf)  # redundancy
    if pinned is not None:
        add([(P + j, nu.get(c, 1.0)) for j, c in enumerate(classes)], -np.inf, pinned[0] + 1e-7)
        add([(P + C + j, nu.get(c, 1.0)) for j, c in enumerate(classes)], -np.inf, pinned[1] + 1e-7)
    integ = np.r_[np.ones(P), np.zeros(2 * C)]
    bounds = Bounds(np.zeros(n), np.r_[np.ones(P), np.full(2 * C, np.inf)])

    def run(obj):
        res = milp(c=obj, constraints=[LinearConstraint(np.array(rows), lo, hi)] if rows else [],
                   integrality=integ, bounds=bounds, options={"disp": False, "mip_rel_gap": 0.0})
        if res.status != 0:
            raise AssignmentError(f"MILP failed: {res.message}")
        return res

    return pairs, add, run, n, P, C


def phase1(elig, caps, classes, q, nu):
    """Exact lexicographic Phase I [M1.6]: (zeta*, D*) and one Phase-I optimal assignment."""
    pairs, add, run, n, P, C = _milp(elig, caps, classes, q, nu, None)
    obj = np.zeros(n)
    obj[P:P + C] = [nu.get(c, 1.0) for c in classes]
    zeta = run(obj).fun
    add([(P + j, nu.get(c, 1.0)) for j, c in enumerate(classes)], -np.inf, zeta + 1e-7)
    obj = np.zeros(n)
    obj[P + C:] = [nu.get(c, 1.0) for c in classes]
    res = run(obj)
    return float(round(zeta, 9)), float(round(res.fun, 9))


def pinned_linear(elig, caps, classes, q, nu, pinned, weights):
    """max sum w_kc a_kc over assignments with Phase-I values pinned (used by random and as heuristic start)."""
    pairs, add, run, n, P, C = _milp(elig, caps, classes, q, nu, None, pinned=pinned)
    obj = np.zeros(n)
    obj[:P] = [-weights.get(k, {}).get(c, 0.0) for k, c in pairs]
    res = run(obj)
    assign = {k: [] for k in elig}
    for (k, c), v in zip(pairs, res.x[:P]):
        if v > 0.5:
            assign[k].append(c)
    return {k: sorted(v) for k, v in assign.items()}


# -------------------------------------------------------------------- Phase II
def _feasible_S(k, S, avail, M, m_min, caps):
    return len(S) <= caps[k] and all(avail[k].get(c, 0) >= m_min for c in S) and M[k] >= m_min * len(S)


def local_search(assign, elig, caps, avail, M, m_min, classes, q, nu, U, penalty, seed, max_moves=10000):
    """Seeded first-improvement local search on J with both Phase-I values pinned [M1.8]. Moves: add / drop / swap
    one class at one client, and the two-client exchange (k: c->d, j: d->c). Returns (assign, accepted_moves)."""
    target = deficits(assign, classes, q, nu)[:2]
    cur = {k: list(S) for k, S in assign.items()}
    val = {k: client_value(k, cur[k], avail, M, m_min, U, penalty) for k in cur}
    rng = np.random.default_rng([int(seed), 4243])
    ks = sorted(cur)
    accepted = 0

    def ok(changed):
        trial = dict(cur)
        trial.update(changed)
        z, D, _ = deficits(trial, classes, q, nu)
        return abs(z - target[0]) < 1e-7 and abs(D - target[1]) < 1e-7

    while accepted < max_moves:
        improved = False
        moves = []
        for k in ks:
            S = set(cur[k])
            out = sorted(S)
            inn = [c for c in elig[k] if c not in S]
            moves += [("add", k, None, c) for c in inn] + [("drop", k, c, None) for c in out]
            moves += [("swap", k, c, d) for c in out for d in inn]
        for i, k in enumerate(ks):
            for j in ks[i + 1:]:
                for c in sorted(set(cur[k]) - set(cur[j])):
                    for d in sorted(set(cur[j]) - set(cur[k])):
                        moves.append(("exchange", (k, j), c, d))
        for mi in rng.permutation(len(moves)):
            kind, k, c, d = moves[mi]
            if kind == "exchange":
                k1, k2 = k
                S1 = sorted((set(cur[k1]) - {c}) | {d})
                S2 = sorted((set(cur[k2]) - {d}) | {c})
                changed = {k1: S1, k2: S2}
            else:
                S = set(cur[k])
                S = S | {d} if kind == "add" else (S - {c} if kind == "drop" else (S - {c}) | {d})
                changed = {k: sorted(S)}
            if not all(_feasible_S(kk, S, avail, M, m_min, caps) for kk, S in changed.items()):
                continue
            if not ok(changed):
                continue
            new = {kk: client_value(kk, S, avail, M, m_min, U, penalty) for kk, S in changed.items()}
            if sum(new.values()) > sum(val[kk] for kk in changed) + 1e-12:
                cur.update(changed)
                val.update(new)
                accepted += 1
                improved = True
                break
        if not improved:
            break
    return {k: sorted(v) for k, v in cur.items()}, accepted


def enumerate_exact(elig, caps, avail, M, m_min, classes, q, nu, U, penalty, pinned, limit=200000):
    """Exact Phase II by enumeration over all feasible assignments with pinned Phase-I values (small instances)."""
    ks = sorted(elig)
    options = []
    for k in ks:
        opts = [S for r in range(0, caps[k] + 1) for S in itertools.combinations(elig[k], r)
                if _feasible_S(k, S, avail, M, m_min, caps)]
        options.append(opts)
    if math.prod(len(o) for o in options) > limit:
        raise AssignmentError("instance too large for exact enumeration")
    best = None
    for combo in itertools.product(*options):
        assign = {k: sorted(S) for k, S in zip(ks, combo)}
        z, D, _ = deficits(assign, classes, q, nu)
        if abs(z - pinned[0]) > 1e-7 or abs(D - pinned[1]) > 1e-7:
            continue
        J = sum(client_value(k, S, avail, M, m_min, U, penalty) for k, S in assign.items())
        if best is None or J > best[0] + 1e-12:
            best = (J, assign)
    if best is None:
        raise AssignmentError("no assignment attains the Phase-I optimum (enumeration)")
    return best[1]


# ----------------------------------------------------------------- verification
def verify(assign, alloc, avail, classes, M, caps, m_min, q, nu, pinned=None):
    """Independent check of every constraint [M1.4]-[M1.6]; raises AssignmentError. Returns the realised report."""
    for k, S in assign.items():
        if len(S) != len(set(S)) or len(S) > caps[k]:
            raise AssignmentError(f"client {k}: {len(S)} classes > cap {caps[k]}")
        m = alloc.get(k, {})
        if set(m) != set(S):
            raise AssignmentError(f"client {k}: allocation classes {sorted(m)} != assignment {S}")
        if sum(m.values()) > M[k]:
            raise AssignmentError(f"client {k}: allocation exceeds capacity")
        for c in S:
            if not m_min <= m[c] <= avail[k].get(c, 0):
                raise AssignmentError(f"client {k} class {c}: m={m[c]} outside [{m_min}, {avail[k].get(c, 0)}]")
    zeta, D, s = deficits(assign, classes, q, nu)
    if pinned is not None and (abs(zeta - pinned[0]) > 1e-7 or abs(D - pinned[1]) > 1e-7):
        raise AssignmentError(f"Phase-I values ({zeta}, {D}) differ from the optimum {pinned}")
    return {"zeta": zeta, "D": D, "stewards_per_class": s,
            "uncovered_classes": [c for c in classes if s[c] == 0],
            "below_redundancy": [c for c in classes if s[c] < q]}


# ------------------------------------------------------------------ entry point
def solve(policy, avail, classes, M, q=2, m_min=1, fraction=0.5, nu=None, U=None, penalty=None, seed=0,
          boundary=0, solver="heuristic"):
    """Returns {"assign": {k: [c]}, "alloc": {k: {c: m}}, "report": {...}}. ``avail`` {k: {c: n}}; ``classes``
    the classes to cover (C_old of the next task); ``M`` {k: capacity}. Raises AssignmentError on failure."""
    if policy not in POLICIES:
        raise ValueError(f"unknown assignment policy {policy!r} {POLICIES}")
    if int(m_min) < 1:
        raise ValueError("m_min must be >= 1")
    t0 = time.perf_counter()
    classes = sorted(int(c) for c in classes)
    nu = dict(nu or {})
    avail = {int(k): {int(c): int(n) for c, n in a.items() if int(c) in set(classes)} for k, a in avail.items()}
    elig = {k: sorted(c for c, n in a.items() if n >= m_min) for k, a in avail.items()}
    if policy == "uniform":
        B = {k: len(v) for k, v in elig.items()}
    else:
        B = {k: class_budget(len(classes), fraction) for k in elig}
    caps = {k: min(B[k], int(M[k]) // int(m_min)) for k in elig}
    report = {"policy": policy, "solver": solver, "seed": int(seed), "boundary": int(boundary), "q": int(q),
              "m_min": int(m_min), "classes": classes, "B": B, "caps": caps,
              "necessary_condition": sum(caps.values()) >= q * len(classes),
              "uncoverable_classes": sorted(set(classes) - {c for v in elig.values() for c in v})}
    accepted = None
    if policy == "uniform":
        short = [k for k in elig if caps[k] < len(elig[k])]
        if short:
            raise AssignmentError(f"uniform: capacity cannot hold m_min for every eligible class at clients {short}")
        assign = {k: list(v) for k, v in elig.items()}
        pinned = None
        report["status"] = "UNIFORM"
    else:
        pinned = phase1(elig, caps, classes, q, nu)
        report["phase1_optimum"] = {"zeta": pinned[0], "D": pinned[1]}
        if policy == "random":
            rng = np.random.default_rng([int(seed), 31337, int(boundary)])
            w = {k: {c: float(rng.random()) for c in elig[k]} for k in sorted(elig)}
            assign = pinned_linear(elig, caps, classes, q, nu, pinned, w)
            report["status"] = "RANDOM_OBJECTIVE_OPTIMAL"
        elif solver == "exact":
            assign = enumerate_exact(elig, caps, avail, M, m_min, classes, q, nu, U or {}, penalty, pinned)
            report["status"] = "EXACT_ENUMERATION"
        elif solver == "heuristic":
            start = pinned_linear(elig, caps, classes, q, nu, pinned, U or {})
            assign, accepted = local_search(start, elig, caps, avail, M, m_min, classes, q, nu, U or {}, penalty,
                                            seed)
            # the move cap is a budget stop, not a certified neighbourhood optimum (Codex R4 #9)
            report["status"] = "HEURISTIC_NEIGHBOURHOOD_OPTIMUM" if accepted < 10000 else "HEURISTIC_MOVE_CAP"
        else:
            raise ValueError(f"unknown solver {solver!r}")
    alloc = {k: fill(assign[k], avail[k], M[k], m_min) for k in sorted(assign)}
    report.update(verify(assign, alloc, avail, classes, M, caps, m_min, q, nu, pinned))
    if policy in ("conflict", "aggregation"):
        report["objective_J"] = sum(client_value(k, S, avail, M, m_min, U or {}, penalty) for k, S in assign.items())
    report["accepted_moves"] = accepted
    report["runtime_s"] = time.perf_counter() - t0
    return {"assign": assign, "alloc": alloc, "report": report}
