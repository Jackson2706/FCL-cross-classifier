"""Probe stewardship: who protects which frozen probe (Round 3 Sec. 1, implementation addendum
"Assignment and replay").

- ``uniform`` (A2-U): every valid holder protects every probe valid for it.
- ``random_flow`` (A2-R): each coverable probe goes to exactly one client for which it is
  valid, by seeded min-cost flow minimising sum_k (load_k - N / K_eligible)^2 (incremental convex
  slot costs) plus seeded tie-break costs smaller than 1 / (100 max(1, N)). No hard equal-load
  guarantee.
- ``conflict_search`` (A2-C): start from the random assignment and lower the sum of the exact (M)
  correction costs across clients by pair swaps (each client keeps its obligation count) and
  single moves that preserve the multiset of loads; strict decrease with relative tolerance
  1e-8, deterministic order, at most 5 passes, configurable candidate cap; a candidate whose
  solve is not FEASIBLE is rejected. No optimality claim.
- ``replay_weights``: partitioned replay share of client k over its own past classes, in
  proportion to its assigned probes per class (None -> the caller's uniform fallback).
"""

import networkx as nx
import numpy as np


def coverage_log(valid):
    holders = valid.sum(0)
    return {"probes": int(valid.shape[1]), "coverable": int((holders > 0).sum()),
            "unprotected": int((holders == 0).sum()), "single_holder": int((holders == 1).sum()),
            "eligible_clients": int((valid.sum(1) > 0).sum())}


def uniform(valid):
    """Obligations [K, N] bool: every valid (client, probe) pair."""
    return np.asarray(valid, dtype=bool).copy()


def random_flow(valid, seed):
    """Owner per probe (-1 = unprotected) by seeded convex min-cost flow; returns (owner, log)."""
    valid = np.asarray(valid, dtype=bool)
    K, N = valid.shape
    cover = np.nonzero(valid.any(0))[0]
    owner = np.full(N, -1, dtype=np.int64)
    log = coverage_log(valid)
    if len(cover) == 0:
        log["loads"] = [0] * K
        return owner, log
    elig = np.nonzero(valid[:, cover].any(1))[0]
    n = len(cover)
    mean = n / len(elig)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 13]))
    eps = 1.0 / (100 * max(1, n))
    tie = rng.random((K, N)) * eps  # strictly below eps
    scale = 10 ** 6 * 100 * max(1, n)  # integer costs for network simplex; tie resolution 1e-6 of eps
    G = nx.DiGraph()
    G.add_node("s", demand=-n)
    G.add_node("t", demand=n)
    for i in cover:
        G.add_edge("s", ("p", int(i)), capacity=1, weight=0)
        for k in np.nonzero(valid[:, i])[0]:
            G.add_edge(("p", int(i)), ("c", int(k)), capacity=1, weight=int(round(tie[k, i] * scale)))
    for k in elig:
        cap = int(valid[k, cover].sum())
        for slot in range(1, cap + 1):  # (s - m)^2 - (s - 1 - m)^2 = 2s - 1 - 2m, increasing in s
            G.add_edge(("c", int(k)), ("slot", int(k), slot), capacity=1, weight=int(round((2 * slot - 1 - 2 * mean) * scale)))
            G.add_edge(("slot", int(k), slot), "t", capacity=1, weight=0)
    _, flow = nx.network_simplex(G)
    for i in cover:
        for node, f in flow[("p", int(i))].items():
            if f:
                owner[i] = node[1]
    loads = np.bincount(owner[owner >= 0], minlength=K)
    log.update({"loads": loads.tolist(), "load_mean": mean, "load_objective": float(((loads[elig] - mean) ** 2).sum())})
    return owner, log


def owner_to_obligations(owner, K):
    O = np.zeros((K, len(owner)), dtype=bool)
    idx = np.nonzero(owner >= 0)[0]
    O[owner[idx], idx] = True
    return O


def conflict_search(valid, owner, cost_fn, max_passes=5, rel_tol=1e-8, candidate_cap=None, single_moves=True):
    """Local search on ``owner`` lowering sum_k cost_fn(k, sorted probe tuple) -> (cost, label).
    Costs are cached by (client, probe set). Returns (owner, log)."""
    valid = np.asarray(valid, dtype=bool)
    owner = owner.copy()
    K = valid.shape[0]
    cache, calls = {}, [0]

    def cost(k, probes):
        key = (int(k), tuple(sorted(int(p) for p in probes)))
        if key not in cache:
            calls[0] += 1
            cache[key] = cost_fn(*key)
        return cache[key]

    def sets():
        return {k: [int(i) for i in np.nonzero(owner == k)[0]] for k in range(K)}

    S = sets()
    per = {k: cost(k, S[k]) for k in range(K)}
    if any(lab != "FEASIBLE" for _, lab in per.values()):
        return owner, {"stop": "initial_unknown", "solver_calls": calls[0], "passes": 0,
                       "unknown_clients": [k for k, (_, lab) in per.items() if lab != "FEASIBLE"]}
    total = sum(c for c, _ in per.values())
    start, evaluated, accepted, passes, stop = total, 0, 0, 0, "max_passes"
    for passes in range(1, max_passes + 1):
        improved = False
        for i in range(len(owner)):
            k = int(owner[i])
            if k < 0:
                continue
            cands = []
            for k2 in np.nonzero(valid[:, i])[0]:
                k2 = int(k2)
                if k2 == k:
                    continue
                if single_moves and len(S[k2]) == len(S[k]) - 1:
                    cands.append((k2, None))
                for j in S[k2]:  # pair swap i <-> j
                    if valid[k, j]:
                        cands.append((k2, j))
            for k2, j in cands:
                if candidate_cap is not None and evaluated >= candidate_cap:
                    stop = "candidate_cap"
                    break
                evaluated += 1
                new_k = [p for p in S[k] if p != i] + ([j] if j is not None else [])
                new_k2 = [p for p in S[k2] if p != j] + [i]
                (c1, l1), (c2, l2) = cost(k, new_k), cost(k2, new_k2)
                if l1 != "FEASIBLE" or l2 != "FEASIBLE":
                    continue
                new_total = total - per[k][0] - per[k2][0] + c1 + c2
                if new_total < total - rel_tol * max(abs(total), 1e-300):
                    owner[i] = k2
                    if j is not None:
                        owner[j] = k
                    S[k], S[k2] = sorted(new_k), sorted(new_k2)
                    per[k], per[k2] = (c1, l1), (c2, l2)
                    total, improved, accepted = new_total, True, accepted + 1
                    break
            if stop == "candidate_cap":
                break
        if stop == "candidate_cap":
            break
        if not improved:
            stop = "no_improvement"
            break
    return owner, {"stop": stop, "passes": passes, "solver_calls": calls[0], "evaluated": evaluated,
                   "accepted": accepted, "cost_start": start, "cost_end": total,
                   "loads": np.bincount(owner[owner >= 0], minlength=K).tolist()}


def replay_weights(obligations, probe_classes, k):
    """{class: assigned probe count} for client k, or None (uniform fallback) if it has none."""
    idx = np.nonzero(obligations[k])[0]
    if len(idx) == 0:
        return None
    classes, counts = np.unique(np.asarray(probe_classes)[idx], return_counts=True)
    return {int(c): float(n) for c, n in zip(classes, counts)}
