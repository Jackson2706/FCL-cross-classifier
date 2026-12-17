"""Servers of the real-exemplar baselines FeDMRA (B10), FedCBDR (B13), FEAT-F (B14), CLIF-F (B15).

Both run plain FedAvg rounds on the clean framework (generator off, common evaluation);
their mechanisms act at task boundaries:
- FeDMRA: Eq. 5-8 split the global exemplar budget M over clients (model-shift index
  b_c + sample index d_c, clipped to [m_min, m_max]) and then over each client's classes;
  each client rebuilds its cache by Re-Fed gradient-norm selection.
- FedCBDR and FEAT-F use global leverage draws. CLIF uses max-fused Lewis scores.
  Each uses fixed replacement draws, one cached row per distinct index, and row
  scaling times multiplicity for the classification objective.
"""

import copy
import math

import numpy as np
import torch
from flcore.clients.client_can import allocate
from flcore.clients.client_exemplar import ETFHead, clientCLIF, clientFEAT, clientFedCBDR, clientFeDMRA
from flcore.clients.client_pro import required
from flcore.servers.server_genreplay import GenReplayServer


def _check(args):
    if bool(getattr(args, "generator_replay", False)) or float(getattr(args, "consolidation_kd_weight", 0)) != 0:
        raise ValueError("exemplar baselines run without generator replay and consolidation KD")


def _frozen(model):
    m = copy.deepcopy(model).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def flat(model):
    return torch.cat([p.detach().reshape(-1).double().cpu() for p in model.parameters()])


class ExemplarServer(GenReplayServer):
    def __init__(self, args, times):
        _check(args)
        super().__init__(args, times)
        self.teacher = None
        self.task_start = _frozen(self.global_model)

    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.local_seed = self._replay_seed(client.id, global_round)
        client.teacher = self.teacher
        client.active = self.get_seen_classes()

    def server_boundary_step(self, task):
        log = self.exemplar_step(task) if task < self.num_tasks - 1 else {}
        self.teacher = _frozen(self.global_model)
        self.task_start = self.teacher
        for client in self.clients:
            client.old_classes = set(self.get_seen_classes())
        return log


def bounded_allocation(weights, budget, minimum, maximum):
    """Reassign clipped seats until the feasible global budget is exhausted."""
    n = len(weights)
    if not n:
        return []
    if minimum < 0 or minimum > maximum or minimum * n > budget:
        raise ValueError("infeasible minimum memory allocation")
    budget = min(budget, maximum * n)
    if not sum(weights):
        weights = [1] * n
    result = [min(max(m, minimum), maximum) for m in allocate(weights, budget)]
    while sum(result) != budget:
        gap = budget - sum(result)
        room = [maximum - m if gap > 0 else m - minimum for m in result]
        seats = allocate(room, abs(gap))
        result = [m + (s if gap > 0 else -s) for m, s in zip(result, seats)]
    return result


class FeDMRAServer(ExemplarServer):
    client_class = clientFeDMRA

    def __init__(self, args, times):
        super().__init__(args, times)
        self.class_counts = {}  # (client, class) -> N_{c,y}, recorded when the class was learned

    def exemplar_step(self, task):
        a = self.args
        M, m_min, m_max = int(required(a, "fedmra_memory")), int(required(a, "fedmra_m_min")), int(
            required(a, "fedmra_m_max"))
        alpha = float(required(a, "fedmra_a"))
        uploads = self.teachers()
        start = flat(self.task_start)
        shift = {cid: float((flat(m) - start).norm()) for cid, (m, _) in uploads.items()}  # Eq. 5
        counts = {}
        for client in self.clients:
            y = torch.as_tensor(client.current_data(task).Y).long()
            for c, n in zip(*torch.unique(y, return_counts=True)):
                counts[(client.id, int(c))] = int(n)
                self.class_counts[(client.id, int(c))] = int(n)
        n_y = {}
        for (cid, c), n in counts.items():
            n_y[c] = n_y.get(c, 0) + n
        share = {cid: sum(n / n_y[c] for (k, c), n in counts.items() if k == cid) for cid in shift}  # Eq. 6
        b = {cid: s / (sum(shift.values()) or 1.0) for cid, s in shift.items()}
        d = {cid: s / (sum(share.values()) or 1.0) for cid, s in share.items()}
        cids = sorted(shift)
        quotas = bounded_allocation([d[c] + b[c] for c in cids], M, m_min, m_max)
        m_c = dict(zip(cids, quotas))
        totals = {}
        for (cid, c), n in self.class_counts.items():
            totals[c] = totals.get(c, 0) + n
        log = {}
        for client in self.clients:
            own = {c: n for (k, c), n in self.class_counts.items() if k == client.id}
            if not own or m_c.get(client.id, 0) == 0:
                client.cache_x = client.cache_y = None
                continue
            n_c = sum(own.values())
            classes = sorted(own)
            weights = [(1 - alpha) * own[c] / n_c + alpha * own[c] / totals[c] for c in classes]  # Eq. 8
            alloc = dict(zip(classes, allocate(weights, m_c[client.id])))
            client.rebuild_cache(task, self.global_model, alloc)
            log[client.id] = {"m_c": m_c[client.id], "cache": int(len(client.cache_y))}
        return {"fedmra": log}


def leverage_scores(feature_blocks, rtol=1e-10):
    """Row leverage scores of the stacked feature matrix (fp64 thin SVD, numerical rank)."""
    X = torch.cat(feature_blocks).double()
    if not len(X):
        return X.new_empty(0)
    U, S, _ = torch.linalg.svd(X, full_matrices=False)
    r = int((S > rtol * S[0]).sum())
    return (U[:, :r] ** 2).sum(1)


def draw_distinct(p, n, gen, owner=None, room=None):
    """Distinct indices in order of first appearance under i.i.d. draws from p, plus the number of times each was
    drawn before the n-th distinct one appeared. The first appearances are sampled exactly as successive draws
    without replacement from the unseen mass; repeats are the geometric number of draws that hit the seen mass,
    spread multinomially over the seen rows. Bounded cost, no expansion of repeated draws. With owner/room, an
    owner leaves the distribution once it holds room distinct rows (per-client cap). Zero total mass: uniform."""
    p = p.double().clone()
    if float(p.sum()) <= 0:
        p = torch.ones_like(p)
    elig = p > 0
    if owner is not None:
        taken = [0] * len(room)
        for k, r in enumerate(room):
            if r <= 0:
                elig &= owner != k
    picked, counts, live = [], [], []  # live: picked rows whose owner is still in the distribution
    while len(picked) < n and bool(elig.any()):
        q = torch.where(elig, p, torch.zeros_like(p))
        s = int(torch.multinomial(q, 1, generator=gen))
        rows = [e for e in range(len(picked)) if live[e]]
        if rows:  # repeats while waiting for a new row: Geometric(new mass), spread over the live seen rows
            w = p[torch.tensor([picked[e] for e in rows])].numpy()
            new = float(q.sum()) / (float(q.sum()) + float(w.sum()))
            u = max(float(torch.rand((), generator=gen, dtype=torch.float64)), 1e-300)
            fails = int(min(math.log(u) / math.log1p(-new), 1e15)) if new < 1 else 0  # P(fails >= k) = (1-new)^k
            if fails:  # counts only: O(#distinct) memory however many repeats
                rng = np.random.default_rng(int(torch.randint(2 ** 62, (1,), generator=gen)))
                for e, k in zip(rows, rng.multinomial(fails, w / w.sum()).tolist()):
                    counts[e] += k
        picked.append(s)
        counts.append(1)
        live.append(True)
        elig[s] = False
        if owner is not None:
            k = int(owner[s])
            taken[k] += 1
            if taken[k] >= room[k]:
                elig &= owner != k
                live = [l and int(owner[picked[e]]) != k for e, l in enumerate(live)]
    return torch.tensor(picked, dtype=torch.long), torch.tensor(counts, dtype=torch.long)


def lewis_weights(A, p, iters=50, tol=1e-6, ridge=1e-8):
    """l_p Lewis weights of the rows of A (fp64): the fixed point w_i = (a_i^T (A^T W^(1-2/p) A)^-1 a_i)^(p/2),
    started from the leverage scores (p = 2 returns them)."""
    A = A.double()
    eye = ridge * torch.eye(A.shape[1], dtype=A.dtype)
    w = ((A @ torch.linalg.pinv(A.T @ A + eye)) * A).sum(1).clamp(min=1e-16)
    if p == 2:
        return w
    for _ in range(iters):
        s = w ** (1 - 2 / p)
        new = (((A @ torch.linalg.pinv(A.T @ (s[:, None] * A) + eye)) * A).sum(1).clamp(min=1e-32)) ** (p / 2)
        done = float(((new - w).abs() / (w.abs() + 1e-12)).max()) < tol
        w = new
        if done:
            break
    return w


def replay_draws(scores, n, exponent, gen):
    """Fixed IID draws and per-distinct-row CE weights, preserving first draw order for caps."""
    scores = scores.double()
    if not len(scores) or n == 0:
        return torch.empty(0, dtype=torch.long), scores[:0]
    probs = scores / scores.sum() if scores.sum() > 0 else torch.full_like(scores, 1 / len(scores))
    draws = torch.multinomial(probs, n, replacement=True, generator=gen)
    idx = torch.tensor(list(dict.fromkeys(draws.tolist())), dtype=torch.long)
    count = torch.bincount(draws, minlength=len(scores))[idx]
    return idx, count * (n * probs[idx]).pow(-1 / exponent)


class FedCBDRServer(ExemplarServer):
    client_class = clientFedCBDR

    def exemplar_step(self, task):
        n_s = int(required(self.args, "cbdr_per_task"))
        blocks = [client.features(task, self.global_model) for client in self.clients]
        p = leverage_scores(blocks)  # Eq. 6 (normalised inside the sampler; all-zero -> uniform)
        gen = torch.Generator().manual_seed(int(self.args.seed) * 104729 + task)
        cap = getattr(self.args, "cbdr_client_cap", None)  # Sec. 3: |B_k| <= M on every client (paper registry)
        picked, weights = replay_draws(p, n_s, 2, gen)
        offsets = torch.cumsum(torch.tensor([0] + [len(b) for b in blocks]), 0)
        log = {}
        for k, client in enumerate(self.clients):
            mask = (picked >= offsets[k]) & (picked < offsets[k + 1])
            mine, scale = picked[mask] - offsets[k], weights[mask]
            if cap is not None:
                room = max(0, int(cap) - (0 if client.cache_y is None else len(client.cache_y)))
                mine, scale = mine[:room], scale[:room]
            if len(mine):
                client.add_exemplars(task, mine, scale)
            log[client.id] = int(len(mine))
        return {"fedcbdr_selected": log, "unique": sum(log.values()), "draws": n_s if len(p) else 0}


class FEATServer(FedCBDRServer):
    """FEAT-F: FedCBDR's global-perspective replay with FEAT's ETF head, GSA and EGC. The server
    keeps every model's ETF on the seen classes and, after each aggregation of an incremental
    task, sets the global tail prior e_H^G (Eq. 10) that EGC uses at evaluation."""
    client_class = clientFEAT

    def __init__(self, args, times):
        a = args
        a.model.head = ETFHead(a.model.head.in_features, int(a.num_classes), float(required(a, "feat_scale")),
                               int(a.seed)).to(a.model.head.weight.device)
        self.old = []
        super().__init__(args, times)
        self._etf_key = None
        self._U = self.global_model.head.U.clone()  # canonical frame: FedAvg buffer averaging must not drift it

    def _sync_etf(self):
        key = (tuple(self.get_seen_classes()), tuple(self.old))
        if key != self._etf_key:
            for m in [self.global_model] + [c.model for c in self.clients]:
                m.head.set_classes(*key)
            self._etf_key = key

    def _prepare_client(self, client, task, round_in_task, global_round):
        self._sync_etf()
        super()._prepare_client(client, task, round_in_task, global_round)

    def aggregate_parameters(self):
        super().aggregate_parameters()
        head = self.global_model.head
        head.U.copy_(self._U)
        head.set_classes(*self._etf_key)  # exact ETF / projectors again (clients receive them with the model)
        stats = [c.egc_stats for c in self.clients if c.id in set(self.uploaded_ids) and c.egc_stats]
        n = sum(s[2] for s in stats)
        head.egc[0] = float(n > 0)
        head.egc[1] = sum(s[0] * s[2] for s in stats) / n if n else 0.0  # Eq. 10, e_H^G (the gate's prior)
        self.egc_priors = {"e_H": float(head.egc[1]), "e_T": sum(s[1] * s[2] for s in stats) / n if n else None,
                           "n_T": n}

    def server_boundary_step(self, task):
        log = super().server_boundary_step(task)
        self.old = self.get_seen_classes()
        return log


class CLIFServer(ExemplarServer):
    client_class = clientCLIF

    def exemplar_step(self, task):
        a = self.args
        m, p, k = int(required(a, "clif_per_task")), float(required(a, "clif_p")), int(required(a, "clif_views")) - 1
        gen = torch.Generator().manual_seed(int(a.seed) * 7919 + task)
        uploads = self.teachers()  # last-round local models
        cids = sorted(uploads)
        chosen = [cids[i] for i in torch.randperm(len(cids), generator=gen)[:k].tolist()]
        views = [self.global_model] + [uploads[c][0] for c in chosen]
        fused = None
        for view in views:
            blocks = [client.features(task, view) for client in self.clients]
            sizes = [len(b) for b in blocks]
            w = torch.split(lewis_weights(torch.cat(blocks), p), sizes)
            fused = list(w) if fused is None else [torch.maximum(f, v) for f, v in zip(fused, w)]
        log = {}
        for client, score in zip(self.clients, fused):
            if len(score) == 0:
                continue
            idx, scale = replay_draws(score, m, p, gen)
            if len(idx):
                client.add_exemplars(task, idx, scale)
            log[client.id] = {"distinct": int(len(idx)), "draws": m}
        return {"clif_selected": log, "views": [-1] + chosen}
