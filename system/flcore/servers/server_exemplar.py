"""Servers of the real-exemplar reference baselines FeDMRA (B10) and FedCBDR (B13).

Both run plain FedAvg rounds on the clean framework (generator off, common evaluation);
their mechanisms act at task boundaries:
- FeDMRA: Eq. 5-8 split the global exemplar budget M over clients (model-shift index
  b_c + sample index d_c, clipped to [m_min, m_max]) and then over each client's classes;
  each client rebuilds its cache by Re-Fed gradient-norm selection.
- FedCBDR: global-perspective replay. Leverage scores of the concatenated task features
  (fp64 thin SVD) define one sampling distribution over every client's samples; N
  i.i.d. draws pick the task's exemplars, which stay on their clients. ISVD encryption
  leaves the scores unchanged (tests/test_exemplar_baselines.py), so it is not simulated.
"""

import copy

import torch
from flcore.clients.client_can import allocate
from flcore.clients.client_exemplar import clientFedCBDR, clientFeDMRA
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

    def server_boundary_step(self, task):
        log = self.exemplar_step(task) if task < self.num_tasks - 1 else {}
        self.teacher = _frozen(self.global_model)
        self.task_start = self.teacher
        for client in self.clients:
            client.old_classes = set(self.get_seen_classes())
        return log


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
        m_c = allocate([d[c] + b[c] for c in cids], M)  # Eq. 7
        m_c = {cid: min(max(m, m_min), m_max) for cid, m in zip(cids, m_c)}  # Eq. 4 bounds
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
    U, S, _ = torch.linalg.svd(X, full_matrices=False)
    r = int((S > rtol * S[0]).sum())
    return (U[:, :r] ** 2).sum(1)


class FedCBDRServer(ExemplarServer):
    client_class = clientFedCBDR

    def exemplar_step(self, task):
        n_s = int(required(self.args, "cbdr_per_task"))
        blocks = [client.features(task, self.global_model) for client in self.clients]
        tau = leverage_scores(blocks)
        p = tau / tau.sum()  # Eq. 6 over all clients' samples
        gen = torch.Generator().manual_seed(int(self.args.seed) * 104729 + task)
        picked = torch.unique(torch.multinomial(p.float(), n_s, replacement=True, generator=gen))
        offsets = torch.cumsum(torch.tensor([0] + [len(b) for b in blocks]), 0)
        log = {}
        for k, client in enumerate(self.clients):
            mine = picked[(picked >= offsets[k]) & (picked < offsets[k + 1])] - offsets[k]
            if len(mine):
                client.add_exemplars(task, mine)
            log[client.id] = int(len(mine))
        return {"fedcbdr_selected": log, "unique": int(len(picked))}
