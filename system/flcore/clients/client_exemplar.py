"""Real-exemplar baselines: FeDMRA (B10; Wang et al., arXiv 2603.28455), FedCBDR (B13; Qi et al.,
NeurIPS 2025), FEAT-F (B14; FEAT on FedCBDR replay, CVPR 2026) and CLIF-F (B15; Cross-View Lewis
weight Fusion on the FedCBDR global view, ICML 2026).

Exemplars are rows of the client's own training shard (rows 0-449 of each class file);
calibration and test rows never enter, because only ``load_train_data`` feeds the cache.
The cache is replayed with the same training transform as current data.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from flcore.clients.client_genreplay import clientGenReplay
from flcore.clients.client_pro import normalise, required
from torch.utils.data import DataLoader
from utils.data_utils import Transform_dataset


class WeightedReplay(Transform_dataset):
    def __getitem__(self, index):
        x, y = super().__getitem__(index)
        return x, y, self.weights[index]


def weighted_mean(values, weights):
    return values.mean() if weights is None else (values * weights).sum() / weights.sum()


def classification(logits, y, weights):
    return weighted_mean(F.cross_entropy(logits, y, reduction="none"), weights)


class clientExemplar(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.cache_x = None  # raw [0,1] images
        self.cache_y = None
        self.cache_weights = None
        self.local_seed = 0
        self.teacher = None  # previous-task global model (set by the server)
        self.old_classes = set()
        self.active = None  # classes seen by the federation so far (set by the server)

    def grow(self, logits):
        """Growing head of the official FedCBDR / CLIF IncrementalNet: unseen-class logits leave the loss."""
        off = torch.ones(logits.size(1), dtype=torch.bool, device=logits.device)
        off[list(self.active)] = False
        return logits.masked_fill(off, float("-inf"))

    def current_data(self, task):
        return self.load_train_data(task=task).dataset

    def joint_loader(self, task):
        data = self.current_data(task)
        x, y = data.X, torch.as_tensor(data.Y).float()
        if self.cache_x is not None and len(self.cache_y):
            x, y = torch.cat([x, self.cache_x]), torch.cat([y, self.cache_y.float()])
        # empty Dirichlet shards must not reach RandomSampler; partial batches train (single rows skipped in train)
        cache_weights = getattr(self, "cache_weights", None)
        if cache_weights is None:
            dataset = Transform_dataset(x, y, transform=data.transform)
        else:
            dataset = WeightedReplay(x, y, transform=data.transform)
            dataset.weights = torch.cat([torch.ones(len(data.X)), cache_weights])
        return DataLoader(dataset, batch_size=self.batch_size,
                          shuffle=len(y) > 0, drop_last=False)

    def set_cache(self, x, y):
        self.cache_x, self.cache_y = x.clone(), y.long().clone()

    def loss_fn(self, logits, y, task, x, h, weights=None):
        return self.loss(logits, y)

    def train(self, task=None):
        loader = self.joint_loader(task)
        self.model.to(self.device).train()
        for _ in range(self.local_epochs):
            for x, y, *extra in loader:
                if x.size(0) < 2:
                    continue
                x, y = x.to(self.device), y.to(self.device).long()
                self.optimizer.zero_grad()
                h = self.model.base(x)  # == model(x) for BaseHeadSplit; FEAT's GSA needs the features
                weights = extra[0].to(self.device) if extra else None
                self.loss_fn(self.model.head(h), y, task, x, h, weights).backward()
                self.optimizer.step()
        self.train_time_cost["num_rounds"] += 1


# ----------------------------------------------------------------------------- FeDMRA
def head_grad_norm(logits, h, y):
    """Per-sample norm of the CE gradient w.r.t. the last linear layer (weight and bias):
    ||p - onehot(y)|| * sqrt(||h||^2 + 1)."""
    p = F.softmax(logits, 1)
    p[torch.arange(len(y)), y] -= 1
    return p.norm(dim=1) * (h.pow(2).sum(1) + 1).sqrt()


class clientFeDMRA(clientExemplar):
    """Eq. 11-13: L = CE + KL(S(F(x; w_g,t-1)) || S(F(x; w_c))) + delta * log(1 + ||F(x)||^2)."""

    def loss_fn(self, logits, y, task, x, h, weights=None):
        loss = self.loss(logits, y) + float(required(self.args, "fedmra_delta")) * torch.log1p(
            logits.pow(2).sum(1)).mean()
        if self.teacher is not None:
            with torch.no_grad():
                t = self.teacher(x)
            loss = loss + F.kl_div(F.log_softmax(logits, 1), F.softmax(t, 1), reduction="batchmean")
        return loss

    def rebuild_cache(self, task, global_model, alloc):
        """Eq. 9-10 (Re-Fed selection): a personal informative model v starts from the global
        model and trains on cache + task data with the proximal term q(lambda) ||v - w_g||^2;
        per-sample gradient norms are averaged over the epochs and the top m_y per class are kept.
        shortcut: gradient norm of the last linear layer only (closed form), not the full network;
        upgrade if the exemplar choice turns out to matter."""
        data = self.current_data(task)
        x = data.X if self.cache_x is None else torch.cat([data.X, self.cache_x])
        y = torch.as_tensor(data.Y).long() if self.cache_x is None else torch.cat(
            [torch.as_tensor(data.Y).long(), self.cache_y])
        lam = float(required(self.args, "fedmra_pim_lambda"))
        q = (1 - lam) / (2 * lam)
        v = copy.deepcopy(global_model).to(self.device)
        anchor = [p.detach().clone() for p in v.parameters()]
        opt = torch.optim.SGD(v.parameters(), lr=float(required(self.args, "fedmra_pim_lr")))
        gen = torch.Generator().manual_seed(int(self.local_seed))
        score = torch.zeros(len(y))
        epochs = int(required(self.args, "fedmra_pim_epochs"))
        bs = int(required(self.args, "fedmra_pim_batch"))
        for _ in range(epochs):
            v.train(len(y) > 1)
            chunks = list(torch.randperm(len(y), generator=gen).split(bs))
            if len(chunks) > 1 and len(chunks[-1]) == 1:  # BN needs > 1 sample; every sample needs a score
                chunks[-2:] = [torch.cat(chunks[-2:])]
            for idx in chunks:
                xb = normalise(x[idx]).to(self.device)
                yb = y[idx].to(self.device)
                h = v.base(xb)
                logits = v.head(h)
                with torch.no_grad():
                    score[idx] += head_grad_norm(logits.detach().float(), h.detach().float(), yb).cpu()
                loss = self.loss(logits, yb) + q * sum(((p - a) ** 2).sum() for p, a in zip(v.parameters(), anchor))
                opt.zero_grad()
                loss.backward()
                opt.step()
        score /= epochs
        keep = []
        for c, m in alloc.items():
            members = (y == c).nonzero().squeeze(1)
            keep.append(members[torch.argsort(score[members], descending=True)[:m]])
        keep = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long)
        self.set_cache(x[keep], y[keep])


# ---------------------------------------------------------------------------- FedCBDR
def tts_loss(logits, y, old_classes, tau_old, tau_new, w_old, w_new, weights=None):
    """Eq. 9: logits of old classes / tau_old, of the rest / tau_new; CE averaged separately over
    old-class and new-class samples, weighted w_old and w_new."""
    old_cols = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    if old_classes:
        old_cols[list(old_classes)] = True
    scaled = torch.where(old_cols, logits / tau_old, logits / tau_new)
    ce = F.cross_entropy(scaled, y, reduction="none")
    is_old = old_cols[y]
    loss = logits.new_zeros(())
    if is_old.any():
        loss = loss + w_old * weighted_mean(ce[is_old], None if weights is None else weights[is_old])
    if (~is_old).any():
        loss = loss + w_new * weighted_mean(ce[~is_old], None if weights is None else weights[~is_old])
    return loss


class clientFedCBDR(clientExemplar):
    def loss_fn(self, logits, y, task, x, h, weights=None):
        logits = self.grow(logits)
        if not self.old_classes:  # Stage 1: plain CE (Eq. 8)
            return self.loss(logits, y)
        a = self.args
        return tts_loss(logits, y, self.old_classes, float(required(a, "cbdr_tau_old")),
                        float(required(a, "cbdr_tau_new")), float(required(a, "cbdr_w_old")),
                        float(required(a, "cbdr_w_new")), weights)

    def add_exemplars(self, task, idx, weights):
        data = self.current_data(task)
        x, y = data.X[idx], torch.as_tensor(data.Y).long()[idx]
        if self.cache_x is not None:
            x, y = torch.cat([self.cache_x, x]), torch.cat([self.cache_y, y])
        weights = weights.float()
        if self.cache_weights is not None:
            weights = torch.cat([self.cache_weights, weights])
        self.set_cache(x, y)
        self.cache_weights = weights

    @torch.no_grad()
    def features(self, task, model):
        data = self.current_data(task)
        model.eval()
        if len(data.X) == 0:  # empty Dirichlet shard
            return torch.zeros(0, model.head.in_features, dtype=torch.float64)
        return torch.cat([model.base(normalise(data.X[i:i + 500]).to(self.device)).double().cpu()
                          for i in range(0, len(data.X), 500)])


# ------------------------------------------------------------------------------ FEAT
class ETFHead(nn.Module):
    """Fixed simplex-ETF classifier over the seen classes (FEAT Eq. 1-2) with the EGC inference
    correction (Eq. 8, 11-14). Class c owns column c of one seeded orthonormal U; W_t is rebuilt
    from the class count alone when a task arrives. Logits are scale * <f/||f||, w_c>.
    shortcut: the official ETF network (utils/inc_net.py) is unreleased, so the normalised
    feature and the logit scale (official --tau default 16) are assumptions; see configs."""

    def __init__(self, in_features, num_classes, scale, seed):
        super().__init__()
        if in_features < num_classes:
            raise ValueError(f"ETF needs feature dim >= classes ({in_features} < {num_classes})")
        gen = torch.Generator().manual_seed(int(seed))
        U, _ = torch.linalg.qr(torch.randn(in_features, num_classes, generator=gen, dtype=torch.float64))
        self.in_features, self.scale = in_features, float(scale)
        self.register_buffer("U", U.float())
        self.register_buffer("W", torch.zeros(in_features, num_classes))
        self.register_buffer("seen", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("PH", torch.zeros(in_features, in_features))
        self.register_buffer("PT", torch.zeros(in_features, in_features))
        self.register_buffer("egc", torch.zeros(4))  # [on, prior e_H^G, r_H, r_T]

    @torch.no_grad()
    def set_classes(self, seen, old):
        seen, old = sorted(seen), sorted(old)
        C = len(seen)
        S = torch.tensor(seen, device=self.W.device)
        self.W.zero_()
        self.seen.zero_()
        self.seen[S] = True
        center = torch.eye(C, device=self.W.device) - 1.0 / C
        self.W[:, S] = (C / (C - 1)) ** 0.5 * self.U[:, S] @ center  # Eq. 1
        head = [c for c in seen if c not in set(old)]
        self.egc.zero_()
        if old and head:
            self.PH.copy_(projector(self.W[:, head]))  # Eq. 8
            self.PT.copy_(projector(self.W[:, old]))
            self.egc[2], self.egc[3] = max(len(head) - 1, 1), max(len(old) - 1, 1)  # Eq. 7 ranks

    def energies(self, f):
        """Eq. 11: rank-normalised projection energies of unit features (P is an orthogonal projector)."""
        return (f @ self.PH * f).sum(1) / self.egc[2], (f @ self.PT * f).sum(1) / self.egc[3]

    def forward(self, h):
        f = F.normalize(h, dim=1)
        if not self.training and self.egc[0] > 0:
            e_h, e_t = self.energies(f)
            g = ((e_h - self.egc[1]) / (e_h + e_t + 1e-8)).clamp(min=0).unsqueeze(1)  # Eq. 12
            f = F.normalize(f - g * (f @ self.PH) + g * (f @ self.PT), dim=1)  # Eq. 13
        return (self.scale * f @ self.W).masked_fill(~self.seen, -1e4)  # Eq. 14 over C_t


def projector(Wp):
    """P = W (W^T W)^+ W^T (Eq. 8), symmetrised against round-off."""
    P = Wp @ torch.linalg.pinv(Wp.T @ Wp) @ Wp.T
    return 0.5 * (P + P.T)


def gsa_loss(h, y, W, tau):
    """Eq. 3-5: row-softmax of feature cosines vs. ETF-prototype cosines, KL(PF || PP) per row,
    averaged within each present class and then over classes."""
    f = F.normalize(h, dim=1)
    w = F.normalize(W[:, y].T, dim=1)
    log_pf = F.log_softmax(f @ f.T / tau, 1)
    log_pp = F.log_softmax(w @ w.T / tau, 1).detach()
    row = (log_pf.exp() * (log_pf - log_pp)).sum(1)
    classes, inv = torch.unique(y, return_inverse=True)
    per_class = torch.zeros(len(classes), device=h.device).index_add_(0, inv, row)
    return (per_class / torch.bincount(inv, minlength=len(classes))).mean()


class clientFEAT(clientFedCBDR):
    """FEAT-F client: L = L_CLS on task 1, L_CLS + lambda * L_GSA afterwards (Eq. 6, 15); after
    local training it uploads the EMA tail energies of Eq. 9 (the cache holds the tail samples)."""

    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.egc_stats = None

    def loss_fn(self, logits, y, task, x, h, weights=None):
        loss = classification(logits, y, weights)
        if self.old_classes:
            loss = loss + float(required(self.args, "feat_lambda")) * gsa_loss(
                h, y, self.model.head.W, float(required(self.args, "feat_tau")))
        return loss

    def train(self, task=None):
        super().train(task)
        self.egc_stats = self.tail_energies() if self.old_classes and self.cache_x is not None else None

    @torch.no_grad()
    def tail_energies(self):
        """Eq. 9 over the replayed tail samples, one EMA step per batch, from zero; batches in a seeded shuffled
        order (the release filters shuffled joint batches to tail rows), so no cached task dominates by position."""
        rho = float(required(self.args, "feat_ema"))
        head = self.model.head
        self.model.eval()
        e_h = e_t = 0.0
        order = torch.randperm(len(self.cache_x), generator=torch.Generator().manual_seed(int(self.local_seed)))
        for i in range(0, len(order), self.batch_size):
            idx = order[i:i + self.batch_size]
            f = F.normalize(self.model.base(normalise(self.cache_x[idx]).to(self.device)), dim=1)
            bh, bt = head.energies(f)
            e_h, e_t = (1 - rho) * e_h + rho * float(bh.mean()), (1 - rho) * e_t + rho * float(bt.mean())
        return e_h, e_t, len(self.cache_x)


# ------------------------------------------------------------------------------ CLIF
class clientCLIF(clientFedCBDR):
    """Frequency and Lewis sampling corrections apply only to replay rows."""

    def loss_fn(self, logits, y, task, x, h, weights=None):
        return classification(self.grow(logits), y, weights)
