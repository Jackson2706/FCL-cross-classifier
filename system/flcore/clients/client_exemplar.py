"""Real-exemplar reference baselines (separate reference table, not data-free):
FeDMRA (B10; Wang et al., arXiv 2603.28455) and FedCBDR (B13; Qi et al., NeurIPS 2025).

Exemplars are rows of the client's own training shard (rows 0-449 of each class file);
calibration and test rows never enter, because only ``load_train_data`` feeds the cache.
The cache is replayed with the same training transform as current data.
"""

import copy

import torch
import torch.nn.functional as F
from flcore.clients.client_genreplay import clientGenReplay
from flcore.clients.client_pro import normalise, required
from torch.utils.data import DataLoader
from utils.data_utils import Transform_dataset


class clientExemplar(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.cache_x = None  # raw [0,1] images
        self.cache_y = None
        self.local_seed = 0
        self.teacher = None  # previous-task global model (set by the server)
        self.old_classes = set()

    def current_data(self, task):
        return self.load_train_data(task=task).dataset

    def joint_loader(self, task):
        data = self.current_data(task)
        x, y = data.X, torch.as_tensor(data.Y).float()
        if self.cache_x is not None and len(self.cache_y):
            x, y = torch.cat([x, self.cache_x]), torch.cat([y, self.cache_y.float()])
        return DataLoader(Transform_dataset(x, y, transform=data.transform), batch_size=self.batch_size,
                          shuffle=True, drop_last=True)

    def set_cache(self, x, y):
        self.cache_x, self.cache_y = x.clone(), y.long().clone()

    def loss_fn(self, logits, y, task, x):
        return self.loss(logits, y)

    def train(self, task=None):
        loader = self.joint_loader(task)
        self.model.to(self.device).train()
        for _ in range(self.local_epochs):
            for x, y in loader:
                if x.size(0) < 2:
                    continue
                x, y = x.to(self.device), y.to(self.device).long()
                self.optimizer.zero_grad()
                self.loss_fn(self.model(x), y, task, x).backward()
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

    def loss_fn(self, logits, y, task, x):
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
            v.train()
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
def tts_loss(logits, y, old_classes, tau_old, tau_new, w_old, w_new):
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
        loss = loss + w_old * ce[is_old].mean()
    if (~is_old).any():
        loss = loss + w_new * ce[~is_old].mean()
    return loss


class clientFedCBDR(clientExemplar):
    def loss_fn(self, logits, y, task, x):
        if not self.old_classes:  # Stage 1: plain CE (Eq. 8)
            return self.loss(logits, y)
        a = self.args
        return tts_loss(logits, y, self.old_classes, float(required(a, "cbdr_tau_old")),
                        float(required(a, "cbdr_tau_new")), float(required(a, "cbdr_w_old")),
                        float(required(a, "cbdr_w_new")))

    def add_exemplars(self, task, idx):
        data = self.current_data(task)
        x, y = data.X[idx], torch.as_tensor(data.Y).long()[idx]
        if self.cache_x is not None:
            x, y = torch.cat([self.cache_x, x]), torch.cat([self.cache_y, y])
        self.set_cache(x, y)

    @torch.no_grad()
    def features(self, task, model):
        data = self.current_data(task)
        model.eval()
        return torch.cat([model.base(normalise(data.X[i:i + 500]).to(self.device)).double().cpu()
                          for i in range(0, len(data.X), 500)])
