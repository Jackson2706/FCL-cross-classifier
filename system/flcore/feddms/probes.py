"""Frozen synthetic probes and their completion-time targets (Round 1, Round 3 Sec. 2.2,
implementation addendum "Lifecycle").

At the end of task t, after consolidation trains the generator, ``per_class`` normalised
images per class of task t are generated once with a latent stream keyed by
(protocol seed, task, class) and never regenerated. The final accepted uploads of the
clients that actually saw class c in real data (eligible holders) score them; the softmax is
computed in fp64, stored in fp32, and renormalised in fp64 for every later use. A probe is
valid for client k when k is eligible and the stored target is strictly correct with
a - b >= ``margin_eps`` (a = target-class probability, b = strongest competitor).
"""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

MARGIN_EPS = 1e-6


def probe_seed(seed, task, class_id):
    return int(np.random.SeedSequence([int(seed), 11, int(task), int(class_id)]).generate_state(1)[0])


def tensor_sha256(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def freeze_probes(generator, classes, task, seed, nz, device, per_class=10):
    """(images fp32 CPU [n, C, H, W], labels [n]) in class order; latents drawn on CPU so the
    stream does not depend on the device."""
    was_training = generator.training
    generator.eval()
    xs, ys = [], []
    for c in sorted(int(c) for c in classes):
        g = torch.Generator().manual_seed(probe_seed(seed, task, c))
        z = torch.randn(per_class, nz, generator=g).to(device)
        labels = torch.full((per_class,), c, dtype=torch.long, device=device)
        xs.append(generator(z, labels).float().cpu())
        ys.append(labels.cpu())
    generator.train(was_training)
    if not xs:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.cat(xs), torch.cat(ys)


def renormalise(t32):
    p = t32.double()
    return p / p.sum(-1, keepdim=True)


def top_and_competitor(p, y):
    """a = p[y], b = max_{j != y} p[j], and whether argmax == y (rows of p, fp64)."""
    a = p.gather(1, y.view(-1, 1)).squeeze(1)
    masked = p.scatter(1, y.view(-1, 1), float("-inf"))
    b = masked.max(1).values
    return a, b, p.argmax(1) == y


def validity(p, y, eps=MARGIN_EPS):
    a, b, correct = top_and_competitor(p, y)
    return correct & (a - b >= eps)


def gamma(a, b, rho=0.5, lo=0.01, hi=5.0):
    """gamma = clip(rho * log(a / b), lo, hi); also returns how many hit the floor."""
    raw = rho * torch.log(a / b)
    return raw.clamp(lo, hi), int((raw < lo).sum())


def kappa(a, b):
    """Exact per-probe forward-KL barrier (Round 1): KL < kappa keeps the top-1 correct."""
    s = a + b
    return a * torch.log(2 * a / s) + b * torch.log(2 * b / s)


class ProbeBank:
    """All frozen probes so far. Dense per-client targets: T [K, N, C] fp32, valid [K, N]."""

    def __init__(self, num_clients, num_classes):
        self.K, self.C = int(num_clients), int(num_classes)
        self.x = torch.zeros(0)
        self.y = torch.zeros(0, dtype=torch.long)
        self.task = torch.zeros(0, dtype=torch.long)
        self.T = torch.zeros(self.K, 0, self.C)
        self.valid = torch.zeros(self.K, 0, dtype=torch.bool)
        self.eligible = torch.zeros(self.K, 0, dtype=torch.bool)
        self.log = []

    def __len__(self):
        return len(self.y)

    @torch.no_grad()
    def add(self, x, y, task, uploads, eligible_of, device, generator_version=None):
        """Score new probes with the final uploads. ``uploads``: {k: model};
        ``eligible_of``: {class: set of clients that saw it in real data}."""
        n = len(y)
        T = torch.zeros(self.K, n, self.C)
        valid = torch.zeros(self.K, n, dtype=torch.bool)
        elig = torch.zeros(self.K, n, dtype=torch.bool)
        for k, model in sorted(uploads.items()):
            rows = torch.tensor([int(k) in eligible_of.get(int(c), ()) for c in y.tolist()], dtype=torch.bool)
            if not rows.any():
                continue
            was_training = model.training
            model.eval()
            logits = model(x[rows].to(device)).double()
            model.train(was_training)
            t32 = F.softmax(logits, dim=-1).float().cpu()  # fp64 softmax, fp32 storage
            T[int(k), rows] = t32
            elig[int(k), rows] = True
            valid[int(k), rows] = validity(renormalise(t32), y[rows])
        self.x = torch.cat([self.x, x]) if len(self.x) else x.clone()
        self.y = torch.cat([self.y, y])
        self.task = torch.cat([self.task, torch.full((n,), int(task), dtype=torch.long)])
        self.T = torch.cat([self.T, T], 1)
        self.valid = torch.cat([self.valid, valid], 1)
        self.eligible = torch.cat([self.eligible, elig], 1)
        covered = valid.any(0)
        holders = valid.sum(0)
        entry = {"task": int(task), "probes": n, "covered": int(covered.sum()), "uncovered": int((~covered).sum()),
                 "valid_pairs": int(valid.sum()), "eligible_pairs": int(elig.sum()),
                 "holders_per_probe": {int(h): int((holders == h).sum()) for h in holders.unique().tolist()},
                 "images_sha256": tensor_sha256(x), "targets_sha256": tensor_sha256(T),
                 "generator_version": generator_version}
        self.log.append(entry)
        return entry

    def targets(self, k):
        """fp64 renormalised targets of client k [N, C]."""
        return renormalise(self.T[int(k)])

    def gammas(self, rho=0.5, lo=0.01, hi=5.0):
        """[K, N] fp64 gamma (NaN where invalid) and the number of valid pairs on the floor."""
        G = torch.full((self.K, len(self)), float("nan"), dtype=torch.float64)
        floor = 0
        for k in range(self.K):
            idx = self.valid[k].nonzero().squeeze(1)
            if len(idx):
                a, b, _ = top_and_competitor(self.targets(k)[idx], self.y[idx])
                G[k, idx], f = gamma(a, b, rho, lo, hi)
                floor += f
        return G, floor

    def barycenter(self, eps=MARGIN_EPS):
        """T-bar_i = mean of the valid clients' targets (forward-KL barycenter, Round 3 Sec. 2.2).
        Returns (Tbar [N, C] fp64, ok [N]); a probe whose T-bar is not strictly correct is dropped."""
        w = self.valid.double()
        # rows of non-valid clients may be all zero (ineligible): renormalising them gives NaN, so mask first
        num = torch.where(self.valid.unsqueeze(-1), renormalise(self.T), 0.0).sum(0)
        cnt = w.sum(0)
        Tbar = num / cnt.clamp_min(1).unsqueeze(1)
        ok = (cnt > 0) & validity(Tbar, self.y, eps)
        return Tbar, ok

    def state(self):
        return {"x": self.x, "y": self.y, "task": self.task, "T": self.T, "valid": self.valid,
                "eligible": self.eligible}

    def memory_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.state().values())
