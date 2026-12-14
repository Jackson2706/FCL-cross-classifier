"""Local objective of FedDMS v2 (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §4).

    L_k = mean_{new} CE  +  lambda_r * mean_{replay} CE  +  lambda_d * T^2 * mean_{replay} KL(p_T^teacher || p_T^student)

One forward over the mixed batch (as the existing pipeline: BatchNorm sees current and replay samples
together); the two CE terms are separate means, so the effective weights do not depend on how many replay
samples a batch happens to contain (when a batch has none, the replay terms are 0 for that batch).

Absent-class masking (``mask_absent``): historical classes with no locally retained exemplar ("absent") get
logit -inf in both CE terms, so they receive no direct CE gradient and do not enter the softmax normaliser.
Every ground-truth label is asserted to be eligible. Evaluation never uses this mask.
KD class set (``v2_kd_classes``): all historical classes by default (masking applies to the CE terms only, so the
teacher's relations to absent classes are still distilled on replay samples); "retained" restricts it to the locally
retained historical classes (degenerate when only one is retained). Teacher and student use the same set.
Masking does NOT keep absent rows fixed (Adam/momentum/weight decay still move them); ``RowFreezer`` does.
"""

import torch
import torch.nn.functional as F


def class_mask(n_classes, classes, device):
    m = torch.zeros(n_classes, dtype=torch.bool, device=device)
    if classes:
        m[torch.as_tensor(sorted(int(c) for c in classes), device=device)] = True
    return m


def loss_terms(logits, y, is_replay, teacher_logits=None, absent=(), kd_classes=(), temperature=2.0):
    """Unweighted terms {"new_ce", "replay_ce", "kd"} (zero-dim tensors; 0 when the part is empty).
    ``teacher_logits``: logits of the frozen teacher on the replay samples (same order)."""
    logits = logits.float()
    C = logits.shape[1]
    zero = logits.new_zeros(())
    if absent:
        am = class_mask(C, absent, logits.device)
        if am[y].any():
            raise AssertionError("a ground-truth label is masked as absent")
        logits_ce = logits.masked_fill(am[None, :], float("-inf"))
    else:
        logits_ce = logits
    new, rep = ~is_replay, is_replay
    terms = {"new_ce": F.cross_entropy(logits_ce[new], y[new]) if new.any() else zero,
             "replay_ce": F.cross_entropy(logits_ce[rep], y[rep]) if rep.any() else zero,
             "kd": zero}
    if teacher_logits is not None and rep.any() and kd_classes:
        idx = torch.as_tensor(sorted(int(c) for c in kd_classes), device=logits.device)
        T = float(temperature)
        s = F.log_softmax(logits[rep][:, idx] / T, 1)
        t = F.softmax(teacher_logits.float()[:, idx] / T, 1)
        terms["kd"] = F.kl_div(s, t, reduction="batchmean") * T * T
    return terms


def combine(terms, replay_weight, kd_weight):
    return terms["new_ce"] + replay_weight * terms["replay_ce"] + kd_weight * terms["kd"]


class RowFreezer:
    """Strict freezing of classifier rows (weight row + bias entry) across an optimizer step: rows and their
    optimizer state slices (Adam exp_avg / exp_avg_sq / max_exp_avg_sq, SGD momentum_buffer) are restored
    after the step, so neither the gradient, momentum, Adam moments nor weight decay change them."""

    STATE_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer")

    def __init__(self, linear, optimizer, rows):
        self.linear, self.opt = linear, optimizer
        self.rows = torch.as_tensor(sorted(int(r) for r in rows), dtype=torch.long)

    def _params(self):
        return [p for p in (self.linear.weight, self.linear.bias) if p is not None]

    def __enter__(self):
        self.saved = []
        if not len(self.rows):
            return self
        rows = self.rows.to(self.linear.weight.device)
        for p in self._params():
            st = self.opt.state.get(p, {})
            self.saved.append((p, p.detach()[rows].clone(),
                               {k: st[k][rows].clone() for k in self.STATE_KEYS if k in st and torch.is_tensor(st[k])
                                and st[k].dim() > 0}, bool(st)))
        return self

    def __exit__(self, *exc):
        if not len(self.rows):
            return False
        rows = self.rows.to(self.linear.weight.device)
        with torch.no_grad():
            for p, value, state, had_state in self.saved:
                p[rows] = value
                st = self.opt.state.get(p, {})
                if had_state:
                    for k, v in state.items():
                        st[k][rows] = v
                else:  # the step created the state: frozen rows keep zero moments, as if never updated
                    for k in self.STATE_KEYS:
                        if k in st and torch.is_tensor(st[k]) and st[k].dim() > 0:
                            st[k][rows] = 0
        return False


# ------------------------------------------------------- optional classifier safeguards (off by default)
class CosineLinear(torch.nn.Module):
    """Cosine classifier: logits = sigma * cos(h, w_c) (learnable scalar sigma, no bias)."""

    def __init__(self, in_features, out_features, sigma=10.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features))
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.sigma = torch.nn.Parameter(torch.tensor(float(sigma)))
        self.bias = None

    def forward(self, h):
        return self.sigma * F.linear(F.normalize(h, dim=1), F.normalize(self.weight, dim=1))


@torch.no_grad()
def weight_align(head, old, new):
    """Weight aligning (Zhao et al., CVPR 2020): scale new-class weight rows by mean||w_old|| / mean||w_new||.
    Biases are left unchanged (documented deviation: the original head has no bias)."""
    if not old or not new:
        return None
    w = head.weight
    n_old = w[torch.as_tensor(sorted(old), device=w.device)].norm(dim=1).mean()
    n_new = w[torch.as_tensor(sorted(new), device=w.device)].norm(dim=1).mean()
    gamma = float(n_old / n_new)
    w[torch.as_tensor(sorted(new), device=w.device)] *= gamma
    return gamma
