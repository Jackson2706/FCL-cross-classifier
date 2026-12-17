"""Local objective of FedDMS v2 [L.1]-[L.6] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §4).

    L_k = mean_{new} CE_A  +  lambda_r * mean_{replay} CE_A  +  lambda_d * T^2 * mean_{replay} KL(p_T^teacher || p_T^student)

CE_A: softmax restricted to the class set ``support`` (A_k = S_k u C_new,k for mode ``active``, C_seen for ``seen``,
None = every output row for the legacy mode ``all``): logits outside get -inf, so they get no direct CE gradient
[L.2]. Every label must lie in the support (ValueError). The two CE terms are separate means; a part with no items
in the batch is omitted (0), never divided by zero [L.3]. KD [L.5]: replay items only, teacher and student softmax
over ``kd_classes`` = all of C_old (protocol-global), KL(teacher || student) * T^2, batch mean.
Masking does NOT keep inactive rows fixed (Adam moments, other terms, backbone drift); ``RowFreezer`` does [L.6].
"""

import torch
import torch.nn.functional as F


def support_mask(n_classes, support, device):
    """Boolean [C] mask of the support (None -> all rows)."""
    if support is None:
        return torch.ones(n_classes, dtype=torch.bool, device=device)
    m = torch.zeros(n_classes, dtype=torch.bool, device=device)
    if len(support):
        m[torch.as_tensor(sorted(int(c) for c in support), device=device)] = True
    return m


def masked_ce(logits, y, support):
    """[L.2] mean_i (logsumexp_{c in support} z_ic - z_iy) ; ValueError if a label is outside the support."""
    m = support_mask(logits.shape[1], support, logits.device)
    if not bool(m[y].all()):
        raise ValueError("a target label is outside the CE support")
    return F.cross_entropy(logits.float().masked_fill(~m[None, :], float("-inf")), y)


def loss_terms(logits, y, is_replay, support=None, teacher_logits=None, kd_classes=(), temperature=2.0):
    """Unweighted terms {"new_ce", "replay_ce", "kd"} (zero-dim tensors; 0 when the part is empty).
    ``teacher_logits``: frozen-teacher logits on the replay items (same order)."""
    logits = logits.float()
    zero = logits.new_zeros(())
    new, rep = ~is_replay, is_replay
    terms = {"new_ce": masked_ce(logits[new], y[new], support) if new.any() else zero,
             "replay_ce": masked_ce(logits[rep], y[rep], support) if rep.any() else zero,
             "kd": zero}
    if teacher_logits is not None and rep.any() and len(kd_classes) > 1:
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
