"""Joint global classifier reconstruction, M3 Stage II [R.1]-[R.7] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §6).

  F(Wb) = sum_{c in C_rec} omega_c R_c(Wb) + mu/2 ||Wb_S - Wb0_S||^2,   R_c = (1/N_c) sum_k sum_{x in Q_kc} CE(Wb hb, c; seen)
  F_k(Wb) = sum_c (omega_c / N_c) sum_{x in Q_kc} CE   ->   grad F = sum_k grad F_k + mu (Wb - Wb0)  on free rows S

Client side (``ClientTerm``): holds its frozen-encoder features {c: Hb_c} (never sent), reports (N_kc, sum ||hb||^2)
once, then at every iterate returns the scalar F_k and the analytic gradient sum_c (omega_c/N_c) sum (p - e_c) hb^T
[R.5] on the free rows. Server side (``reconstruct``): sums the client gradients with NO extra weighting, adds the
proximal gradient ONCE, steps eta = scale / L_hat with L_hat = 1/2 sum_c (omega_c/N_c) sum ||hb||^2 + mu [R.6].
Rows outside ``seen`` (future classes) are never read or written. Shapes: Wb [C, d+1] float64.
"""

import math
import types

import torch
from flcore.feddms_v2 import geometry as G

SCHEDULES = ("off", "round", "boundary", "every_J")


def due(schedule, round_in_task, rounds_per_task, every=1):
    """[R.7] Whether reconstruction runs after round ``round_in_task`` (0-based) of a task."""
    last = round_in_task == rounds_per_task - 1
    if schedule == "off":
        return False
    if schedule == "round":
        return True
    if schedule == "boundary":
        return last
    if schedule == "every_J":
        if int(every) < 1:
            raise ValueError("every_J needs J >= 1")
        return last or (round_in_task + 1) % int(every) == 0
    raise ValueError(f"unknown reconstruction schedule {schedule!r} {SCHEDULES}")


class ClientTerm:
    """One reconstruction client; the per-example features {c: Hb_c [n_c, d+1]} stay private to it."""

    def __init__(self, feats):
        self._feats = {int(c): h.double() for c, h in feats.items() if len(h)}

    def handle(self):
        """What the server receives: the two message types of [R.4] and nothing else. shortcut: a single-process
        simulator cannot enforce the boundary (closures are inspectable); the server code calls only these two."""
        return types.SimpleNamespace(stats=self.stats, term=self.term)

    def stats(self):
        """{c: (n_kc, sum ||hb||^2)} -- 2 scalars per class, the only data-dependent upload besides gradients."""
        return {c: (int(len(h)), float((h * h).sum())) for c, h in self._feats.items()}

    def term(self, Wb, seen, coef, free):
        """(F_k, grad F_k [C, d+1] zero outside ``free``). ``coef`` {c: omega_c / N_c}."""
        grad = torch.zeros_like(Wb, dtype=torch.float64)
        F = 0.0
        seen = [int(c) for c in seen]
        idx = torch.as_tensor(seen)
        for c, h in self._feats.items():
            if c not in coef:
                continue
            y = torch.full((len(h),), c, dtype=torch.long)
            w = torch.full((len(h),), float(coef[c]), dtype=torch.float64)
            F += float(G.ce_loss(h, y, Wb, seen, w))
            grad[idx] += G.ce_grad(h, y, Wb, seen, w)
        mask = torch.zeros(Wb.shape[0], dtype=torch.bool)
        mask[torch.as_tensor(sorted(free), dtype=torch.long)] = True
        grad[~mask] = 0.0
        return F, grad


def setup(stats, seen, weighting="class", freeze_missing=True):
    """Fixed per solve: N_c, C_rec, omega, coef = omega/N, free rows, L_hat_CE [R.2]-[R.3], [R.6]."""
    seen = sorted(int(c) for c in seen)
    N = {c: sum(s.get(c, (0, 0.0))[0] for s in stats) for c in seen}
    sq = {c: sum(s.get(c, (0, 0.0))[1] for s in stats) for c in seen}
    C_rec = [c for c in seen if N[c] > 0]
    missing = [c for c in seen if N[c] == 0]
    if not C_rec:
        return None
    if weighting == "class":
        omega = {c: 1.0 / len(C_rec) for c in C_rec}
    elif weighting == "sample":
        tot = sum(N[c] for c in C_rec)
        omega = {c: N[c] / tot for c in C_rec}
    else:
        raise ValueError("weighting must be class or sample")
    coef = {c: omega[c] / N[c] for c in C_rec}
    free = C_rec if freeze_missing else seen
    L_ce = 0.5 * sum(coef[c] * sq[c] for c in C_rec)
    return {"seen": seen, "N": N, "C_rec": C_rec, "missing": missing, "omega": omega, "coef": coef,
            "free": sorted(free), "L_ce": L_ce}


def objective(terms_out, Wb, Wb0, free, mu):
    F = sum(f for f, _ in terms_out)
    rows = torch.as_tensor(sorted(free), dtype=torch.long)
    diff = (Wb - Wb0)[rows]
    F += 0.5 * mu * float((diff * diff).sum())
    g = sum(gk for _, gk in terms_out)
    g[rows] += mu * diff  # proximal gradient, added once at the server
    return F, g


def reconstruct(Wb0, clients, seen, mu=0.01, iters=10, lr_scale=1.0, weighting="class", freeze_missing=True,
                grad_tol=0.0):
    """Full-gradient descent on F from Wb0 [C, d+1]. ``clients`` list of ClientTerm (fixed cohort). Returns
    (Wb_final float64 or None if skipped, log). Raises on invalid hyper-parameters."""
    if not mu > 0:
        raise ValueError("reconstruction needs mu > 0")
    if not 0 < lr_scale < 2:
        raise ValueError("lr_scale must lie in (0, 2)")
    if int(iters) < 1:
        raise ValueError("iters must be >= 1")
    client_stats = [c.stats() for c in clients]  # one statistics message per client, cached for accounting
    cfg = setup(client_stats, seen, weighting, freeze_missing)
    if cfg is None or not cfg["free"]:
        return None, {"skipped": "no reconstruction data (C_rec empty)"}
    if not math.isfinite(cfg["L_ce"]) or not torch.isfinite(Wb0).all():
        return None, {"failed": "non-finite client statistics or initial head", "N": cfg["N"]}
    L_hat = cfg["L_ce"] + mu
    eta = lr_scale / L_hat
    Wb0 = Wb0.double()
    W = Wb0.clone()
    log = {"N": cfg["N"], "C_rec": cfg["C_rec"], "missing": cfg["missing"], "free": cfg["free"],
           "omega": cfg["omega"], "L_hat": L_hat, "kappa_bound": L_hat / mu, "eta": eta, "F": [], "grad_norm": [],
           "descent_violations": 0, "clients": len(clients), "evaluations": 0, "client_stats": client_stats}

    def evaluate(Wc):  # one round trip: head down, (F_k, grad F_k) up, per client
        log["evaluations"] += 1
        return objective([c.term(Wc, cfg["seen"], cfg["coef"], cfg["free"]) for c in clients], Wc, Wb0,
                         cfg["free"], mu)

    def finite(F_, g_, W_):
        return math.isfinite(F_) and bool(torch.isfinite(g_).all()) and bool(torch.isfinite(W_).all())

    F, g = evaluate(W)
    if not finite(F, g, W):
        return None, dict(log, failed="non-finite objective or gradient at the initial head")
    stop = "iterations"
    for _ in range(int(iters)):
        gn = float(g.norm())
        log["F"].append(F), log["grad_norm"].append(gn)
        if gn <= grad_tol:
            stop = "grad_tol"
            break
        W = W - eta * g
        F_new, g_new = evaluate(W)
        if not finite(F_new, g_new, W):  # a NaN fails every comparison: test explicitly (Codex R3 #3)
            return None, dict(log, failed="non-finite objective, gradient or iterate")
        if F_new > F - eta * (1 - eta * L_hat / 2) * gn ** 2 + 1e-9 * max(1.0, abs(F)):
            log["descent_violations"] += 1  # impossible in exact arithmetic for scale in (0, 2) [R.6]
        F, g = F_new, g_new
    log["F"].append(F), log["grad_norm"].append(float(g.norm()))
    log["stop"] = stop
    log["row_change_norm"] = float((W - Wb0).norm())
    return W, log


def centralized(Wb, Hb, y, Wb0, seen, coef, free, mu):
    """Reference: the same objective/gradient from pooled features (artificial-tensor tests only)."""
    w = torch.as_tensor([coef[int(c)] for c in y.tolist()], dtype=torch.float64)
    F = float(G.ce_loss(Hb, y, Wb, seen, w))
    g = torch.zeros_like(Wb, dtype=torch.float64)
    g[torch.as_tensor(seen)] = G.ce_grad(Hb, y, Wb, seen, w)
    mask = torch.zeros(Wb.shape[0], dtype=torch.bool)
    mask[torch.as_tensor(sorted(free))] = True
    g[~mask] = 0.0
    return objective([(F, g)], Wb, Wb0.double(), free, mu)
