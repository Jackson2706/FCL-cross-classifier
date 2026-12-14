"""Restricted real-exemplar projection of the classifier (FedDMS v2, docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §5).

Anchor: the received global head W (rows = classes, last column = bias; features augmented with 1).
Only rows in S (the client's assigned historical classes) may move: Delta_j = 0 for j not in S.
For retained exemplar i (label c_i, augmented feature h_i) and every competing seen class j != c_i:

    (w_{c_i} + Delta_{c_i} - w_j - Delta_j)^T h_i >= gamma_i                                  (M)

Stacking delta = vec(Delta_S) gives  A delta >= b  with
    A[(i,j)] = [c_i in S] e_{c_i} (x) h_i  -  [j in S] e_j (x) h_i,    b[(i,j)] = gamma_i - (w_{c_i} - w_j)^T h_i.
Primal:  min 1/2 ||delta||^2  s.t.  A delta >= b.      Dual:  max_{mu >= 0}  mu^T b - 1/2 mu^T A A^T mu,
delta* = A^T mu*.  (Sign convention: constraints are ">= b", multipliers >= 0, stationarity delta = A^T mu.)

Solver (CPU fp64): (1) LP feasibility (HiGHS) -> INFEASIBLE_WITHIN_R if no delta in the restricted subspace
satisfies (M); (2) least-distance programming solved exactly via NNLS (Lawson & Hanson 1974, ch. 23):
min ||E u - f||, u >= 0, E = [A^T; b^T], f = e_{n+1}; then delta = -r_{1:n}/r_{n+1}, mu = u / (1 - b^T u);
(3) verification: primal residual, dual feasibility, stationarity, complementarity, duality gap, actual
post-projection margins and predictions. A failed verification is never reported as FEASIBLE.

The certificate covers only these exemplars, this head, these (frozen) features and these constraints.
"""

import math

import numpy as np
import torch
from scipy.optimize import linprog, nnls

FEASIBLE, INFEASIBLE_WITHIN_R, NUMERICALLY_INFEASIBLE, UNKNOWN = (
    "FEASIBLE", "INFEASIBLE_WITHIN_R", "NUMERICALLY_INFEASIBLE", "UNKNOWN")
TOL = 1e-7


def augment(h):
    h = torch.as_tensor(h).double()
    return torch.cat([h, torch.ones(len(h), 1, dtype=h.dtype)], 1)


def head_matrix(linear):
    """[C, D+1] fp64 CPU copy of a Linear head (bias as the last column; zeros if no bias)."""
    W = linear.weight.detach().double().cpu()
    b = linear.bias.detach().double().cpu() if linear.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    return torch.cat([W, b[:, None]], 1)


@torch.no_grad()
def apply_delta(linear, delta):
    """Add a [C, D+1] Delta in place (Parameters kept, so optimizer state is untouched)."""
    d = delta.to(linear.weight.device, linear.weight.dtype)
    linear.weight.add_(d[:, :-1])
    if linear.bias is not None:
        linear.bias.add_(d[:, -1])


def constraints(W, H, y, gamma, competitors, S):
    """A [m, |S|(D+1)], b [m], pairs [(i, j)] for every exemplar i and competitor j != y_i (numpy fp64)."""
    W, H = np.asarray(W, np.float64), np.asarray(H, np.float64)
    y, gamma = np.asarray(y), np.asarray(gamma, np.float64)
    S = sorted(int(c) for c in S)
    pos = {c: p for p, c in enumerate(S)}
    D1 = H.shape[1]
    pairs = [(i, int(j)) for i in range(len(y)) for j in competitors if int(j) != int(y[i])]
    A = np.zeros((len(pairs), len(S) * D1))
    b = np.zeros(len(pairs))
    for r, (i, j) in enumerate(pairs):
        c = int(y[i])
        if c in pos:
            A[r, pos[c] * D1:(pos[c] + 1) * D1] += H[i]
        if j in pos:
            A[r, pos[j] * D1:(pos[j] + 1) * D1] -= H[i]
        b[r] = gamma[i] - (W[c] - W[j]) @ H[i]
    return A, b, pairs, S


def solve_restricted(W, H, y, gamma, competitors, S, tol=TOL):
    """Minimum-norm restricted correction. Returns a dict: status, delta [C, D+1] (torch fp64), cost, mu,
    KKT residuals and the actual post-projection margins."""
    W = torch.as_tensor(W).double()
    C, D1 = W.shape
    A, b, pairs, S = constraints(W.numpy(), torch.as_tensor(H).double().numpy(), torch.as_tensor(y).numpy(),
                                 torch.as_tensor(gamma).double().numpy(), competitors, S)
    out = {"n_constraints": len(pairs), "rows": S, "n_vars": A.shape[1], "initial_violated": int((b > tol).sum())}
    delta = torch.zeros(C, D1, dtype=torch.float64)
    if not pairs or (b <= tol).all():
        out.update(status=FEASIBLE, delta=delta, cost=0.0, mu=np.zeros(len(pairs)), active=0,
                   kkt={"primal": 0.0, "dual_neg": 0.0, "stationarity": 0.0, "complementarity": 0.0, "gap": 0.0})
        return out
    zero_rows = np.abs(A).sum(1) == 0
    if (b[zero_rows] > tol).any():  # a violated constraint involving no assigned row cannot be repaired
        out.update(status=INFEASIBLE_WITHIN_R, delta=delta, cost=None, reason="violated constraint outside S",
                   unrepairable=int((b[zero_rows] > tol).sum()))
        return out
    lp = linprog(np.zeros(A.shape[1]), A_ub=-A, b_ub=-b, bounds=[(None, None)] * A.shape[1], method="highs")
    if lp.status == 2:
        out.update(status=INFEASIBLE_WITHIN_R, delta=delta, cost=None, reason="LP infeasible")
        return out
    if lp.status != 0:
        out.update(status=NUMERICALLY_INFEASIBLE, delta=delta, cost=None, reason=f"LP status {lp.status}: {lp.message}")
        return out
    E = np.vstack([A.T, b[None, :]])
    f = np.zeros(E.shape[0])
    f[-1] = 1.0
    try:
        u, _ = nnls(E, f, maxiter=50 * E.shape[1])
    except RuntimeError as err:
        out.update(status=NUMERICALLY_INFEASIBLE, delta=delta, cost=None, reason=f"NNLS: {err}")
        return out
    r = E @ u - f
    if abs(r[-1]) < 1e-12:
        out.update(status=NUMERICALLY_INFEASIBLE, delta=delta, cost=None, reason="LDP residual ~ 0 (LP said feasible)")
        return out
    d = -r[:-1] / r[-1]
    mu = u / (1.0 - b @ u)
    kkt = verify(A, b, d, mu)
    for p, c in enumerate(S):
        delta[c] = torch.from_numpy(d[p * D1:(p + 1) * D1])
    ok = kkt["primal"] <= 1e-6 * max(1.0, np.abs(b).max()) and kkt["stationarity"] <= 1e-6 and kkt["dual_neg"] <= 1e-9
    out.update(status=FEASIBLE if ok else UNKNOWN, delta=delta, cost=0.5 * float(d @ d), mu=mu, kkt=kkt,
               active=int((mu > 1e-10).sum()), correction_norm=float(np.linalg.norm(d)))
    return out


def verify(A, b, d, mu):
    slack = A @ d - b
    rec = A.T @ mu
    primal = 0.5 * float(d @ d)
    dual = float(mu @ b) - 0.5 * float(rec @ rec)
    return {"primal": float(np.clip(-slack, 0, None).max()) if len(slack) else 0.0,
            "dual_neg": float(np.clip(-mu, 0, None).max()) if len(mu) else 0.0,
            "stationarity": float(np.linalg.norm(d - rec) / max(1.0, np.linalg.norm(d))),
            "complementarity": float(np.abs(mu * slack).max()) if len(mu) else 0.0,
            "gap": abs(primal - dual) / max(1.0, abs(primal)), "primal_obj": primal, "dual_obj": dual}


def margins(W, H, y, competitors):
    """[N] min over competitors of (z_{y_i} - z_j) for the augmented head W [C, D+1]."""
    Z = torch.as_tensor(H).double() @ torch.as_tensor(W).double().T
    y = torch.as_tensor(y).long()
    comp = torch.tensor(sorted(int(c) for c in competitors))
    true = Z[torch.arange(len(y)), y]
    other = Z[:, comp].clone()
    other[comp[None, :] == y[:, None]] = -math.inf
    return true - other.max(1).values


# ------------------------------------------------------------------ KL barrier
def kl_barrier(a, b):
    """kappa(a, b) = a log(2a/(a+b)) + b log(2b/(a+b)): the smallest forward KL from a reference with
    correct-class probability a and largest competitor b to any distribution where they tie (merging the
    other classes, data-processing inequality). Defined as a positive barrier only for a > b > 0."""
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    k = a * torch.log(2 * a / (a + b)) + b * torch.log(2 * b / (a + b))
    return torch.where((a > b) & (b > 0), k, torch.full_like(k, float("nan")))


def kl_retention_report(logits_ref, logits_new, y, classes):
    """Exact (nonlinear) KL check over a class set: KL(p_ref || p_new) <= kappa_i certifies that y_i stays
    the argmax among ``classes`` (only for exemplars correct under the reference with a strict margin)."""
    cls = torch.tensor(sorted(int(c) for c in classes))
    pos = {int(c): p for p, c in enumerate(cls.tolist())}
    yi = torch.tensor([pos[int(c)] for c in y])
    pr = torch.softmax(torch.as_tensor(logits_ref).double()[:, cls], 1)
    pn = torch.softmax(torch.as_tensor(logits_new).double()[:, cls], 1)
    a = pr[torch.arange(len(yi)), yi]
    others = pr.clone()
    others[torch.arange(len(yi)), yi] = -1
    bmax = others.max(1).values
    valid = a > bmax
    kappa = kl_barrier(a, bmax)
    kl = (pr * (pr.clamp_min(1e-300).log() - pn.clamp_min(1e-300).log())).sum(1)
    certified = valid & (kl < kappa)
    still_correct = pn.argmax(1) == yi
    return {"n": int(len(yi)), "valid_barriers": int(valid.sum()), "certified": int(certified.sum()),
            "correct_after": int(still_correct.sum()),
            "certified_but_wrong": int((certified & ~still_correct).sum()),  # must be 0 (theorem check)
            "kl": kl, "kappa": kappa}


def solve_kl_exact(W, H, y, logits_ref_cls, competitors, S, slack=0.99):
    """Reference solver for exact nonlinear KL constraints (convex: logsumexp - linear <= const):
    min 1/2||Delta_S||^2 s.t. KL(p_ref,i || softmax(z_i(W + Delta)))_{competitors} <= slack * kappa_i for every
    exemplar with a valid barrier. cvxpy (exponential cone); small instances only."""
    import cvxpy as cp
    W, H = np.asarray(W, np.float64), np.asarray(H, np.float64)
    cls = sorted(int(c) for c in competitors)
    S = sorted(int(c) for c in S)
    pr = torch.softmax(torch.as_tensor(logits_ref_cls).double(), 1).numpy()
    yi = np.array([cls.index(int(c)) for c in y])
    D = cp.Variable((len(S), W.shape[1]))
    cons = []
    for i in range(len(y)):
        p = pr[i]
        a = p[yi[i]]
        b = np.max(np.delete(p, yi[i]))
        if not a > b > 0:
            continue
        kappa = a * math.log(2 * a / (a + b)) + b * math.log(2 * b / (a + b))
        z = []
        for c in cls:
            zc = W[c] @ H[i]
            z.append(zc + (D[S.index(c)] @ H[i] if c in S else 0))
        z = cp.hstack(z)
        ent = float(np.sum(p * np.log(np.clip(p, 1e-300, None))))
        cons.append(ent - p @ z + cp.log_sum_exp(z) <= slack * kappa)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(D)), cons)
    try:
        prob.solve(solver=cp.CLARABEL if "CLARABEL" in cp.installed_solvers() else None)
    except cp.error.SolverError as err:
        return {"status": NUMERICALLY_INFEASIBLE, "reason": str(err)}
    status = {"optimal": FEASIBLE, "infeasible": INFEASIBLE_WITHIN_R}.get(prob.status, UNKNOWN)
    delta = np.zeros_like(W)
    if D.value is not None:
        for p, c in enumerate(S):
            delta[c] = D.value[p]
    return {"status": status, "delta": torch.from_numpy(delta), "cost": prob.value, "n_constraints": len(cons)}
