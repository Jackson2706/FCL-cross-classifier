"""Optional QP / KL extensions [Q.1]-[Q.10] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §7). OFF in the core method.

Loss-QP (assignment geometry, [Q.1]-[Q.5]):  C(S) = min 1/2||delta||^2  s.t.  G_S^T delta <= -r_S.
  Dual  max_{mu>=0} mu^T r - 1/2 mu^T H mu,  H = G^T G,  delta* = -G mu*.  Needs only (H, r): exact active-set
  enumeration over the (small) constraint set, valid for every residual sign and singular H.
Margin-QP ([Q.6]-[Q.8]):  min 1/2||Delta||^2  s.t.  A Delta >= b ;  dual max_{lam>=0} lam^T b - 1/2 lam^T A A^T lam,
  Delta* = A^T lam*.  Centralized solver = artificial-tensor reference only. Bounded Phase I, slack variant.
Distributed dual [Q.9]: off-line reference, never wired into training (formulation I8).
KL barrier [Q.10]: per-example top-1 preservation on a common support; mean KL certifies nothing per example.
Statuses: FEASIBLE / INFEASIBLE / INFEASIBLE_WITHIN_BOUND / NUMERICAL_FAILURE / UNKNOWN; solver failure is never
reported as mathematical infeasibility.
"""

import itertools
import math

import numpy as np
import torch
from scipy.optimize import linprog, nnls

FEASIBLE, INFEASIBLE, INFEASIBLE_WITHIN_BOUND, NUMERICAL_FAILURE, UNKNOWN = (
    "FEASIBLE", "INFEASIBLE", "INFEASIBLE_WITHIN_BOUND", "NUMERICAL_FAILURE", "UNKNOWN")
TOL = 1e-9


def augment(h):
    h = torch.as_tensor(h).double()
    return torch.cat([h, torch.ones(len(h), 1, dtype=h.dtype)], 1)


def head_matrix(linear):
    """[C, d+1] float64 CPU copy of a Linear head (bias as the last column)."""
    W = linear.weight.detach().double().cpu()
    b = linear.bias.detach().double().cpu() if linear.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    return torch.cat([W, b[:, None]], 1)


# ------------------------------------------------------------- loss-QP [Q.1]-[Q.5]
def loss_qp(H, r, tol=1e-9):
    """C(S) from the Gram H [s, s] and residuals r [s]. Returns {status, cost, mu}. Exact: the KKT point is found by
    enumerating active sets A (H_AA mu_A = r_A, mu_A >= 0, H_iA mu_A >= r_i for all i); with H PSD the first KKT point
    is optimal. No KKT point: INFEASIBLE if certified by Farkas (mu >= 0, H mu = 0, r^T mu > 0), else
    NUMERICAL_FAILURE. Practical for s <= ~12."""
    H0, r0 = np.asarray(H, np.float64), np.asarray(r, np.float64)
    if len(r0) == 0 or (r0 <= tol).all():
        return {"status": FEASIBLE, "cost": 0.0, "mu": np.zeros(len(r0))}
    # Zero gradients (||g_i|| < tau_g, as in [G.3]) cannot move: r_i > tol is infeasible, else the row is vacuous.
    # The remaining rows are normalised to unit gradients, so tolerances are per constraint (Codex R4 #6).
    zero = np.diag(H0) < 1e-20
    if (r0[zero] > tol).any():
        return {"status": INFEASIBLE, "cost": math.inf, "mu": None}
    live = np.flatnonzero(~zero)
    out = _loss_qp_unit(H0[np.ix_(live, live)], r0[live], tol)
    if out["mu"] is not None:
        mu = np.zeros(len(r0))
        mu[live] = out["mu"]
        out["mu"] = mu
    return out


def _loss_qp_unit(H, r, tol):
    d = np.sqrt(np.diag(H))
    r_orig = r
    H, r = H / np.outer(d, d), r / d
    s = len(r)
    if (r_orig <= tol).all():
        return {"status": FEASIBLE, "cost": 0.0, "mu": np.zeros(s)}
    scale = 1.0

    def row_tol(mu):  # per-constraint scale: a huge entry of one row must not loosen another (Codex R3 #6)
        return 1e-8 * np.maximum.reduce([np.ones(s), np.abs(r), np.abs(H) @ np.abs(mu)])

    for size in range(1, s + 1):
        for A in itertools.combinations(range(s), size):
            A = list(A)
            HAA = H[np.ix_(A, A)]
            muA, *_ = np.linalg.lstsq(HAA, r[A], rcond=None)
            if (muA < -tol).any():
                continue
            mu = np.zeros(s)
            mu[A] = np.clip(muA, 0, None)
            slack, t = H @ mu - r, row_tol(mu)
            # KKT: active rows tight, all rows feasible, complementarity mu_i * slack_i = 0
            # normalised rows for conditioning; primal feasibility is accepted only in original units (Codex R5 #6)
            # feasible in both normalised and original units (Codex R5 #6, R6)
            if (np.abs(slack[A]) <= t[A]).all() and (slack >= -t).all() \
                    and (slack * d >= -1e-8 * np.maximum(1.0, np.abs(r_orig))).all() \
                    and (np.abs(mu * slack) <= t * (1 + mu)).all():
                return {"status": FEASIBLE, "cost": 0.5 * float(mu @ H @ mu), "mu": mu / d}  # mu of the original rows
    # Farkas: primal infeasible iff exists mu >= 0 with G mu = 0 (H mu = 0) and r^T mu > 0
    lp = linprog(-r, A_eq=H, b_eq=np.zeros(s), bounds=[(0, 1)] * s, method="highs")
    if lp.status == 0 and -lp.fun > 1e-9 * scale:
        return {"status": INFEASIBLE, "cost": math.inf, "mu": None}
    return {"status": NUMERICAL_FAILURE, "cost": None, "mu": None}


def two_objective_closed(u1, u2, rho):
    """Spec §9.3 closed form; valid ONLY for u1, u2 > 0 and |rho| < 1 (formulation I2). Test oracle."""
    if not (u1 > 0 and u2 > 0 and -1 < rho < 1):
        raise ValueError("closed form needs u1, u2 > 0 and |rho| < 1")
    if rho * u1 >= u2:
        return 0.5 * u1 ** 2
    if rho * u2 >= u1:
        return 0.5 * u2 ** 2
    return (u1 ** 2 + u2 ** 2 - 2 * rho * u1 * u2) / (2 * (1 - rho ** 2))


def restricted_gram(grads, mask):
    """[Q.4] H^restricted = G^T P P^T G for a coordinate restriction P (``mask`` bool over the flattened parameter):
    computed directly from the masked gradients."""
    G = torch.stack([g.flatten().double()[mask.flatten()] for g in grads], dim=1)
    return G.T @ G


# ---------------------------------------------------------- margin-QP [Q.6]-[Q.8]
def margin_gamma(d_ref, gamma_max, rho_m):
    """[Q.6] gamma_i = min(gamma_max, rho_m d_ref) for d_ref > 0; None (no constraint) otherwise."""
    if not 0 < rho_m < 1:
        raise ValueError("rho_m must lie in (0, 1)")
    return min(float(gamma_max), float(rho_m) * float(d_ref)) if d_ref > 0 else None


def margins(W, H, y, competitors):
    """[n] min over competitors j != y_i of (z_{y_i} - z_j) for the augmented head W [C, d+1]."""
    Z = torch.as_tensor(H).double() @ torch.as_tensor(W).double().T
    y = torch.as_tensor(y).long()
    comp = torch.tensor(sorted(int(c) for c in competitors))
    true = Z[torch.arange(len(y)), y]
    other = Z[:, comp].clone()
    other[comp[None, :] == y[:, None]] = -math.inf
    return true - other.max(1).values


def constraints(W, H, y, gamma, competitors, rows=None):
    """[Q.6] A [m, |rows|(d+1)], b [m]: A Delta >= b <=> (w_y + D_y - w_j - D_j)^T h_i >= gamma_i for every competitor
    j != y_i. ``rows`` = the movable rows (default: all competitors); exemplars with gamma None are skipped."""
    W, H = np.asarray(W, np.float64), np.asarray(H, np.float64)
    rows = sorted(int(c) for c in (competitors if rows is None else rows))
    pos = {c: p for p, c in enumerate(rows)}
    D1 = H.shape[1]
    pairs = [(i, int(j)) for i in range(len(y)) if gamma[i] is not None for j in competitors if int(j) != int(y[i])]
    A, b = np.zeros((len(pairs), len(rows) * D1)), np.zeros(len(pairs))
    for r, (i, j) in enumerate(pairs):
        c = int(y[i])
        if c in pos:
            A[r, pos[c] * D1:(pos[c] + 1) * D1] += H[i]
        if j in pos:
            A[r, pos[j] * D1:(pos[j] + 1) * D1] -= H[i]
        b[r] = float(gamma[i]) - (W[c] - W[j]) @ H[i]
    return A, b, pairs, rows


def kkt(A, b, d, lam):
    slack = A @ d - b
    rec = A.T @ lam
    primal, dual = 0.5 * float(d @ d), float(lam @ b) - 0.5 * float(rec @ rec)
    return {"primal_violation": float(np.clip(-slack, 0, None).max()) if len(slack) else 0.0,
            "dual_negative": float(np.clip(-lam, 0, None).max()) if len(lam) else 0.0,
            "stationarity": float(np.linalg.norm(d - rec) / max(1.0, np.linalg.norm(d))),
            "complementarity": float(np.abs(lam * slack).max()) if len(lam) else 0.0,
            "gap": abs(primal - dual) / max(1.0, abs(primal)), "primal_obj": primal, "dual_obj": dual}


def margin_qp(A, b, tol=1e-7):
    """[Q.7] Centralized reference: min 1/2||D||^2 s.t. A D >= b. LP feasibility (HiGHS), then the least-distance
    program by NNLS (Lawson & Hanson ch. 23): min ||E u - f||, u >= 0, E = [A^T; b^T], f = e_last;
    D = -r_{:-1}/r_last, lam = u / (1 - b^T u); KKT verified (else UNKNOWN)."""
    A, b = np.asarray(A, np.float64), np.asarray(b, np.float64)
    n = A.shape[1]
    if len(b) == 0 or (b <= tol).all():
        return {"status": FEASIBLE, "delta": np.zeros(n), "lam": np.zeros(len(b)), "cost": 0.0}
    zero = np.abs(A).sum(1) == 0
    if (b[zero] > tol).any():
        return {"status": INFEASIBLE, "reason": "violated constraint with a zero row"}
    lp = linprog(np.zeros(n), A_ub=-A, b_ub=-b, bounds=[(None, None)] * n, method="highs")
    if lp.status == 2:
        return {"status": INFEASIBLE, "reason": "LP infeasible"}
    if lp.status != 0:
        return {"status": NUMERICAL_FAILURE, "reason": f"LP status {lp.status}"}
    E = np.vstack([A.T, b[None, :]])
    f = np.zeros(E.shape[0])
    f[-1] = 1.0
    try:
        u, _ = nnls(E, f, maxiter=50 * E.shape[1])
    except RuntimeError as err:
        return {"status": NUMERICAL_FAILURE, "reason": f"NNLS: {err}"}
    r = E @ u - f
    if abs(r[-1]) < 1e-12:
        return {"status": NUMERICAL_FAILURE, "reason": "LDP residual ~ 0 although the LP is feasible"}
    d = -r[:-1] / r[-1]
    lam = u / (1.0 - b @ u)
    k = kkt(A, b, d, lam)
    ok = k["primal_violation"] <= 1e-6 * max(1.0, np.abs(b).max()) and k["stationarity"] <= 1e-6 \
        and k["dual_negative"] <= 1e-9
    return {"status": FEASIBLE if ok else UNKNOWN, "delta": d, "lam": lam, "cost": 0.5 * float(d @ d), "kkt": k}


def phase1_bound(A, b, R, y):
    """[Q.8] Lower bound b^T y - R ||A^T y|| on min{s : A D + s1 >= b, ||D|| <= R, s >= 0} for y >= 0, 1^T y <= 1."""
    y = np.asarray(y, np.float64)
    if (y < -1e-12).any() or y.sum() > 1 + 1e-12:
        raise ValueError("y must satisfy y >= 0 and 1^T y <= 1")
    return float(b @ y - R * np.linalg.norm(np.asarray(A).T @ y))


def bounded_phase1(A, b, R, tol=1e-8):
    """[Q.8] Solve the bounded Phase I and its dual (cvxpy). INFEASIBLE_WITHIN_BOUND only when the verified dual
    bound is > tol (it does not establish unrestricted infeasibility)."""
    import cvxpy as cp
    A, b = np.asarray(A, np.float64), np.asarray(b, np.float64)
    y = cp.Variable(len(b))
    prob = cp.Problem(cp.Maximize(b @ y - R * cp.norm(A.T @ y, 2)), [y >= 0, cp.sum(y) <= 1])
    try:
        prob.solve()
    except cp.error.SolverError as err:
        return {"status": NUMERICAL_FAILURE, "reason": str(err)}
    if y.value is None:
        return {"status": UNKNOWN}
    yv = np.clip(y.value, 0, None)
    yv = yv / max(1.0, yv.sum())
    bound = phase1_bound(A, b, R, yv)
    return {"status": INFEASIBLE_WITHIN_BOUND if bound > tol else UNKNOWN, "bound": bound, "y": yv}


def slack_qp(A, b, lam_s):
    """[Q.8] min 1/2||D||^2 + lam_s sum xi s.t. A D + xi >= b, xi >= 0 (lam_s > 0). Positive slack = the margin
    constraint is NOT guaranteed (never labelled exact preservation)."""
    import cvxpy as cp
    if not lam_s > 0:
        raise ValueError("lam_s must be > 0")
    A, b = np.asarray(A, np.float64), np.asarray(b, np.float64)
    D, xi = cp.Variable(A.shape[1]), cp.Variable(len(b))
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(D) + lam_s * cp.sum(xi)), [A @ D + xi >= b, xi >= 0])
    prob.solve()
    if D.value is None:
        return {"status": NUMERICAL_FAILURE}
    viol = int((xi.value > 1e-6).sum())
    return {"status": FEASIBLE if viol == 0 else "SLACK_VIOLATION", "delta": D.value, "xi": xi.value,
            "violated_constraints": viol, "exact_preservation": viol == 0}


def distributed_dual(blocks, iters=5000, eta=None, tol=1e-7):
    """[Q.9] Off-line reference. Client k holds (A_k, b_k); messages are A_k^T lam_k (aggregated) -- these leak
    weighted feature sums (no privacy claim). lam_k <- [lam_k + eta (b_k - A_k D)]_+, D = sum_k A_k^T lam_k,
    0 < eta < 2 / ||A A^T|| for the stacked A. Status UNKNOWN unless KKT holds within tol at the last iterate."""
    A = np.vstack([a for a, _ in blocks])
    b = np.concatenate([bb for _, bb in blocks])
    if not np.abs(A).sum():
        return {"status": FEASIBLE if (b <= tol).all() else INFEASIBLE, "delta": np.zeros(A.shape[1])}
    L = np.linalg.norm(A @ A.T, 2)
    eta = 1.0 / L if eta is None else float(eta)
    if not 0 < eta < 2 / L:
        raise ValueError("eta must lie in (0, 2/||A A^T||)")
    lams = [np.zeros(len(bb)) for _, bb in blocks]
    for _ in range(int(iters)):
        D = sum(a.T @ lam for (a, _), lam in zip(blocks, lams))
        lams = [np.clip(lam + eta * (bb - a @ D), 0, None) for (a, bb), lam in zip(blocks, lams)]
    D = sum(a.T @ lam for (a, _), lam in zip(blocks, lams))
    k = kkt(A, b, D, np.concatenate(lams))
    ok = k["primal_violation"] <= tol * max(1.0, np.abs(b).max()) and k["gap"] <= 1e-6
    return {"status": FEASIBLE if ok else UNKNOWN, "delta": D, "lam": np.concatenate(lams), "kkt": k}


# ------------------------------------------------------------------ KL [Q.10]
def kl_barrier(a, b):
    """kappa(a, b) = a log(2a/(a+b)) + b log(2b/(a+b)) for a > b >= 0 (0 log 0 = 0); NaN where a <= b."""
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    s = a + b
    ta = torch.where(a > 0, a * torch.log(2 * a / s), torch.zeros_like(a))
    tb = torch.where(b > 0, b * torch.log(2 * b / s.clamp_min(1e-300)), torch.zeros_like(b))
    return torch.where(a > b, ta + tb, torch.full_like(a, float("nan")))


def kl_certificates(p_ref, p_new, y, rho_kl=0.99):
    """Per-example certificates on a common support: KL(p_ref_i || p_new_i) <= rho_kl * kappa_i  =>  y_i stays the
    strict argmax. Returns a bool [n] (False where the reference is not strictly correct). A mean-KL budget is NOT
    converted into per-example certificates."""
    if not 0 < rho_kl < 1:
        raise ValueError("rho_kl must lie in (0, 1)")
    p_ref, p_new = torch.as_tensor(p_ref).double(), torch.as_tensor(p_new).double()
    y = torch.as_tensor(y).long()
    a = p_ref[torch.arange(len(y)), y]
    others = p_ref.clone()
    others[torch.arange(len(y)), y] = -1
    kappa = kl_barrier(a, others.max(1).values)
    kl = (p_ref * (p_ref.clamp_min(1e-300).log() - p_new.clamp_min(1e-300).log())).sum(1)
    return torch.nan_to_num(kappa, nan=-1.0).ge(0) & (kl <= rho_kl * torch.nan_to_num(kappa, nan=-1.0))
