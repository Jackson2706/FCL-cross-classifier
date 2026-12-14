"""Offline reference solvers (Stage 3 only; never imported by the online path).

cvxpy + Clarabel for (M), (K) and the K-sep ablation, and the Phase-I infeasibility
certificate on the bounded domain of Round 3 Sec. 2.3:

    min t  s.t.  A vec(Delta) + t 1 >= b',  t >= 0,  ||Delta||_F <= R          (R = 10 ||W_g||_F)

For any y >= 0 with 1^T y <= 1, weak duality gives t*_R >= b'^T y - R ||A^T y||_2. The bound is
recomputed here in fp64 from the solver's y (used only as a candidate). Labels:
FEASIBLE (t* <= tau), INFEASIBLE_WITHIN_R (bound > tau, rigorous up to fp64 rounding),
NUMERICALLY_INFEASIBLE (solver says t* > tau but the bound is <= tau), UNKNOWN otherwise.
(K) gets only NUMERICALLY_INFEASIBLE or UNKNOWN when it fails. Solver failure is never
evidence of conflict.

Problems are written in the reduced basis Delta = U Q (Q an orthonormal basis of span{h_i}),
which is exact for the minimum-norm problems here and keeps the coefficient matrices small.
"""

import cvxpy as cp
import numpy as np
import torch

TAU = 1e-6


def _basis(H):
    """Orthonormal rows Q (r x (D+1)) spanning the probe features, and P = H Q^T (N x r)."""
    Hn = H.double().cpu().numpy()
    u, s, vt = np.linalg.svd(Hn, full_matrices=False)
    r = int((s > s[0] * 1e-12).sum()) if len(s) else 0
    Q = vt[:r]
    return Q, Hn @ Q.T


def _pairs(y, C, pairs):
    if pairs is None:
        pairs = [(i, j) for i in range(len(y)) for j in range(C) if j != int(y[i])]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def solve_margin_cvx(W, H, y, g, pairs=None, solver="CLARABEL", **opts):
    """Reference (M). ``pairs`` restricts the constraints (default: all competitors)."""
    Wn, yn, gn = W.double().cpu().numpy(), y.cpu().numpy(), g.double().cpu().numpy()
    C = Wn.shape[0]
    Q, P = _basis(H)
    Z0 = H.double().cpu().numpy() @ Wn.T
    ii, jj = _pairs(yn, C, pairs)
    U = cp.Variable((C, Q.shape[0]))
    Zd = U @ P.T  # C x N
    cons = [Zd[yn[ii], ii] - Zd[jj, ii] >= gn[ii] - (Z0[ii, yn[ii]] - Z0[ii, jj])]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(U)), cons)
    prob.solve(solver=solver, **opts)
    delta = None if U.value is None else torch.from_numpy(U.value @ Q)
    duals = None if cons[0].dual_value is None else {(int(i), int(j)): float(v)
                                                     for i, j, v in zip(ii, jj, cons[0].dual_value)}
    return {"status": prob.status, "delta": delta, "duals": duals,
            "cost": None if prob.value is None else float(prob.value)}


def solve_kl_cvx(W, H, T, bound, solver="CLARABEL", **opts):
    """Reference (K): KL(t_i || softmax(z_i)) = sum t log t - t^T z + logsumexp(z) <= bound_i."""
    Wn, Tn, bn = W.double().cpu().numpy(), T.double().cpu().numpy(), bound.double().cpu().numpy()
    C = Wn.shape[0]
    Q, P = _basis(H)
    Z0 = H.double().cpu().numpy() @ Wn.T
    ent = (Tn * np.log(np.clip(Tn, 1e-300, None))).sum(1)
    U = cp.Variable((C, Q.shape[0]))
    Z = Z0.T + U @ P.T  # C x N
    cons = [ent[i] - Tn[i] @ Z[:, i] + cp.log_sum_exp(Z[:, i]) <= bn[i] for i in range(len(Tn))]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(U)), cons)
    prob.solve(solver=solver, **opts)
    delta = None if U.value is None else torch.from_numpy(U.value @ Q)
    return {"status": prob.status, "delta": delta, "cost": None if prob.value is None else float(prob.value),
            "label": "FEASIBLE" if prob.status == "optimal" else
            ("NUMERICALLY_INFEASIBLE" if "infeasible" in str(prob.status) else "UNKNOWN")}


def solve_ksep_cvx(W, H, y, targets_by_client, valid, rho, solver="CLARABEL", **opts):
    """K-sep ablation: one KL constraint per (client, probe) with that client's own target.
    ``targets_by_client`` [K, N, C] fp64, ``valid`` [K, N]. Phase-I outcome = target conflict."""
    from flcore.feddms.probes import kappa, top_and_competitor
    rows_T, rows_h, rows_b = [], [], []
    for k in range(valid.shape[0]):
        idx = valid[k].nonzero().squeeze(1)
        if len(idx):
            t = targets_by_client[k][idx]
            a, b, _ = top_and_competitor(t, y[idx])
            rows_T.append(t)
            rows_h.append(H[idx])
            rows_b.append(rho * kappa(a, b))
    if not rows_T:
        return {"status": "optimal", "delta": torch.zeros_like(W.double()), "cost": 0.0, "label": "FEASIBLE"}
    return solve_kl_cvx(W, torch.cat(rows_h), torch.cat(rows_T), torch.cat(rows_b), solver=solver, **opts)


def phase1_margin(W, H, y, g, R, pairs=None, tau=TAU, solver="CLARABEL", **opts):
    """Bounded-domain Phase-I for (M) with the fp64 weak-duality certificate. A subset of
    constraints (``pairs``) that is infeasible proves the full problem infeasible."""
    Wn, yn, gn, Hn = W.double().cpu().numpy(), y.cpu().numpy(), g.double().cpu().numpy(), H.double().cpu().numpy()
    C = Wn.shape[0]
    ii, jj = _pairs(yn, C, pairs)
    Z0 = Hn @ Wn.T
    bprime = gn[ii] - (Z0[ii, yn[ii]] - Z0[ii, jj])
    D = cp.Variable((C, Hn.shape[1]))
    t = cp.Variable(nonneg=True)
    Zd = D @ Hn.T
    lin = Zd[yn[ii], ii] - Zd[jj, ii]
    cons = [lin + t >= bprime, cp.norm(D, "fro") <= R]
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver=solver, **opts)
    tstar = None if t.value is None else float(t.value)
    y_dual = None if cons[0].dual_value is None else np.clip(np.asarray(cons[0].dual_value, dtype=np.float64), 0, None)
    bound = None
    if y_dual is not None and y_dual.sum() > 0:
        y_dual = y_dual / max(1.0, y_dual.sum())
        At_y = np.zeros((C, Hn.shape[1]))  # A^T y in fp64, independent of the solver
        np.add.at(At_y, yn[ii], y_dual[:, None] * Hn[ii])
        np.add.at(At_y, jj, -y_dual[:, None] * Hn[ii])
        bound = float(bprime @ y_dual - R * np.linalg.norm(At_y))
    if bound is not None and bound > tau:
        label = "INFEASIBLE_WITHIN_R"
    elif tstar is not None and prob.status == "optimal" and tstar <= tau:
        label = "FEASIBLE"
    elif tstar is not None and tstar > tau:
        label = "NUMERICALLY_INFEASIBLE"
    else:
        label = "UNKNOWN"
    return {"label": label, "t_star": tstar, "certificate_bound": bound, "status": prob.status, "R": float(R)}
