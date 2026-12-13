"""Head projections (Round 2 "Operators", Round 3 Sec. 2), torch-native, fp64.

Head W = [weight | bias] (C x (D+1)); h_i = [feature | 1] from the frozen backbone in eval
mode. For valid probes i with class c_i and margin gamma_i:

(M) margin, primary:  min 0.5 ||Delta||_F^2  s.t.  (w_c - w_j + delta_c - delta_j)^T h_i >= gamma_i, j != c
(K) KL, comparison:   min 0.5 ||Delta||_F^2  s.t.  KL(t_i || softmax((W + Delta) h_i)) <= rho * kappa_i

(M) is solved in the dual over a working set of constraints: start with the top-m competitors
per probe, scan all competitors, add the violated ones, repeat (constraint generation).
The working-set dual (a nonnegative QP) is solved by FISTA and polished by a primal-dual
active-set step, and Delta = A^T lambda. (K) is solved by primal-dual Newton on its KKT system, matrix-free (MINRES), with active-set updates.

Every solve is checked by the fp64 verifier over ALL competitors: primal feasibility,
stationarity, dual feasibility, complementarity, duality gap, finiteness and strict
post-projection argmax. A solve that does not pass is labelled UNKNOWN; solver failure is
never treated as evidence of conflict (infeasibility certificates are offline only,
``flcore/feddms/projection_offline.py``). This module is the only solver the online path uses.
"""

import numpy as np
import torch

FEASIBLE, UNKNOWN = "FEASIBLE", "UNKNOWN"
TOL = {"margin_violation": 1e-8, "kl_violation": 1e-10, "stationarity": 1e-6, "gap": 1e-8,
       "complementarity": 1e-8}


def augment(features):
    f = features.double()
    return torch.cat([f, torch.ones(len(f), 1, dtype=f.dtype, device=f.device)], 1)


def head_matrix(linear):
    return torch.cat([linear.weight.detach().double(), linear.bias.detach().double().view(-1, 1)], 1)


@torch.no_grad()
def apply_delta(linear, delta):
    """Add Delta to the head in place (keeps the Parameter objects, so optimizer state stays)."""
    linear.weight.data.add_(delta[:, :-1].to(linear.weight.dtype).to(linear.weight.device))
    linear.bias.data.add_(delta[:, -1].to(linear.bias.dtype).to(linear.bias.device))


# ------------------------------------------------------------------------- (M)
class _Rows:
    """A set of margin constraints r = (probe i, class c_i, competitor j)."""

    def __init__(self, i, c, j):
        self.i, self.c, self.j = i, c, j

    def __len__(self):
        return len(self.i)

    def gram(self, K):
        kk = K[self.i][:, self.i]
        f = ((self.c.view(-1, 1) == self.c.view(1, -1)).double() - (self.c.view(-1, 1) == self.j.view(1, -1)).double()
             - (self.j.view(-1, 1) == self.c.view(1, -1)).double() + (self.j.view(-1, 1) == self.j.view(1, -1)).double())
        return kk * f

    def delta(self, lam, H, C):
        d = torch.zeros(C, H.shape[1], dtype=H.dtype, device=H.device)
        contrib = lam.view(-1, 1) * H[self.i]
        d.index_add_(0, self.c, contrib)
        d.index_add_(0, self.j, -contrib)
        return d


def margins_all(W, delta, H, y):
    """[N, C] margins (z_c - z_j) for every competitor; the true-class column is +inf."""
    Z = H @ (W + delta).T
    m = Z.gather(1, y.view(-1, 1)) - Z
    return m.scatter(1, y.view(-1, 1), float("inf"))


def _block_lambda(beta, s):
    """Exact per-probe dual block (Crammer-Singer): maximise sum_j l_j beta_j - s/2 [(sum l)^2 + sum l_j^2],
    l >= 0. Solution l_j = max(0, beta_j / s - L) with L = sum_j l_j (threshold found by sorting).
    Entries of beta that are -inf (true class, competitors outside the working set) get 0."""
    v = beta / s
    pos = v > 0
    lam = np.zeros_like(v)
    if not pos.any():
        return lam
    vs = np.sort(v[pos])[::-1]
    Lk = np.cumsum(vs) / (np.arange(1, len(vs) + 1) + 1)
    L = Lk[np.nonzero(vs > Lk)[0][-1]]
    lam[pos] = np.maximum(v[pos] - L, 0.0)
    return lam


def _bca(W, H, y, g, mask, lam, passes=3000, tol=1e-12):
    """Dual block coordinate ascent over probes on the working set ``mask`` [N, C] (numpy fp64).
    ``lam`` [N, C] (true-class column unused) is updated in place; returns Delta."""
    N, C = mask.shape
    s_all = (H * H).sum(1)
    U = -lam.copy()
    U[np.arange(N), y] = lam.sum(1)
    delta = U.T @ H
    Z0 = H @ W.T
    for _ in range(passes):
        change = 0.0
        for i in range(N):
            h, c, s = H[i], y[i], s_all[i]
            u_old = U[i]
            z0 = Z0[i] + delta @ h - s * u_old  # scores without probe i's own block
            beta = np.where(mask[i], g[i] - (z0[c] - z0), -np.inf)
            beta[c] = -np.inf
            l_new = _block_lambda(beta, s)
            u_new = -l_new
            u_new[c] = l_new.sum()
            d = u_new - u_old
            if np.any(d):
                delta += np.outer(d, h)
                U[i] = u_new
                lam[i] = l_new
                change = max(change, float(np.abs(d).max()))
        if change <= tol * max(1.0, float(np.abs(U).max())):
            break
    return delta


def _kkt_working(W, H, y, g, mask, lam):
    """Slack on the working set and the KKT residual (dual feasibility, primal feasibility,
    complementarity) restricted to it."""
    N = len(y)
    U = -lam.copy()
    U[np.arange(N), y] = lam.sum(1)
    Z = H @ (W + U.T @ H).T
    slack = Z[np.arange(N), y][:, None] - Z - g[:, None]
    res = max(float(np.abs(np.minimum(slack[mask], 0)).max(initial=0.0)),
              float(np.abs(lam[mask] * slack[mask]).max(initial=0.0)))
    return slack, res


def _psd_solve(G, b):
    """Cholesky solve of the free-set Gram system; least squares when it is singular."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve
    try:
        return cho_solve(cho_factor(G, check_finite=False), b, check_finite=False)
    except LinAlgError:
        return np.linalg.lstsq(G, b, rcond=None)[0]


def _pdas(W, H, y, g, mask, lam, iters=30, near=1e-3):
    """Primal-dual active-set polish on the working set: candidates = support of lambda plus
    nearly active constraints; free set where lambda - slack > 0; exact solve with the explicit
    Gram of the free set; repeat until the free set is stable and KKT holds."""
    K = H @ H.T
    Z0 = H @ W.T
    slack, _ = _kkt_working(W, H, y, g, mask, lam)
    for _ in range(iters):
        free = mask & ((lam - slack) > 0)
        ii, jj = np.nonzero(free)
        new = np.zeros_like(lam)
        if len(ii):
            cc = y[ii]
            f = ((cc[:, None] == cc[None, :]).astype(float) - (cc[:, None] == jj[None, :])
                 - (jj[:, None] == cc[None, :]) + (jj[:, None] == jj[None, :]))
            sol = _psd_solve(K[np.ix_(ii, ii)] * f, g[ii] - (Z0[ii, cc] - Z0[ii, jj]))
            new[ii, jj] = sol
        slack_new, _ = _kkt_working(W, H, y, g, mask, np.maximum(new, 0.0))
        if (new >= -1e-13).all() and (slack_new[mask & ~free] >= -1e-12).all():
            return np.maximum(new, 0.0), True
        if np.array_equal(new, lam):
            break
        lam, slack = new, _kkt_working(W, H, y, g, mask, new)[0]  # semismooth Newton step uses signed lambda
    return np.maximum(lam, 0.0), False


def solve_margin(W, H, y, g, top_m=5, max_rounds=50, passes=200, bca_tol=1e-7):
    """(M) for probes (H [N, D+1] fp64, y [N], g [N] fp64). Returns a result dict with Delta."""
    dev = W.device
    Wn, Hn, gn = W.double().cpu().numpy(), H.double().cpu().numpy(), g.double().cpu().numpy()
    yn = y.cpu().numpy()
    C, N = Wn.shape[0], len(yn)
    if N == 0:
        return {"delta": torch.zeros_like(W.double()), "label": FEASIBLE, "cost": 0.0, "n": 0, "rounds": 0,
                "working_set": 0, "verify": {}}
    Z0 = Hn @ Wn.T
    m0 = Z0[np.arange(N), yn][:, None] - Z0
    m0[np.arange(N), yn] = np.inf
    mask = np.zeros((N, C), dtype=bool)
    k = min(top_m, C - 1)
    mask[np.arange(N)[:, None], np.argsort(m0, 1)[:, :k]] = True  # strongest competitors
    lam = np.zeros((N, C))
    for rnd in range(1, max_rounds + 1):
        for _ in range(20):  # coarse dual ascent finds the support; the active-set solve makes it exact
            _bca(Wn, Hn, yn, gn, mask, lam, passes=passes, tol=bca_tol)
            exact, ok = _pdas(Wn, Hn, yn, gn, mask, lam.copy())
            if ok:
                lam = exact
                break
            bca_tol *= 1e-2
        U = -lam.copy()
        U[np.arange(N), yn] = lam.sum(1)
        delta = U.T @ Hn
        Z = Hn @ (Wn + delta).T
        marg = Z[np.arange(N), yn][:, None] - Z - gn[:, None]
        marg[np.arange(N), yn] = np.inf
        new = (marg < -TOL["margin_violation"] / 10) & ~mask
        if not new.any():
            break
        mask |= new
    delta_t = torch.from_numpy(delta).to(dev)
    lam_map = {(int(i), int(j)): float(lam[i, j]) for i, j in zip(*np.nonzero(mask))}
    ver = verify_margin(W.double(), delta_t, H.double(), y, g.double(), lam_map)
    return {"delta": delta_t, "label": FEASIBLE if ver["ok"] else UNKNOWN, "cost": 0.5 * float((delta ** 2).sum()),
            "n": N, "rounds": rnd, "working_set": int(mask.sum()), "verify": ver}


def verify_margin(W, delta, H, y, g, lam_map):
    """fp64 KKT check of (M) over all competitors; lam_map {(i, j): lambda} (others are 0)."""
    C = W.shape[0]
    marg = margins_all(W, delta, H, y) - g.view(-1, 1)
    violation = float((-marg).clamp_min(0).max())
    pairs = sorted(lam_map)
    lam = torch.tensor([lam_map[p] for p in pairs], dtype=torch.float64, device=H.device)
    if pairs:
        rows = _Rows(torch.tensor([p[0] for p in pairs], device=H.device), y[[p[0] for p in pairs]],
                     torch.tensor([p[1] for p in pairs], device=H.device))
        rec = rows.delta(lam, H, C)
        slack = marg[rows.i, rows.j]
        b = g[rows.i] - (margins_all(W, torch.zeros_like(W), H, y))[rows.i, rows.j]
        dual = float(b @ lam) - 0.5 * float(rec.pow(2).sum())
        compl = float((lam * slack).abs().max())
        dual_neg = float((-lam).clamp_min(0).max())
    else:
        rec, dual, compl, dual_neg = torch.zeros_like(W), 0.0, 0.0, 0.0
    primal = 0.5 * float(delta.pow(2).sum())
    stat = float((delta - rec).norm()) / max(1.0, float(delta.norm()))
    gap = abs(primal - dual) / max(1.0, primal)
    Z = H @ (W + delta).T
    argmax_ok = bool((Z.argmax(1) == y).all())
    finite = bool(torch.isfinite(delta).all())
    out = {"max_violation": violation, "stationarity": stat, "complementarity": compl, "gap": gap,
           "dual_negative": dual_neg, "argmax_ok": argmax_ok, "finite": finite}
    out["ok"] = (finite and argmax_ok and violation <= TOL["margin_violation"] and stat <= TOL["stationarity"]
                 and compl <= TOL["complementarity"] and gap <= TOL["gap"] and dual_neg == 0.0)
    return out


# ------------------------------------------------------------------------- (K)
def _kl_g(W, delta, H, T, bound):
    Z = H @ (W + delta).T
    ent = (T * T.clamp_min(torch.finfo(T.dtype).tiny).log()).sum(1)
    return ent - (T * Z).sum(1) + torch.logsumexp(Z, 1) - bound


def solve_kl(W, H, T, bound, iters=60, act_tol=1e-10):
    """(K) by primal-dual Newton on the KKT system of the near-active constraints S:
        [H_L  J_S^T] [dD ]     [D + sum_i mu_i (s_i - t_i) h_i^T]
        [J_S   0   ] [dmu] = - [g_S                              ]
    with H_L V = V + sum_i mu_i (J_i (V h_i)) h_i^T (J_i = diag s_i - s_i s_i^T), solved matrix-free by
    MINRES (size-independent), residual line search, and active-set updates (mu_i < 0 leaves S)."""
    from scipy.sparse.linalg import LinearOperator, minres
    W, H, T, bound = W.double(), H.double(), T.double(), bound.double()
    N, shape = len(T), W.shape
    n = shape[0] * shape[1]
    delta = torch.zeros_like(W)
    mu = torch.zeros(N, dtype=torch.float64, device=W.device)
    it = 0

    def parts(d, m):
        S = torch.softmax(H @ (W + d).T, 1)
        gv = _kl_g(W, d, H, T, bound)
        gradL = d + ((m.view(-1, 1) * (S - T)).T @ H)
        return S, gv, gradL

    if N and float(_kl_g(W, delta, H, T, bound).max()) > 0:
        for it in range(1, iters + 1):
            S, gv, gradL = parts(delta, mu)
            act = ((mu > 0) | (gv > -act_tol)).nonzero().squeeze(1)
            res = torch.cat([gradL.reshape(-1), gv[act]])
            if (float(gradL.norm()) <= 1e-13 * max(1.0, float(delta.norm())) and float(gv.max()) <= 1e-12
                    and float(gv[act].abs().max()) <= 1e-12):
                break
            Sa, Ha, Ra = S[act], H[act], (S - T)[act]
            mu_all = mu.clone()

            def matvec(v):
                v = torch.from_numpy(v).to(W)
                V, w = v[:n].view(shape), v[n:]
                Y = H @ V.T
                JY = S * Y - S * (S * Y).sum(1, keepdim=True)
                top = V + ((mu_all.view(-1, 1) * JY).T @ H) + ((w.view(-1, 1) * Ra).T @ Ha)
                bot = (Ra * (Ha @ V.T)).sum(1)
                return torch.cat([top.reshape(-1), bot]).cpu().numpy()

            op = LinearOperator((n + len(act), n + len(act)), matvec=matvec, dtype=np.float64)
            # shortcut: exact inner solves (inexact forcing doubled the Newton steps); slow on large centralised
            # problems (A04), see FEDDMS_STAGE5_6_READY.md
            sol, _ = minres(op, -res.cpu().numpy(), rtol=1e-14, maxiter=5000)
            sol = torch.from_numpy(sol).to(W)
            dD, dmu = sol[:n].view(shape), sol[n:]
            base = float(res.norm())
            alpha = 1.0
            while alpha > 1e-6:
                m_new = mu.clone()
                m_new[act] = mu[act] + alpha * dmu
                _, g_new, gl_new = parts(delta + alpha * dD, m_new)
                if float(torch.cat([gl_new.reshape(-1), g_new[act]]).norm()) < (1 - 1e-4 * alpha) * base:
                    break
                alpha *= 0.5
            delta = delta + alpha * dD
            mu[act] = (mu[act] + alpha * dmu).clamp_min(0)  # a negative multiplier leaves the active set
    ver = verify_kl(W, delta, H, T, bound, mu)
    if N and not ver["ok"]:  # independent multiplier estimate before giving up
        ver2 = verify_kl(W, delta, H, T, bound, kl_multipliers(W, delta, H, T, bound))
        ver = ver2 if ver2["ok"] else ver
    return {"delta": delta, "label": FEASIBLE if ver["ok"] else UNKNOWN, "cost": 0.5 * float(delta.pow(2).sum()),
            "n": N, "outer": it, "verify": ver}


def kl_multipliers(W, delta, H, T, bound, active_tol=1e-8):
    """Verifier multipliers: lambda >= 0 minimising ||Delta + sum_i lambda_i grad g_i|| over the
    near-active constraints (post-hoc estimate, independent of the solver's own multipliers)."""
    from scipy.optimize import nnls
    gv = _kl_g(W, delta, H, T, bound)
    lam = torch.zeros(len(T), dtype=torch.float64, device=W.device)
    act = (gv >= -active_tol).nonzero().squeeze(1)
    if len(act):
        S = torch.softmax(H[act] @ (W + delta).T, 1)
        A = ((S - T[act]).unsqueeze(2) * H[act].unsqueeze(1)).reshape(len(act), -1).T.cpu().numpy()
        sol, _ = nnls(A, -delta.reshape(-1).cpu().numpy(), maxiter=50 * max(1, len(act)))
        lam[act] = torch.from_numpy(sol).to(lam)
    return lam


def verify_kl(W, delta, H, T, bound, lam):
    gv = _kl_g(W, delta, H, T, bound)
    Z = H @ (W + delta).T
    S = torch.softmax(Z, 1)
    grad = ((lam.view(-1, 1) * (S - T)).T @ H)  # sum_i lam_i (s_i - t_i) h_i^T
    stat = float((delta + grad).norm()) / max(1.0, float(delta.norm()))
    violation = float(gv.clamp_min(0).max()) if len(gv) else 0.0
    compl = float((lam * gv).abs().max()) if len(gv) else 0.0
    argmax_ok = bool((Z.argmax(1) == T.argmax(1)).all()) if len(gv) else True
    finite = bool(torch.isfinite(delta).all())
    out = {"max_violation": violation, "stationarity": stat, "complementarity": compl, "argmax_ok": argmax_ok,
           "finite": finite}
    out["ok"] = (finite and argmax_ok and violation <= TOL["kl_violation"] and stat <= TOL["stationarity"]
                 and compl <= TOL["complementarity"])
    return out


# ------------------------------------------------------------------ reporting
def spectrum(H, rel=(1e-3, 1e-6)):
    """Singular values of H and its effective rank at the given relative thresholds."""
    if len(H) == 0:
        return {"rank": {str(r): 0 for r in rel}, "top": []}
    s = torch.linalg.svdvals(H.double())
    return {"rank": {str(r): int((s > r * s[0]).sum()) for r in rel}, "top": s[:10].tolist(),
            "n": int(H.shape[0]), "dim": int(H.shape[1])}


@torch.no_grad()
def coverage_fp32(linear, features, y):
    """Fraction of probes strictly correct with the fp32 head actually applied."""
    if len(y) == 0:
        return None
    logits = linear(features.to(linear.weight.dtype).to(linear.weight.device))
    top2 = logits.topk(2, 1)
    correct = (top2.indices[:, 0] == y.to(logits.device)) & (top2.values[:, 0] > top2.values[:, 1])
    return float(correct.float().mean())
