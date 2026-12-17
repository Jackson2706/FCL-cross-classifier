"""Retention geometry on the frozen global model [G.1]-[G.7] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §3).

All functions take augmented features Hb [n, d+1] (h with a trailing 1), integer labels y [n], the augmented
classifier Wb [C, d+1] and the support ``seen`` (sorted class ids: the softmax runs over these rows only).
Gradients are returned on the seen rows, shape [|seen|, d+1], in float64. Nothing here touches a model or an RNG.
"""

import torch

TAU_G = 1e-10  # [G.3] norm below which a cosine is undefined


def softmax_seen(Hb, Wb, seen):
    """p [n, |seen|] = softmax over the seen rows of Wb Hb^T."""
    idx = torch.as_tensor(seen, dtype=torch.long)
    return torch.softmax(Hb.double() @ Wb.double()[idx].T, dim=1)


def ce_grad(Hb, y, Wb, seen, weights=None):
    """[R.5]/[G.2] sum_i w_i (p_i - e_{y_i}) Hb_i^T over the seen rows (w = 1/n if None: the mean gradient).
    Raises if a label is outside ``seen``."""
    seen = [int(c) for c in seen]
    pos = {c: j for j, c in enumerate(seen)}
    if any(int(c) not in pos for c in y.tolist()):
        raise ValueError("label outside the softmax support")
    n = len(y)
    if n == 0:
        return torch.zeros(len(seen), Hb.shape[1], dtype=torch.float64)
    P = softmax_seen(Hb, Wb, seen)
    P[torch.arange(n), torch.as_tensor([pos[int(c)] for c in y.tolist()])] -= 1.0
    w = torch.full((n,), 1.0 / n, dtype=torch.float64) if weights is None else weights.double()
    return (P * w[:, None]).T @ Hb.double()


def ce_loss(Hb, y, Wb, seen, weights=None):
    """sum_i w_i CE(Wb Hb_i, y_i; seen) (w = 1/n if None)."""
    seen = [int(c) for c in seen]
    pos = torch.as_tensor([seen.index(int(c)) for c in y.tolist()])
    logp = torch.log_softmax(Hb.double() @ Wb.double()[torch.as_tensor(seen)].T, dim=1)
    w = torch.full((len(y),), 1.0 / max(1, len(y)), dtype=torch.float64) if weights is None else weights.double()
    return -(w * logp[torch.arange(len(y)), pos]).sum()


def class_gradients(Hb, y, Wb, seen):
    """[G.1]-[G.2] {c: (g_c [|seen|, d+1], n_c)} for every class with n_c > 0 (mean over that class's rows)."""
    out = {}
    for c in sorted(set(int(v) for v in y.tolist())):
        m = y == c
        out[c] = (ce_grad(Hb[m], y[m], Wb, seen), int(m.sum()))
    return out


def cosine(a, b, tau=TAU_G):
    """[G.3] cosine of two tensors (flattened), or None if either norm < tau (undefined, never silently 0)."""
    a, b = a.flatten().double(), b.flatten().double()
    na, nb = float(a.norm()), float(b.norm())
    if na < tau or nb < tau:
        return None
    return float(a @ b / (na * nb))


def interference(grads):
    """[G.3] {(c, d): I = max(0, -s)} over c < d, the raw cosines, and the undefined pairs (fallback I = 0)."""
    cs = sorted(grads)
    I, s, undefined = {}, {}, []
    for i, c in enumerate(cs):
        for d in cs[i + 1:]:
            v = cosine(grads[c][0], grads[d][0])
            s[(c, d)] = v
            if v is None:
                undefined.append((c, d))
                I[(c, d)] = 0.0
            else:
                I[(c, d)] = max(0.0, -v)
    return I, s, undefined


def gram(grads, classes):
    """[G.4] H = G^T G for the listed classes (float64, [|classes|, |classes|])."""
    G = torch.stack([grads[c][0].flatten().double() for c in classes], dim=1)
    return G.T @ G


def competence(Hb, y, Wb, seen):
    """[G.5] Q_c = fraction of class-c rows predicted c (argmax over seen) for every class present."""
    seen = [int(c) for c in seen]
    pred = torch.as_tensor(seen)[softmax_seen(Hb, Wb, seen).argmax(1)]
    return {c: float((pred[y == c] == c).double().mean()) for c in sorted(set(int(v) for v in y.tolist()))}


def loo_alignment(client_grads, tau=TAU_G):
    """[G.6]-[G.7] Leave-one-client-out alignment. ``client_grads`` {k: {c: (g, n)}}.
    G_ref^(-k) = sum_{c in C_ref^(-k)} (1/|C_ref^(-k)|) * (sum_{j != k} n_jc g_jc / sum_{j != k} n_jc).
    Returns ({k: {c: U or None}}, {k: [classes lost by leaving k out]}). Empty reference -> None (logged)."""
    classes = sorted({c for g in client_grads.values() for c in g})
    tot = {c: sum(g[c][1] for g in client_grads.values() if c in g) for c in classes}
    wsum = {c: sum(g[c][1] * g[c][0] for g in client_grads.values() if c in g) for c in classes}
    U, missing = {}, {}
    for k, gk in client_grads.items():
        ref_cs = [c for c in classes if tot[c] - (gk[c][1] if c in gk else 0) > 0]
        missing[k] = [c for c in classes if c not in ref_cs]
        if not ref_cs:
            U[k] = {c: None for c in gk}
            continue
        G = sum((wsum[c] - (gk[c][1] * gk[c][0] if c in gk else 0)) / (tot[c] - (gk[c][1] if c in gk else 0))
                for c in ref_cs) / len(ref_cs)
        U[k] = {c: cosine(G, gk[c][0], tau) for c in gk}
    return U, missing
