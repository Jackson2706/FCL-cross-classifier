"""Offline T-A transfer experiment (Round 3 Sec. 3): information- and compute-matched C1.

Fixed for every variant: the same starting global G (pre-consolidation, boundary b), the same
example set X = P u S' (all frozen probes P, a seeded generated pool S' of size S - |P|), the same
batch order, 10 epochs, SGD 1e-3 momentum 0.9, BN eval, CE + KD with T = 1 and lambda = 1, and the
same fallback (rows with no teacher of the variant use the T0 teacher set; every fallback is
counted). Only the KD target source varies:

  T0           final uploads (class-eligible)
  T-probe      frozen barycenter targets on P, uploads on S'
  T-A1         G with the centrally (M)-projected head
  T-A1K        G with the centrally (K)-projected head
  T-A2u        shared backbone + every valid holder's (M)-projected head (uniform assignment)
  T-A2r        shared backbone + random-partition stewards' heads (seeded min-cost flow)
  T-reference  frozen completion-time full models (not memory-matched)

Arms: ``fixed`` (head-only optimisation) and ``full``. Endpoints: global real-test accuracy on
old classes (primary), new classes and average; probe-to-real gap; teacher competence; fallback
count; wall time; persistent memory beyond the baseline.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from flcore.common.consolidation import train_classifier, uniform_teacher_targets
from flcore.feddms import consolidation as fc
from flcore.feddms import probes as fp
from flcore.feddms import projection as pj
from flcore.feddms import stewardship as st
from torch import optim

VARIANTS = ("T0", "T-probe", "T-A1", "T-A1K", "T-A2u", "T-A2r", "T-reference")
ARMS = ("fixed", "full")


def _bytes(tensors):
    return int(sum(t.numel() * t.element_size() for t in tensors))


def _model_bytes(m):
    return _bytes(list(m.state_dict().values()))


@torch.no_grad()
def accuracy_per_task(model, x, y, task_of, n_tasks, device, chunk=500):
    was = model.training
    model.eval()
    pred = torch.cat([model(x[i:i + chunk].to(device)).argmax(1).cpu() for i in range(0, len(x), chunk)])
    model.train(was)
    t = torch.tensor([task_of[int(c)] for c in y.tolist()])
    return [float((pred[t == k] == y[t == k]).float().mean()) if (t == k).any() else None for k in range(n_tasks)]


def _central_heads(G, bank, rho, top_m, gamma_lim, device):
    feat = fc.features(G, bank.x.to(device))
    H, W, y = pj.augment(feat).cpu(), pj.head_matrix(G.head).cpu(), bank.y
    out = {}
    Gm, _ = bank.gammas(rho, *gamma_lim)
    g = torch.nan_to_num(Gm, nan=-float("inf")).max(0).values
    keep = torch.isfinite(g)
    out["T-A1"] = pj.solve_margin(W, H[keep], y[keep], g[keep], top_m=top_m)
    Tbar, ok = bank.barycenter()
    a, b, _ = fp.top_and_competitor(Tbar[ok], y[ok])
    out["T-A1K"] = pj.solve_kl(W, H[ok], Tbar[ok], rho * fp.kappa(a, b))
    return W, H, out


def _steward_heads(W, H, bank, obligations, rho, top_m, gamma_lim):
    Gm, _ = bank.gammas(rho, *gamma_lim)
    heads, classes, labels = {}, {}, []
    for k in range(bank.K):
        idx = np.nonzero(obligations[k] & bank.valid[k].numpy())[0]
        if len(idx) == 0:
            continue
        it = torch.as_tensor(idx)
        r = pj.solve_margin(W, H[it], bank.y[it], Gm[k, it], top_m=top_m)
        labels.append(r["label"])
        if r["label"] == pj.FEASIBLE:
            heads[k] = W + r["delta"]
            classes[k] = set(bank.y[it].tolist())
    return heads, classes, labels


def backbone_gradient(model, x, y, device):
    model.eval()
    model.zero_grad()
    F.cross_entropy(model(x.to(device)), y.to(device)).backward()
    g = torch.cat([p.grad.flatten() for p in model.base.parameters() if p.grad is not None])
    model.zero_grad()
    return g


def gradient_cosine(model, x_old, y_old, x_new, y_new, device):
    """Round 3 diagnostic: cosine between the backbone gradients of old-class probes and of current
    classes (BN eval; evaluation only, the model is not updated)."""
    m = copy.deepcopy(model).to(device)
    g_old, g_new = backbone_gradient(m, x_old, y_old, device), backbone_gradient(m, x_new, y_new, device)
    return float(F.cosine_similarity(g_old, g_new, dim=0))


def probe_real_correlation(model, bank_x, bank_y, x_real, y_real, classes, device):
    """Criterion 7: Pearson correlation over classes between probe accuracy and real accuracy
    (<= 0.3 -> investigate, not an automatic rejection)."""
    with torch.no_grad():
        model.eval()
        pp = model(bank_x.to(device)).argmax(1).cpu()
        pr = torch.cat([model(x_real[i:i + 500].to(device)).argmax(1).cpu() for i in range(0, len(x_real), 500)])
    a = [float((pp[bank_y == c] == c).float().mean()) for c in classes if (bank_y == c).any()]
    r = [float((pr[y_real == c] == c).float().mean()) for c in classes if (bank_y == c).any()]
    if len(a) < 2 or np.std(a) == 0 or np.std(r) == 0:
        return {"pearson": None, "classes": len(a)}
    return {"pearson": float(np.corrcoef(a, r)[0, 1]), "classes": len(a)}


def ta_targets(G, bank, teachers, reference, generator, use_labels, samples_per_class, nz, device, seed,
               rho=0.5, top_m=5, gamma_lim=(0.01, 5.0)):
    """Example set and the target matrix of every variant. ``teachers``: {k: (model, labels)} final
    uploads at b; ``reference``: {class: [completion-time models eligible for it]} for old classes."""
    torch.manual_seed(seed)  # S' latents and the batch permutation: identical for every variant
    rows = {}
    for i, c in enumerate(bank.y.tolist()):
        rows.setdefault(int(c), []).append(i)
    x_all, y_all, batches, bank_rows = fc.build_example_set(generator, use_labels, samples_per_class, nz, device,
                                                            rows, bank.x)
    support = {int(y): [int(k) for k, (_, lab) in teachers.items() if int(y) in {int(c) for c in lab}] for y in use_labels}
    q0 = uniform_teacher_targets(teachers, support, x_all, y_all, device)
    feat = fc.features(G, x_all)
    W, H, central = _central_heads(G, bank, rho, top_m, gamma_lim, device)
    out, info = {"T0": q0}, {"T0": {"memory_bytes": 0}}
    Tbar, ok = bank.barycenter()
    out["T-probe"] = fc.probe_targets(teachers, support, x_all, y_all, bank_rows, Tbar, ok, device)
    info["T-probe"] = {"memory_bytes": _bytes([bank.T])}
    everyone = torch.ones(len(x_all), dtype=torch.bool, device=device)
    for v in ("T-A1", "T-A1K"):
        r = central[v]
        if r["label"] == pj.FEASIBLE:
            out[v] = fc.head_targets(feat, {0: (W + r["delta"]).to(device)}, {0: everyone}, device)
        else:
            out[v] = None
        info[v] = {"label": r["label"], "cost": r["cost"], "memory_bytes": _bytes([bank.T]) if v == "T-A1K" else
                   int(len(bank) * 16)}
    valid = bank.valid.numpy()
    owner, flow_log = st.random_flow(valid, seed)
    for v, obl in (("T-A2u", st.uniform(valid)), ("T-A2r", st.owner_to_obligations(owner, bank.K))):
        heads, classes, labels = _steward_heads(W, H, bank, obl, rho, top_m, gamma_lim)
        rows_of = {k: torch.tensor([int(c) in classes[k] for c in y_all.tolist()], device=device) for k in heads}
        out[v] = fc.head_targets(feat, {k: h.to(device) for k, h in heads.items()}, rows_of, device)
        info[v] = {"stewards": len(heads), "labels": {l: labels.count(l) for l in set(labels)},
                   "memory_bytes": int(len(heads) * W.numel() * 4)}
    info["T-A2r"]["flow"] = flow_log
    ref_models = {id(m): m for ms in reference.values() for m in ms}
    rows_ref = {}
    for c, ms in reference.items():
        for m in ms:
            rows_ref.setdefault(id(m), set()).add(int(c))
    q, cnt = None, torch.zeros(len(x_all), device=device)
    with torch.no_grad():
        for mid, m in ref_models.items():
            sel = torch.tensor([int(c) in rows_ref[mid] for c in y_all.tolist()], device=device)
            if not sel.any():
                continue
            m.eval()
            p = F.softmax(m(x_all[sel]), -1)
            q = torch.zeros(len(x_all), p.shape[1], device=device) if q is None else q
            q[sel] += p
            cnt[sel] += 1
    if q is not None:
        q = q / cnt.clamp_min(1).unsqueeze(1)
        q[cnt == 0] = float("nan")
    out["T-reference"] = q
    info["T-reference"] = {"memory_bytes": int(sum(_model_bytes(m) for m in ref_models.values()))}
    return x_all, y_all, batches, bank_rows, out, info


def run_ta(G, bank, teachers, reference, generator, use_labels, samples_per_class, nz, device, seed, test,
           task_of, n_tasks, b, epochs=10, lr=1e-3, momentum=0.9, arms=ARMS, **kw):
    """Every variant x arm from the same G, X and batch order. ``test`` = (x, y) real test rows."""
    x_all, y_all, batches, bank_rows, targets, info = ta_targets(
        G, bank, teachers, reference, generator, use_labels, samples_per_class, nz, device, seed, **kw)
    q0 = targets["T0"]
    results = []
    old_probe = bank.task < b
    for v in VARIANTS:
        q = targets[v]
        q = fc.merge_fallback(None if q is None else q.clone(), q0.clone() if q0 is not None else None)
        fallback = 0 if targets[v] is None else int(torch.isnan(targets[v][:, 0]).sum())
        if targets[v] is None:
            fallback = len(y_all)
        competence = float((q.argmax(1) == y_all).float().mean()) if q is not None else None
        for arm in arms:
            student = copy.deepcopy(G).to(device)
            params = student.head.parameters() if arm == "fixed" else student.parameters()
            opt = optim.SGD(params, lr=lr, momentum=momentum)
            torch.manual_seed(seed + 1)  # same batch order for every variant and arm
            started = time.perf_counter()
            log = train_classifier(student, batches, opt, epochs, targets=q, lambda_kd=1.0)
            wall = time.perf_counter() - started
            acc = accuracy_per_task(student, test[0], test[1], task_of, n_tasks, device)
            old = [a for a in acc[:b] if a is not None]
            old_acc = float(np.mean(old)) if old else None
            probe_acc = None
            if old_probe.any():
                with torch.no_grad():
                    student.eval()
                    probe_acc = float((student(bank.x[old_probe].to(device)).argmax(1).cpu() == bank.y[old_probe])
                                      .float().mean())
            results.append({"variant": v, "arm": arm, "boundary": int(b), "acc_per_task": acc, "old": old_acc,
                            "new": acc[b], "avg": float(np.mean([a for a in acc[:b + 1] if a is not None])),
                            "probe_acc_old": probe_acc,
                            "probe_real_gap": None if probe_acc is None or old_acc is None else probe_acc - old_acc,
                            "teacher_competence": competence, "fallback_rows": fallback,
                            "steps": log["epochs"] * log["batches"], "wall_seconds": wall, **info[v]})
    return results
