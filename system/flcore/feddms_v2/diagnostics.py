"""Evaluation metrics of FedDMS v2 [E.1]-[E.5] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §8).
Nothing here changes a model's parameters, buffers, train/eval flags or any training RNG (checked)."""

import statistics

import torch
from flcore.common.rng import isolated_rng, preserved_module_mode


@torch.no_grad()
def eval_metrics(model, data_by_task, seen, old, device, batch=500):
    """[E.1]/[E.4] on the actual model. ``data_by_task`` [(x, y)] for tasks 0..t (test transform applied).
    Returns per-task accuracies under argmax over all outputs (``task_acc_all``, the protocol metric comparable to
    the baselines) and over the seen classes (``task_acc_seen``), pooled accuracies, A_old / A_new (seen argmax,
    pooled over test samples), H, old->new confusion and per-class accuracy. Unavailable quantities are None."""
    buffers = [b.detach().clone() for b in model.buffers()]
    seen_t = torch.tensor(sorted(int(c) for c in seen), device=device)
    old_t = torch.tensor(sorted(int(c) for c in old), device=device)
    rec = {"task_acc_all": [], "task_acc_seen": [], "per_class": {}}
    tot = {"n": 0, "all": 0, "seen": 0, "old_n": 0, "old": 0, "new_n": 0, "new": 0, "o2n": 0}
    with isolated_rng(), preserved_module_mode(model), torch.autocast("cuda" if "cuda" in str(device) else "cpu",
                                                                      enabled=False):
        model.eval()
        for x, y in data_by_task:
            ok_all = ok_seen = 0
            for s in range(0, len(y), batch):
                xb, yb = x[s:s + batch].to(device).float(), y[s:s + batch].to(device)
                out = model(xb).float()
                if not torch.isfinite(out).all():  # argmax would turn NaN logits into ordinary-looking accuracy
                    raise FloatingPointError("non-finite logits in global evaluation: the model is invalid")
                p_seen = seen_t[out[:, seen_t].argmax(1)]
                hit_all, hit_seen = out.argmax(1) == yb, p_seen == yb
                ok_all += int(hit_all.sum())
                ok_seen += int(hit_seen.sum())
                is_old = torch.isin(yb, old_t)
                tot["old_n"] += int(is_old.sum())
                tot["new_n"] += int((~is_old).sum())
                tot["old"] += int(hit_seen[is_old].sum())
                tot["new"] += int(hit_seen[~is_old].sum())
                tot["o2n"] += int((~torch.isin(p_seen, old_t))[is_old].sum())
                for c in torch.unique(yb).tolist():
                    m = yb == c
                    pc = rec["per_class"].setdefault(int(c), [0, 0])
                    pc[0] += int(hit_seen[m].sum())
                    pc[1] += int(m.sum())
            rec["task_acc_all"].append(ok_all / len(y))
            rec["task_acc_seen"].append(ok_seen / len(y))
            tot["n"] += len(y)
            tot["all"] += ok_all
            tot["seen"] += ok_seen
    for b0, b1 in zip(buffers, model.buffers()):
        if not torch.equal(b0, b1):
            raise AssertionError("evaluation changed a model buffer")
    div = lambda a, b: a / b if b else None  # noqa: E731
    a_old, a_new = div(tot["old"], tot["old_n"]), div(tot["new"], tot["new_n"])
    rec.update(acc_all_pooled=div(tot["all"], tot["n"]), acc_seen_pooled=div(tot["seen"], tot["n"]),
               old_acc=a_old, new_acc=a_new, H=harmonic(a_old, a_new), old_to_new=div(tot["o2n"], tot["old_n"]))
    rec["per_class"] = {c: v[0] / v[1] for c, v in sorted(rec["per_class"].items())}
    return rec


def harmonic(a_old, a_new):
    """[E.4] H = 2 a b / (a + b); None if either is unavailable, 0 if a + b = 0."""
    if a_old is None or a_new is None:
        return None
    return 0.0 if a_old + a_new == 0 else 2 * a_old * a_new / (a_old + a_new)


def average_accuracy(row):
    """[E.2] AA_t = (1/(t+1)) sum_{j=0}^{t} A_{t,j} for the row of task t (0-based)."""
    return sum(row) / len(row)


def forgetting(matrix):
    """[E.3] F_t = (1/t) sum_{j<t} (max_{s in [j, t-1]} A_{s,j} - A_{t,j}) for t >= 1 (None at t = 0), NOT clipped.
    ``matrix`` rows 0..t (row s has length s + 1)."""
    t = len(matrix) - 1
    if t < 1:
        return None
    return sum(max(matrix[s][j] for s in range(j, t)) - matrix[t][j] for j in range(t)) / t


def mean_sd(values):
    """[E.5] mean and sample standard deviation (n - 1); sd None for n < 2."""
    vals = [float(v) for v in values]
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def flat_params(model):
    return {"backbone": torch.cat([p.detach().reshape(-1).clone() for p in model.base.parameters()]),
            "head_w": model.head.weight.detach().clone(),
            "head_b": model.head.bias.detach().clone() if model.head.bias is not None else None}


def update_norms(before, model, rows_by_name):
    """Norm of the local change of the backbone, the whole head and named row groups {name: [rows]}."""
    after = flat_params(model)
    dw = after["head_w"] - before["head_w"]
    db = after["head_b"] - before["head_b"] if before["head_b"] is not None else torch.zeros(dw.shape[0],
                                                                                            device=dw.device)
    out = {"backbone": float((after["backbone"] - before["backbone"]).norm()),
           "head": float(torch.cat([dw.reshape(-1), db]).norm())}
    for name, r in rows_by_name.items():
        i = torch.as_tensor(sorted(r), dtype=torch.long, device=dw.device)
        out[name] = float(torch.cat([dw[i].reshape(-1), db[i]]).norm()) if len(r) else None
    return out

