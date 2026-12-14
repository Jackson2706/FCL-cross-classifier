"""Evaluation and gradient diagnostics of FedDMS v2 (docs/FedDMS_V2_EXPERIMENT_PROTOCOL.md §5).
Nothing here changes a model's parameters, buffers, train/eval flags, the optimizer or any training RNG."""

import copy

import torch
from flcore.common.rng import isolated_rng, preserved_module_mode
from flcore.feddms_v2.losses import combine, loss_terms

NEAR_ZERO = 1e-12


def _blocks(model, hist_rows, cur_rows):
    base = [p for p in model.base.parameters()]
    head = [model.head.weight] + ([model.head.bias] if model.head.bias is not None else [])
    return base, head, hist_rows, cur_rows


def _rows_norm(grads_head, rows):
    if not rows:
        return None
    idx = torch.as_tensor(sorted(rows), device=grads_head[0].device)
    parts = [g[idx].reshape(-1) for g in grads_head if g is not None]
    return torch.cat(parts)


def _flat(gs):
    return torch.cat([g.reshape(-1) for g in gs]) if gs else torch.zeros(0)


def _pair(a, b):
    na, nb = float(a.norm()), float(b.norm())
    cos = float(a @ b / (na * nb)) if na > NEAR_ZERO and nb > NEAR_ZERO else None  # undefined near zero
    return na, nb, cos


def term_gradients(model, x, y, is_replay, teacher=None, absent=(), kd_classes=(), temperature=2.0,
                   replay_weight=1.0, kd_weight=0.0, hist_rows=(), cur_rows=()):
    """Gradients of each loss term (new CE, replay CE, KD) per block, computed on a deep copy in fp32 under an
    isolated RNG. Returns norms, weighted norms and pairwise cosines (None when a norm is ~0)."""
    with isolated_rng():
        m = copy.deepcopy(model)
        m.train(model.training)
        tlog = None
        if teacher is not None and is_replay.any():
            with torch.no_grad(), preserved_module_mode(teacher):
                teacher.eval()
                tlog = teacher(x[is_replay]).float()
        out = m(x).float()
        terms = loss_terms(out, y, is_replay, tlog, absent, kd_classes, temperature)
        params = [p for p in m.parameters()]
        base_n = len(list(m.base.parameters()))
        grads = {}
        for name, t in terms.items():
            if t.requires_grad:
                g = torch.autograd.grad(t, params, retain_graph=True, allow_unused=True)
                grads[name] = [torch.zeros_like(p) if gi is None else gi.detach() for gi, p in zip(g, params)]
            else:
                grads[name] = [torch.zeros_like(p) for p in params]
    weights = {"new_ce": 1.0, "replay_ce": float(replay_weight), "kd": float(kd_weight)}
    rep = {"terms": {k: float(v) for k, v in terms.items()}, "blocks": {}}
    for block in ("backbone", "head", "historical_rows", "current_rows"):
        vec = {}
        for name, g in grads.items():
            if block == "backbone":
                vec[name] = _flat(g[:base_n])
            elif block == "head":
                vec[name] = _flat(g[base_n:])
            else:
                v = _rows_norm(g[base_n:], hist_rows if block == "historical_rows" else cur_rows)
                if v is None:
                    vec = None
                    break
                vec[name] = v
        if vec is None:
            rep["blocks"][block] = None
            continue
        b = {f"{k}_norm": float(v.norm()) for k, v in vec.items()}
        b.update({f"{k}_weighted_norm": weights[k] * float(v.norm()) for k, v in vec.items()})
        total = sum(weights[k] * v for k, v in vec.items())
        b["total_weighted_norm"] = float(total.norm())
        for a, c in (("new_ce", "replay_ce"), ("new_ce", "kd"), ("replay_ce", "kd")):
            b[f"cos_{a}_{c}"] = _pair(vec[a], vec[c])[2]
        rep["blocks"][block] = b
    del m
    return rep


def flat_params(model):
    return {"backbone": torch.cat([p.detach().reshape(-1).clone() for p in model.base.parameters()]),
            "head_w": model.head.weight.detach().clone(),
            "head_b": model.head.bias.detach().clone() if model.head.bias is not None else None}


def update_norms(before, model, hist_rows, cur_rows, absent_rows):
    after = flat_params(model)
    dw = after["head_w"] - before["head_w"]
    db = (after["head_b"] - before["head_b"]) if before["head_b"] is not None else torch.zeros(dw.shape[0], device=dw.device)
    def rows(r):
        if not r:
            return None
        i = torch.as_tensor(sorted(r), device=dw.device)
        return float(torch.cat([dw[i].reshape(-1), db[i]]).norm())
    return {"backbone": float((after["backbone"] - before["backbone"]).norm()),
            "head": float(torch.cat([dw.reshape(-1), db]).norm()),
            "historical_rows": rows(hist_rows), "current_rows": rows(cur_rows), "absent_rows": rows(absent_rows)}


@torch.no_grad()
def eval_metrics(model, data_by_task, seen, old, new, device, batch=500):
    """Global test metrics over the tasks seen so far. ``data_by_task`` [(x, y)] for tasks 0..t.
    Primary: argmax over the seen classes. Also: argmax over all outputs (the common evaluator),
    old-only masked accuracy, old->new and new->old prediction rates, per-class accuracy."""
    buffers = [b.detach().clone() for b in model.buffers()]
    seen_t = torch.tensor(sorted(seen), device=device)
    old_t = torch.tensor(sorted(old), device=device) if old else None
    new_set, old_set = set(new), set(old)
    rec = {"per_class": {}, "n": 0}
    cnt = {k: 0 for k in ("ok_seen", "ok_all", "old_n", "old_ok", "new_n", "new_ok", "old_only_ok", "o2n", "n2o", "unseen")}
    with isolated_rng(), preserved_module_mode(model), torch.autocast("cuda" if "cuda" in str(device) else "cpu", enabled=False):
        model.eval()
        for x, y in data_by_task:
            for s in range(0, len(y), batch):
                xb, yb = x[s:s + batch].to(device).float(), y[s:s + batch].to(device)
                out = model(xb).float()
                p_seen = seen_t[out[:, seen_t].argmax(1)]
                p_all = out.argmax(1)
                cnt["ok_seen"] += int((p_seen == yb).sum())
                cnt["ok_all"] += int((p_all == yb).sum())
                cnt["unseen"] += int((~torch.isin(p_all, seen_t)).sum())
                is_old = torch.isin(yb, old_t) if old_t is not None else torch.zeros_like(yb, dtype=torch.bool)
                is_new = ~is_old
                pred_new = torch.isin(p_seen, torch.tensor(sorted(new_set), device=device))
                cnt["old_n"] += int(is_old.sum()); cnt["new_n"] += int(is_new.sum())
                cnt["old_ok"] += int((p_seen == yb)[is_old].sum()); cnt["new_ok"] += int((p_seen == yb)[is_new].sum())
                cnt["o2n"] += int(pred_new[is_old].sum()); cnt["n2o"] += int((~pred_new)[is_new].sum())
                if old_t is not None and is_old.any():
                    p_old = old_t[out[is_old][:, old_t].argmax(1)]
                    cnt["old_only_ok"] += int((p_old == yb[is_old]).sum())
                for c in torch.unique(yb).tolist():
                    m = yb == c
                    pc = rec["per_class"].setdefault(int(c), [0, 0])
                    pc[0] += int((p_seen[m] == c).sum()); pc[1] += int(m.sum())
                rec["n"] += len(yb)
    for b0, b1 in zip(buffers, model.buffers()):
        if not torch.equal(b0, b1):
            raise AssertionError("evaluation changed a model buffer")
    div = lambda a, b: a / b if b else None
    rec.update(acc_seen=div(cnt["ok_seen"], rec["n"]), acc_all_outputs=div(cnt["ok_all"], rec["n"]),
               old_acc=div(cnt["old_ok"], cnt["old_n"]), new_acc=div(cnt["new_ok"], cnt["new_n"]),
               old_only_acc=div(cnt["old_only_ok"], cnt["old_n"]), old_to_new=div(cnt["o2n"], cnt["old_n"]),
               new_to_old=div(cnt["n2o"], cnt["new_n"]), to_unseen=div(cnt["unseen"], rec["n"]))
    rec["per_class"] = {c: v[0] / v[1] for c, v in sorted(rec["per_class"].items())}
    return rec


@torch.no_grad()
def retention_stats(model, x, y, competitors, device, teacher_logits=None, gamma=0.0, batch=256):
    """Model on the client's retained exemplars (test transform applied by the caller): per-class correct
    counts, mean margin over competitors and, with teacher logits, mean KL(teacher || model) over competitors."""
    comp = torch.tensor(sorted(int(c) for c in competitors), device=device)
    with isolated_rng(), preserved_module_mode(model):
        model.eval()
        logits = torch.cat([model(x[s:s + batch].to(device).float()).float() for s in range(0, len(y), batch)])
    yd = y.to(device)
    z = logits[:, comp]
    pos = {int(c): i for i, c in enumerate(comp.tolist())}
    yi = torch.tensor([pos[int(c)] for c in y], device=device)
    true = z[torch.arange(len(yi)), yi]
    other = z.clone(); other[torch.arange(len(yi)), yi] = float("-inf")
    margin = true - other.max(1).values
    out = {"logits": logits.cpu(), "per_class": {}}
    kl = None
    if teacher_logits is not None:
        pt = torch.softmax(teacher_logits.to(device)[:, comp], 1)
        kl = (pt * (pt.clamp_min(1e-30).log() - torch.log_softmax(z, 1))).sum(1)
    for c in torch.unique(yd).tolist():
        m = yd == c
        out["per_class"][int(c)] = {"n": int(m.sum()), "correct": int((margin[m] > 0).sum()),
                                    "certified": int((margin[m] >= gamma - 1e-6).sum()),
                                    "margin_sum": float(margin[m].sum()),
                                    "kl_sum": float(kl[m].sum()) if kl is not None else None}
    return out
