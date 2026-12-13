"""Evaluation-only boundary diagnostics (Checkpoint 2 recovery).

Separates the four failure sources of a generative-replay baseline:
- generator forgetting / low fidelity: ``generator_report``;
- teacher forgetting: ``teacher_report``;
- classifier bias: old->new prediction flow in ``split_report``;
- representation forgetting: ``linear_probe`` on frozen features.

Real calibration rows (450-499) and test rows (500-599) are read here for
measurement only. Nothing computed here feeds training, assignment, generator
optimisation or replay. Every pass runs inside ``isolated_rng`` +
``preserved_module_mode`` with autocast off, and synthetic latents come from a
private CPU generator, so switching diagnostics on leaves training bit-identical
(tests/test_feddms_diagnostics.py).
"""

import os

import numpy as np
import torch
from flcore.common.rng import isolated_rng, preserved_module_mode

MEAN = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
STD = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
CALIB_ROWS = (450, 500)
TEST_ROWS = (500, 600)


def set_dataset(mean, std, calib_rows, test_rows):
    """Re-point the CIFAR-100 defaults above at another protocol dataset (data_utils.set_protocol_dataset).

    MEAN/STD are updated in place because client_pro and the generators hold references to them."""
    global CALIB_ROWS, TEST_ROWS
    MEAN.copy_(torch.tensor(mean, dtype=MEAN.dtype).view(1, 3, 1, 1))
    STD.copy_(torch.tensor(std, dtype=STD.dtype).view(1, 3, 1, 1))
    CALIB_ROWS, TEST_ROWS = tuple(calib_rows), tuple(test_rows)


def load_rows(data_dir, classes, rows):
    """Normalised (x, y) for rows [a, b) of each class file, matching cifar100_test_transform.

    ToPILImage turns a float tensor into bytes with mul(255).byte() (truncation), so
    the same quantisation is applied here to give bit-identical inputs.
    """
    xs, ys = [], []
    for c in classes:
        a = np.load(os.path.join(data_dir, f"{int(c)}.npy"), mmap_mode="r", allow_pickle=False)[rows[0]:rows[1]]
        xs.append(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
        ys.append(torch.full((len(a),), int(c), dtype=torch.long))
    x = torch.cat(xs).mul(255).to(torch.uint8).float().div(255)
    return (x - MEAN) / STD, torch.cat(ys)


@torch.no_grad()
def forward(model, x, device, features=False, batch=500):
    buffers = [b.detach().clone() for b in model.buffers()]
    out = []
    with isolated_rng(), preserved_module_mode(model), torch.autocast(torch.device(device).type, enabled=False):
        model.eval()
        net = model.base if features else model
        for i in range(0, len(x), batch):
            out.append(net(x[i:i + batch].to(device).float()).float().cpu())
    for before, after in zip(buffers, model.buffers()):
        if not torch.equal(before, after.detach()):
            raise AssertionError("diagnostic pass changed a model buffer")
    return torch.cat(out)


def _task_ids(y, task_of):
    return torch.tensor([task_of[int(c)] for c in y])


def split_report(logits, y, task_of, b):
    """Task-wise / class-wise accuracy, old/new split and old->new prediction flow."""
    pred = logits.argmax(1)
    t_true = _task_ids(y, task_of)
    t_pred = torch.tensor([task_of.get(int(c), -1) for c in pred])
    correct = (pred == y).float()
    per_task = [float(correct[t_true == t].mean()) for t in range(b + 1)]
    per_class = {int(c): float(correct[y == c].mean()) for c in torch.unique(y)}
    old = t_true < b
    rep = {"per_task": per_task, "per_class": per_class, "avg_seen": float(np.mean(per_task)),
           "new": per_task[b], "old": float(correct[old].mean()) if old.any() else None}
    if old.any():
        prob = logits.softmax(1)
        new_cls = [c for c, t in task_of.items() if t == b]
        rep["old_pred_into_new_task"] = float((t_pred[old] == b).float().mean())
        rep["old_pred_into_other_old_task"] = float(((t_pred[old] < b) & (t_pred[old] != t_true[old])).float().mean())
        rep["old_pred_into_unseen"] = float((t_pred[old] == -1).float().mean())
        rep["old_mass_on_new_classes"] = float(prob[old][:, new_cls].sum(1).mean())
        # share of all predictions landing in the newest task (1/(b+1) if unbiased)
        rep["pred_share_new_task"] = float((t_pred == b).float().mean())
    return rep


def ensemble_probs(teacher_logits, eligible, y):
    """Uniform average of softmax over teachers eligible for each sample's label (as C1 targets)."""
    probs = torch.zeros(len(y), teacher_logits[next(iter(teacher_logits))].shape[1])
    count = torch.zeros(len(y))
    for k, lg in teacher_logits.items():
        mask = torch.tensor([int(c) in eligible[k] for c in y])
        probs[mask] += lg[mask].softmax(1)
        count += mask.float()
    has = count > 0
    probs[has] /= count[has].unsqueeze(1)
    return probs, has


def teacher_report(teacher_logits, eligible, y, task_of, b):
    """Per-client and uniform-ensemble accuracy of the boundary teachers on real rows."""
    t_true = _task_ids(y, task_of)
    clients = {}
    for k, lg in teacher_logits.items():
        correct = (lg.argmax(1) == y).float()
        clients[int(k)] = [float(correct[(t_true == t)].mean()) for t in range(b + 1)]
    probs, has = ensemble_probs(teacher_logits, eligible, y)
    correct = (probs.argmax(1) == y).float()
    true_mass = probs.gather(1, y.view(-1, 1)).squeeze(1)
    per_task = [float(correct[(t_true == t) & has].mean()) if ((t_true == t) & has).any() else None
                for t in range(b + 1)]
    mat = np.array([v for v in clients.values()])
    return {"ensemble_per_task": per_task,
            "ensemble_true_class_mass_per_task": [float(true_mass[(t_true == t) & has].mean())
                                                  if ((t_true == t) & has).any() else None for t in range(b + 1)],
            "client_mean_per_task": mat.mean(0).tolist(), "client_max_per_task": mat.max(0).tolist(),
            "clients": clients}


@torch.no_grad()
def sample_generator(generator, classes, n_per_class, nz, device, seed):
    gen = torch.Generator().manual_seed(int(seed))
    labels = torch.tensor([int(c) for c in classes for _ in range(n_per_class)])
    z = torch.randn(len(labels), nz, generator=gen)
    out = []
    with isolated_rng(), preserved_module_mode(generator), torch.autocast(torch.device(device).type, enabled=False):
        generator.eval()  # the mode build_synthetic_set samples in
        for i in range(0, len(labels), 500):
            out.append(generator(z[i:i + 500].to(device), labels[i:i + 500].to(device)).float().cpu())
    return torch.cat(out), labels


def generator_report(x_syn, y_syn, teacher_logits_syn, eligible, global_logits_syn,
                     f_syn, f_real, y_real, x_real, task_of, b):
    """Synthetic class fidelity per task.

    teacher_agreement: the uniform eligible-teacher ensemble predicts the intended label
    (what the generator was optimised for). real_ncm: nearest real class mean in the
    global model's feature space (calibration rows), an independent check that a
    sample looks like its class rather than only fooling the teachers.
    """
    t_syn = _task_ids(y_syn, task_of)
    probs, _ = ensemble_probs(teacher_logits_syn, eligible, y_syn)
    agree = (probs.argmax(1) == y_syn).float()
    g_agree = (global_logits_syn.argmax(1) == y_syn).float()
    classes = sorted({int(c) for c in y_real})
    means = torch.stack([f_real[y_real == c].mean(0) for c in classes])
    fs = torch.nn.functional.normalize(f_syn, dim=1)
    ms = torch.nn.functional.normalize(means, dim=1)
    ncm = torch.tensor(classes)[(fs @ ms.T).argmax(1)]
    ncm_ok = (ncm == y_syn).float()
    cos_own = (fs * ms[[classes.index(int(c)) for c in y_syn]]).sum(1)
    per_class_agree = {int(c): float(agree[y_syn == c].mean()) for c in torch.unique(y_syn)}

    def by_task(v):
        return [float(v[t_syn == t].mean()) for t in range(b + 1)]

    return {"teacher_agreement_per_task": by_task(agree), "global_model_agreement_per_task": by_task(g_agree),
            "real_ncm_accuracy_per_task": by_task(ncm_ok), "cos_to_own_real_class_mean_per_task": by_task(cos_own),
            "coverage_teacher_agreement_ge_0.5": float(np.mean([v >= 0.5 for v in per_class_agree.values()])),
            "pixel_mean_syn": x_syn.mean((0, 2, 3)).tolist(), "pixel_std_syn": x_syn.std((0, 2, 3)).tolist(),
            "pixel_mean_real": x_real.mean((0, 2, 3)).tolist(), "pixel_std_real": x_real.std((0, 2, 3)).tolist()}


def linear_probe(f_fit, y_fit, f_eval, y_eval, task_of, b, ridge=1e-2):
    """Ridge-regression probe on frozen features (fp64): fit on calibration, score on test."""
    classes = sorted({int(c) for c in y_fit})
    idx = {c: i for i, c in enumerate(classes)}
    mu, sd = f_fit.double().mean(0), f_fit.double().std(0) + 1e-6
    a = torch.cat([(f_fit.double() - mu) / sd, torch.ones(len(f_fit), 1, dtype=torch.float64)], 1)
    e = torch.cat([(f_eval.double() - mu) / sd, torch.ones(len(f_eval), 1, dtype=torch.float64)], 1)
    target = torch.zeros(len(y_fit), len(classes), dtype=torch.float64)
    target[torch.arange(len(y_fit)), torch.tensor([idx[int(c)] for c in y_fit])] = 1.0
    gram = a.T @ a
    gram += ridge * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=torch.float64)
    w = torch.linalg.solve(gram, a.T @ target)
    pred = torch.tensor(classes)[(e @ w).argmax(1)]
    correct = (pred == y_eval).float()
    t_eval = _task_ids(y_eval, task_of)
    return {"per_task": [float(correct[t_eval == t].mean()) for t in range(b + 1)],
            "avg_seen": float(correct.mean())}


def boundary_diagnostics(b, global_pre, global_post, teachers, generator, nz, data_dir, class_order, cpt, device,
                         n_syn_per_class=50, seed=0):
    """All diagnostics for boundary b. teachers: {cid: (model, eligible classes)}; models may be None."""
    seen = [int(c) for c in class_order[:cpt * (b + 1)]]
    task_of = {int(c): i // cpt for i, c in enumerate(class_order[:cpt * (b + 1)])}
    xc, yc = load_rows(data_dir, seen, CALIB_ROWS)
    xt, yt = load_rows(data_dir, seen, TEST_ROWS)
    out = {"boundary": int(b)}
    feats = {}
    for name, model in (("pre", global_pre), ("post", global_post)):
        if model is None:
            continue
        out[f"{name}_calibration"] = split_report(forward(model, xc, device), yc, task_of, b)
        out[f"{name}_test"] = split_report(forward(model, xt, device), yt, task_of, b)
        fc, ft = forward(model, xc, device, features=True), forward(model, xt, device, features=True)
        feats[name] = fc
        out[f"{name}_linear_probe"] = linear_probe(fc, yc, ft, yt, task_of, b)
    eligible = {k: {int(c) for c in v[1]} for k, v in (teachers or {}).items()}
    if teachers:
        t_logits = {k: forward(m, xc, device) for k, (m, _) in teachers.items()}
        out["teachers_calibration"] = teacher_report(t_logits, eligible, yc, task_of, b)
    if generator is not None and teachers and global_post is not None:
        x_syn, y_syn = sample_generator(generator, seen, n_syn_per_class, nz, device, seed)
        t_syn = {k: forward(m, x_syn, device) for k, (m, _) in teachers.items()}
        out["generator"] = generator_report(
            x_syn, y_syn, t_syn, eligible, forward(global_post, x_syn, device),
            forward(global_post, x_syn, device, features=True), feats["post"], yc, xc, task_of, b)
    return out
