"""Manuscript-defined server objectives (protocol ``fedrua_corrected_v1``).

Implements method Sec. 3 of the ICLR'27 submission as written:
  * reliability: generalized JS ``w = exp(-beta*u)`` for |K_y|>=2; singleton
    fallback ``exp(-b1 H(p_k)) exp(-b2 d_k(X_y)) s_k``; detached, unnormalized;
  * generator: L_cls + L_kd (KL(p_k||p_theta), gradients through teachers and
    the global classifier into the generator, parameters frozen) + 0.1 L_stat
    with L_stat the mean of d_k(full mixed batch) over the eligible union;
  * classifier replay: fixed synthetic set (samples_per_class per usable
    label), class sub-batches, gate 1{mean_k d_k(X_y) <= tau} with tau the 75th
    percentile of the first clean batch, pixel-space FGSM (8/255, clipped to
    [0,1] before normalization), objective mean r*[CE + lambda_adv*g*CE_adv].
Teacher logits use the full label vocabulary (no unobserved-class masking).

Newly specified choices (manuscript silent) are documented in
rebuttal/iclr2027/CONFIGS.md; controls are single switches (CAMPAIGN Sec. 7).
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


RELIABILITY_CONTROLS = {
    "none", "uniform_all", "uniform_multi", "singleton_neutral",
    "mean_weight_matched", "random_predictive_teachers",
}
GATE_CONTROLS = {"calibrated", "always_open", "always_closed", "admission_matched_random"}
ADV_BRANCHES = {"fgsm", "extra_clean"}

PAPER_V1_DEFAULTS = {
    "paper_beta": 1.0,
    "paper_singleton_beta_entropy": 1.0,
    "paper_singleton_beta_bn": 0.01,
    "paper_update_alpha": 1.0,
    "paper_update_tau": 1.5,
    "paper_lambda_cls": 1.0,
    "paper_lambda_kd": 1.0,
    "paper_lambda_stat": 0.1,
    "paper_generator_batch_size": 128,
    "paper_lambda_adv": 0.5,
    "paper_adv_epsilon_pixel": 8.0 / 255.0,
    "paper_gate_percentile": 75.0,
    "paper_subbatch_size": 16,
    "paper_classes_per_batch": 8,
    "paper_classifier_epochs": 50,
    "paper_reliability_control": "none",
    "paper_gate_control": "calibrated",
    "paper_adv_branch": "fgsm",
    "paper_control_seed": 0,
}


def resolve_config(args):
    cfg = {key: getattr(args, key, value) for key, value in PAPER_V1_DEFAULTS.items()}
    if cfg["paper_reliability_control"] not in RELIABILITY_CONTROLS:
        raise ValueError(f"paper_reliability_control must be one of {sorted(RELIABILITY_CONTROLS)}")
    if cfg["paper_gate_control"] not in GATE_CONTROLS:
        raise ValueError(f"paper_gate_control must be one of {sorted(GATE_CONTROLS)}")
    if cfg["paper_adv_branch"] not in ADV_BRANCHES:
        raise ValueError(f"paper_adv_branch must be one of {sorted(ADV_BRANCHES)}")
    return cfg


def phase_start():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def phase_end(started):
    """Wall time (CUDA-synchronized) and peak VRAM of one server phase."""
    out = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        out["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2 ** 20
    out["seconds"] = time.perf_counter() - started
    return out


def update_deviation_factors(deltas, alpha, tau):
    """Eq. trust: s_k = exp(-alpha [Delta_k - tau * median_j Delta_j]_+)."""
    if not deltas:
        return {}
    median = float(np.median(list(deltas.values())))
    return {k: math.exp(-alpha * max(0.0, d - tau * median)) for k, d in deltas.items()}


def _entropy(probs):
    return -(probs * probs.clamp_min(torch.finfo(probs.dtype).tiny).log()).sum(-1)


def _frozen(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class _Boundary:
    """Per-boundary eligibility, predictive teacher sets, and control RNG."""

    def __init__(self, server, cfg, seen_classes, boundary):
        self.cfg = cfg
        self.pool = server._effective_teacher_pool(None)
        self.device = server.device
        for info in self.pool.values():
            _frozen(info["model"].to(self.device))
        self.support = {
            int(y): [int(k) for k, info in self.pool.items() if int(y) in {int(c) for c in info["label"]}]
            for y in seen_classes
        }
        self.use_labels = [y for y in sorted(self.support) if self.support[y]]
        self.pred = {y: list(ids) for y, ids in self.support.items()}
        self.rng = np.random.default_rng([int(cfg["paper_control_seed"]), int(boundary)])
        self.changed_classes, self.overlap = 0, []
        if cfg["paper_reliability_control"] == "random_predictive_teachers":
            bank = sorted(int(k) for k in self.pool)
            for y in self.use_labels:
                n = len(self.support[y])
                chosen = sorted(int(k) for k in self.rng.choice(bank, size=n, replace=False))
                self.overlap.append(len(set(chosen) & set(self.support[y])) / n)
                self.changed_classes += int(chosen != sorted(self.support[y]))
                self.pred[y] = chosen

    def teacher(self, k):
        return self.pool[k]["model"]

    def s(self, k):
        return float(self.pool[k].get("update_factor", 1.0))

    def counts(self):
        sizes = [len(self.support[y]) for y in self.support]
        return {
            "seen": len(sizes), "usable": len(self.use_labels),
            "zero": sum(n == 0 for n in sizes), "singleton": sum(n == 1 for n in sizes),
            "multi": sum(n >= 2 for n in sizes),
            "mean_eligible": float(np.mean(sizes)) if sizes else 0.0,
        }


def teacher_pass(model, x, batch=False, per_sample=False, segments=None, num_segments=None):
    """One forward of an expert with BN-input moments (manuscript d_k, raw layer sum).

    Returns logits and, as requested, d_k over the whole batch, d_k of each single
    sample, and d_k of each segment (class sub-batch) given integer ``segments``.
    Moments use E[x] and E[x^2] over batch and spatial dims (biased variance), so a
    segment's d_k equals d_k computed on that sub-batch alone.
    """
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    captured = []
    hooks = [layer.register_forward_hook(lambda mod, inp, out: captured.append(inp[0])) for layer in layers]
    try:
        logits = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    d_batch = x.new_zeros(()) if batch else None
    d_sample = x.new_zeros(x.shape[0]) if per_sample else None
    d_seg = x.new_zeros(num_segments) if segments is not None else None
    if segments is not None:
        counts = torch.bincount(segments, minlength=num_segments).clamp_min(1).to(x.dtype).unsqueeze(1)
    for layer, feature in zip(layers, captured):
        rm, rv = layer.running_mean, layer.running_var
        ms, qs = feature.mean(dim=(2, 3)), (feature * feature).mean(dim=(2, 3))
        if batch:
            mu = ms.mean(0)
            d_batch = d_batch + torch.norm(mu - rm, 2) + torch.norm(qs.mean(0) - mu * mu - rv, 2)
        if per_sample:
            d_sample = d_sample + torch.linalg.vector_norm(ms - rm, dim=1) \
                + torch.linalg.vector_norm(qs - ms * ms - rv, dim=1)
        if segments is not None:
            mu_c = ms.new_zeros(num_segments, ms.shape[1]).index_add_(0, segments, ms) / counts
            q_c = qs.new_zeros(num_segments, qs.shape[1]).index_add_(0, segments, qs) / counts
            d_seg = d_seg + torch.linalg.vector_norm(mu_c - rm, dim=1) \
                + torch.linalg.vector_norm(q_c - mu_c * mu_c - rv, dim=1)
    return logits, d_batch, d_sample, d_seg


def _weights(log_probs, mask, d_sole, s_sole, cfg):
    """Detached reliability for every sample. log_probs [K,N,C]; mask [K,N] = predictive experts.

    |K_y|>=2: exp(-beta * JS) over the masked experts; |K_y|==1: the singleton
    fallback with the sole expert's class-sub-batch discrepancy d_sole and factor s_sole.
    """
    with torch.no_grad():
        m = mask.to(log_probs.dtype)
        n = m.sum(0)
        probs = log_probs.exp()
        entropy_k = _entropy(probs)
        pbar = (m.unsqueeze(-1) * probs).sum(0) / n.clamp_min(1).unsqueeze(-1)
        u = (_entropy(pbar) - (m * entropy_k).sum(0) / n.clamp_min(1)).clamp_min(0.0)
        w_multi = torch.exp(-cfg["paper_beta"] * u)
        w_single = (torch.exp(-cfg["paper_singleton_beta_entropy"] * (m * entropy_k).sum(0))
                    * torch.exp(-cfg["paper_singleton_beta_bn"] * d_sole) * s_sole)
        control = cfg["paper_reliability_control"]
        if control in {"uniform_all", "uniform_multi"}:
            w_multi = torch.ones_like(w_multi)
        if control in {"uniform_all", "singleton_neutral"}:
            w_single = torch.ones_like(w_single)
        multi = n >= 2
        return torch.where(multi, w_multi, w_single), multi


def _masks(boundary, labels, experts, which):
    table = {k: i for i, k in enumerate(experts)}
    mask = torch.zeros(len(experts), len(labels), dtype=torch.bool)
    for b, y in enumerate(labels.tolist()):
        for k in getattr(boundary, which)[y]:
            mask[table[k], b] = True
    return mask.to(labels.device)


def _mean_match(weights, multi, cfg):
    if cfg["paper_reliability_control"] != "mean_weight_matched":
        return weights
    weights = weights.clone()
    for mask in (multi, ~multi):
        if mask.any():
            weights[mask] = weights[mask].mean()
    return weights


def _weight_summary(weights, multi):
    out = {}
    for name, mask in (("multi", multi), ("singleton", ~multi)):
        values = weights[mask].float().cpu()
        out[name] = None if values.numel() == 0 else {
            "n": int(values.numel()), "mean": float(values.mean()), "min": float(values.min()),
            "q10": float(values.quantile(0.1)), "q50": float(values.quantile(0.5)),
            "q90": float(values.quantile(0.9)), "max": float(values.max()),
        }
    return out


def train_generator(server, cfg, seen_classes, boundary_id, steps):
    boundary = _Boundary(server, cfg, seen_classes, boundary_id)
    record = {"boundary": int(boundary_id), "stage": "generator", "eligibility": boundary.counts(),
              "random_teacher_changed_classes": boundary.changed_classes,
              "random_teacher_mean_overlap": float(np.mean(boundary.overlap)) if boundary.overlap else None}
    if not boundary.use_labels or steps <= 0:
        record["skipped"] = "no usable labels" if not boundary.use_labels else "steps=0"
        return record, boundary
    generator, student = server.global_generator, server.global_model
    generator.train()
    student.eval()
    student_flags = [p.requires_grad for p in student.parameters()]
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    use = torch.tensor(boundary.use_labels, device=server.device)
    batch = min(len(use), int(cfg["paper_generator_batch_size"]))
    first = last = None
    try:
        for step in range(int(steps)):
            labels = use[torch.randperm(len(use), device=server.device)[:batch]]
            imgs = generator(torch.randn(batch, server.nz, device=server.device), labels)
            label_list = labels.tolist()
            assert len(set(label_list)) == len(label_list)  # one sample per label: X_y is that sample
            bn_union = sorted({k for y in label_list for k in boundary.support[y]})
            experts = sorted(set(bn_union) | {k for y in label_list for k in boundary.pred[y]})
            outs = [teacher_pass(boundary.teacher(k), imgs, batch=k in bn_union, per_sample=True) for k in experts]
            stat = [out[1] for k, out in zip(experts, outs) if k in bn_union]
            lp = torch.stack([F.log_softmax(out[0], dim=-1) for out in outs])  # [K,B,C]
            pred = _masks(boundary, labels, experts, "pred")
            m = pred.to(lp.dtype)
            n = m.sum(0)
            sole = pred.to(torch.int64).argmax(0)
            d_sample = torch.stack([out[2] for out in outs]).detach()
            factors = torch.tensor([boundary.s(k) for k in experts], device=imgs.device, dtype=imgs.dtype)
            columns = torch.arange(batch, device=imgs.device)
            weights, multi = _weights(lp.detach(), pred, d_sample[sole, columns], factors[sole], cfg)
            log_p_theta = F.log_softmax(student(imgs), dim=-1)
            ce = -(m * lp.gather(2, labels.view(1, -1, 1).expand(len(experts), -1, 1)).squeeze(-1)).sum(0) / n
            kd = (m * (lp.exp() * (lp - log_p_theta.unsqueeze(0))).sum(-1)).sum(0) / n
            weights = _mean_match(weights, multi, cfg).detach()
            loss_cls, loss_kd = (weights * ce).mean(), (weights * kd).mean()
            loss_stat = torch.stack(stat).mean()
            loss = (cfg["paper_lambda_cls"] * loss_cls + cfg["paper_lambda_kd"] * loss_kd
                    + cfg["paper_lambda_stat"] * loss_stat)
            server.optimizer_g.zero_grad()
            loss.backward()
            clip = server.generator_grad_clip if server.generator_grad_clip > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), clip)
            finite = bool(torch.isfinite(loss) and torch.isfinite(grad_norm))
            if finite:
                server.optimizer_g.step()
            last = {"step": step, "loss": float(loss), "cls": float(loss_cls), "kd": float(loss_kd),
                    "stat": float(loss_stat), "grad_norm": float(grad_norm), "finite": finite,
                    "weights": _weight_summary(weights, multi)}
            first = first or last
    finally:
        for parameter, flag in zip(student.parameters(), student_flags):
            parameter.requires_grad_(flag)
    server._generator_version += 1
    record.update({"steps": int(steps), "batch": batch, "first_step": first, "last_step": last})
    return record, boundary


def _bn_eval(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def pixel_fgsm(model, x, y, epsilon, mean, std):
    """FGSM in [0,1] pixel space for normalized inputs: radius epsilon/std, clip to valid range."""
    attack = x.detach().clone().requires_grad_(True)
    grad = torch.autograd.grad(F.cross_entropy(model(attack), y), attack)[0]
    lo, hi = -mean / std, (1.0 - mean) / std
    return torch.maximum(torch.minimum(attack + (epsilon / std) * grad.sign(), hi), lo).detach()


def train_classifier(server, cfg, boundary, boundary_id, samples_per_class, mean, std):
    record = {"boundary": int(boundary_id), "stage": "classifier"}
    if not boundary.use_labels:
        record["skipped"] = "no usable labels"
        return record
    device, model, generator = server.device, server.global_model, server.global_generator
    generator.eval()
    sub = int(cfg["paper_subbatch_size"])
    with torch.no_grad():
        images, chunk_class = [], []
        for y in boundary.use_labels:
            labels = torch.full((samples_per_class,), y, device=device, dtype=torch.long)
            imgs = generator(torch.randn(samples_per_class, server.nz, device=device), labels)
            for part in imgs.split(sub):
                images.append(part)
                chunk_class.append(y)
        order = torch.randperm(len(images)).tolist()  # fixed batch composition for the boundary
        sizes = [len(part) for part in images]
        x_all = torch.cat(images)
        chunk_id = torch.repeat_interleave(torch.arange(len(images), device=device),
                                           torch.tensor(sizes, device=device))
        y_all = torch.tensor(chunk_class, device=device)[chunk_id]
        experts = sorted(int(k) for k in boundary.pool)
        starts = torch.tensor([0] + sizes).cumsum(0).tolist()
        logits_all, d_seg = None, torch.full((len(experts), len(images)), float("nan"), device=device)
        for row, k in enumerate(experts):
            needed = [c for c, y in enumerate(chunk_class) if k in boundary.support[y] or k in boundary.pred[y]]
            for group in range(0, len(needed), 128):  # whole chunks only, <= 2048 images per forward
                ids = needed[group:group + 128]
                piece = torch.cat([torch.arange(starts[c], starts[c + 1], device=device) for c in ids])
                out, _, _, seg = teacher_pass(boundary.teacher(k), x_all[piece],
                                              segments=chunk_id[piece], num_segments=len(images))
                if logits_all is None:
                    logits_all = x_all.new_zeros(len(experts), len(x_all), out.shape[1])
                logits_all[row, piece] = out
                d_seg[row, ids] = seg[ids]
        pred = _masks(boundary, y_all, experts, "pred")
        sole = pred.to(torch.int64).argmax(0)
        factors = torch.tensor([boundary.s(k) for k in experts], device=device)
        w_all, multi_all = _weights(F.log_softmax(logits_all, dim=-1), pred, d_seg[sole, chunk_id],
                                    factors[sole], cfg)
        support = _masks(boundary, torch.tensor(chunk_class, device=device), experts, "support")
        dbar_all = torch.where(support, d_seg, torch.zeros_like(d_seg)).sum(0) / support.sum(0)
        per = int(cfg["paper_classes_per_batch"])
        batches = []
        for start in range(0, len(order), per):
            ids = order[start:start + per]
            idx = torch.cat([torch.arange(starts[c], starts[c + 1], device=device) for c in ids])
            batches.append({"x": x_all[idx], "y": y_all[idx], "w": _mean_match(w_all[idx], multi_all[idx], cfg),
                            "multi": multi_all[idx], "dbar": [float(dbar_all[c]) for c in ids],
                            "sizes": [sizes[c] for c in ids]})
        tau = float(np.percentile(batches[0]["dbar"], cfg["paper_gate_percentile"]))
        control = cfg["paper_gate_control"]
        rng = np.random.default_rng([int(cfg["paper_control_seed"]), int(boundary_id), 1])
        admitted_chunks = total_chunks = 0
        for b in batches:
            gate = np.array([d <= tau for d in b["dbar"]])
            if control == "always_open":
                gate[:] = True
            elif control == "always_closed":
                gate[:] = False
            elif control == "admission_matched_random":
                count = int(gate.sum())
                gate[:] = False
                gate[rng.choice(len(gate), size=count, replace=False)] = True
            admitted_chunks += int(gate.sum()); total_chunks += len(gate)
            b["g"] = torch.cat([torch.full((n,), bool(g), device=device) for n, g in zip(b["sizes"], gate)])
    all_w = torch.cat([b["w"] for b in batches]); all_multi = torch.cat([b["multi"] for b in batches])
    all_g = torch.cat([b["g"] for b in batches])
    server._bind_classifier_optimizer()
    optimizer = server.optimizer_c
    before = [p.detach().clone() for p in model.parameters()]
    _bn_eval(model)
    lam, eps = float(cfg["paper_lambda_adv"]), float(cfg["paper_adv_epsilon_pixel"])
    epochs, losses, skipped = int(cfg["paper_classifier_epochs"]), [], 0
    for epoch in range(epochs):
        total = adv_mass = 0.0
        for index in torch.randperm(len(batches)).tolist():
            b = batches[index]
            x, y, w, g = b["x"], b["y"], b["w"], b["g"]
            ce = F.cross_entropy(model(x), y, reduction="none")
            loss = (w * ce).mean()
            if g.any():
                if cfg["paper_adv_branch"] == "fgsm":
                    x_adv = pixel_fgsm(model, x[g], y[g], eps, mean, std)
                    extra = (w[g] * F.cross_entropy(model(x_adv), y[g], reduction="none")).sum()
                else:  # gated_extra_clean: same gate and coefficient, clean CE
                    extra = (w[g] * ce[g]).sum()
                loss = loss + lam * extra / len(y)
                adv_mass += float(extra.detach())
            optimizer.zero_grad()
            loss.backward()
            if torch.isfinite(loss):
                optimizer.step()
            else:
                skipped += 1
            total += float(loss.detach())
        losses.append({"epoch": epoch, "mean_loss": total / len(batches), "weighted_adv_mass": adv_mass})
    model.train()
    update = math.sqrt(sum(float((p.detach() - q).pow(2).sum()) for p, q in zip(model.parameters(), before)))
    record.update({
        "samples": int(all_w.numel()), "batches": len(batches), "subbatch_size": sub,
        "epochs": epochs, "optimizer_steps": epochs * len(batches) - skipped, "skipped_nonfinite": skipped,
        "gate": {"control": control, "tau": tau, "calibration_batch": 0,
                 "calibration_dbar": batches[0]["dbar"], "admitted_subbatches": admitted_chunks,
                 "total_subbatches": total_chunks, "admitted_samples": int(all_g.sum()),
                 "admission_rate": admitted_chunks / max(1, total_chunks)},
        "weights": _weight_summary(all_w, all_multi),
        "weighted_clean_mass_per_epoch": float(all_w.sum()),
        "first_epoch": losses[0], "last_epoch": losses[-1],
        "classifier_update_l2": update,
    })
    return record
