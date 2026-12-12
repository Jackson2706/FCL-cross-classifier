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

from flcore.reliability.signals import bn_feature_distance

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


def _class_weights(boundary, y, log_probs, imgs, cfg):
    """Detached weights for one class sub-batch; log_probs is [n_experts, b, C]."""
    with torch.no_grad():
        probs = log_probs.exp()
        experts = boundary.pred[y]
        control = cfg["paper_reliability_control"]
        if len(experts) >= 2:
            u = (_entropy(probs.mean(0)) - _entropy(probs).mean(0)).clamp_min(0.0)
            w = torch.exp(-cfg["paper_beta"] * u)
            if control in {"uniform_all", "uniform_multi"}:
                w = torch.ones_like(w)
            return w, True
        k = experts[0]
        d = bn_feature_distance(boundary.teacher(k), imgs, per_sample=False)
        w = (torch.exp(-cfg["paper_singleton_beta_entropy"] * _entropy(probs[0]))
             * torch.exp(-cfg["paper_singleton_beta_bn"] * d) * boundary.s(k))
        if control in {"uniform_all", "singleton_neutral"}:
            w = torch.ones_like(w)
        return w, False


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
            bn_union = sorted({k for y in label_list for k in boundary.support[y]})
            pred_union = sorted({k for y in label_list for k in boundary.pred[y]})
            logits, stat = {}, []
            for k in sorted(set(bn_union) | set(pred_union)):
                if k in bn_union:
                    d, logits[k] = bn_feature_distance(boundary.teacher(k), imgs, per_sample=False, return_logits=True)
                    stat.append(d)
                else:
                    logits[k] = boundary.teacher(k)(imgs)
            log_p_theta = F.log_softmax(student(imgs), dim=-1)
            ce = imgs.new_zeros(batch)
            kd = imgs.new_zeros(batch)
            weights = imgs.new_zeros(batch)
            multi = torch.zeros(batch, dtype=torch.bool, device=server.device)
            for y in sorted(set(label_list)):
                idx = labels.eq(y)
                lp = torch.stack([F.log_softmax(logits[k][idx], dim=-1) for k in boundary.pred[y]])
                weights[idx], multi[idx] = _class_weights(boundary, y, lp.detach(), imgs[idx].detach(), cfg)
                ce[idx] = -lp[:, :, y].mean(0)
                kd[idx] = (lp.exp() * (lp - log_p_theta[idx].unsqueeze(0))).sum(-1).mean(0)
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
    chunks = []
    with torch.no_grad():
        for y in boundary.use_labels:
            labels = torch.full((samples_per_class,), y, device=device, dtype=torch.long)
            imgs = generator(torch.randn(samples_per_class, server.nz, device=device), labels)
            chunks.extend((y, part) for part in imgs.split(sub))
        order = torch.randperm(len(chunks)).tolist()  # fixed batch composition for the boundary
        per = int(cfg["paper_classes_per_batch"])
        batches, dbar_first = [], None
        for start in range(0, len(order), per):
            xs, ys, ws, ms, dbars, sizes = [], [], [], [], [], []
            for index in order[start:start + per]:
                y, x = chunks[index]
                d_by_k, logits = {}, {}
                for k in sorted(set(boundary.support[y]) | set(boundary.pred[y])):
                    if k in boundary.support[y]:  # gate reference: true eligible set
                        d, logits[k] = bn_feature_distance(boundary.teacher(k), x, per_sample=False, return_logits=True)
                        d_by_k[k] = float(d)
                    else:
                        logits[k] = boundary.teacher(k)(x)
                lp = torch.stack([F.log_softmax(logits[k], dim=-1) for k in boundary.pred[y]])
                w, is_multi = _class_weights(boundary, y, lp, x, cfg)
                dbars.append(float(np.mean(list(d_by_k.values()))))
                xs.append(x); ys.append(torch.full((len(x),), y, device=device, dtype=torch.long))
                ws.append(w); ms.append(torch.full((len(x),), is_multi, device=device)); sizes.append(len(x))
            weights, multi = torch.cat(ws), torch.cat(ms)
            batches.append({"x": torch.cat(xs), "y": torch.cat(ys), "w": _mean_match(weights, multi, cfg),
                            "multi": multi, "dbar": dbars, "sizes": sizes})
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
