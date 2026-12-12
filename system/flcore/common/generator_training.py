"""Standard data-free generator objective at a task boundary.

    L = lambda_cls * CE + lambda_kd * KL(p_teacher || p_global) + lambda_bn * BN-stat

with uniform weights over the eligible teachers of each label (teacher k is
eligible for y iff y is in k's classes_so_far). This is the historical generator
path of the pre-FedDMS code (README, History) with reliability weighting, gating, FGSM and singleton branches removed; the
tensor operations are kept in the same order so results are bit-identical to that
path under its uniform_all / always_closed controls.
"""

import torch
import torch.nn.functional as F
from torch import nn


def eligible_support(teachers, classes):
    """{y: sorted teacher ids whose classes_so_far contain y}; teachers = {k: (model, labels)}."""
    return {
        int(y): [int(k) for k, (_, labels) in teachers.items() if int(y) in {int(c) for c in labels}]
        for y in classes
    }


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def bn_stat_distance(model, x):
    """Logits and sum over BN2d layers of ||mu - running_mean|| + ||var - running_var|| (biased var)."""
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    captured = []
    hooks = [layer.register_forward_hook(lambda mod, inp, out: captured.append(inp[0])) for layer in layers]
    try:
        logits = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    d = x.new_zeros(())
    for layer, feature in zip(layers, captured):
        ms, qs = feature.mean(dim=(2, 3)), (feature * feature).mean(dim=(2, 3))
        mu = ms.mean(0)
        d = d + torch.norm(mu - layer.running_mean, 2) + torch.norm(qs.mean(0) - mu * mu - layer.running_var, 2)
    return logits, d


def train_generator(generator, student, teachers, support, optimizer, steps, batch_size, nz, device,
                    lambda_cls=1.0, lambda_kd=1.0, lambda_bn=0.1, grad_clip=10.0):
    """Run ``steps`` generator updates. Returns a small log dict (Python numbers only)."""
    use_labels = [y for y in sorted(support) if support[y]]
    if not use_labels or steps <= 0:
        return {"skipped": "no usable labels" if not use_labels else "steps=0"}
    for model, _ in teachers.values():
        freeze(model.to(device))
    generator.train()
    student.eval()
    flags = [p.requires_grad for p in student.parameters()]
    for p in student.parameters():
        p.requires_grad_(False)
    use = torch.tensor(use_labels, device=device)
    batch = min(len(use), int(batch_size))
    first = last = None
    try:
        for step in range(int(steps)):
            labels = use[torch.randperm(len(use), device=device)[:batch]]
            imgs = generator(torch.randn(batch, nz, device=device), labels)
            label_list = labels.tolist()
            experts = sorted({k for y in label_list for k in support[y]})
            outs = [bn_stat_distance(teachers[k][0], imgs) for k in experts]
            lp = torch.stack([F.log_softmax(o[0], dim=-1) for o in outs])  # [K,B,C]
            index = {k: i for i, k in enumerate(experts)}
            mask = torch.zeros(len(experts), batch, dtype=torch.bool)
            for b, y in enumerate(label_list):
                for k in support[y]:
                    mask[index[k], b] = True
            m = mask.to(labels.device).to(lp.dtype)
            n = m.sum(0)
            log_p_theta = F.log_softmax(student(imgs), dim=-1)
            ce = -(m * lp.gather(2, labels.view(1, -1, 1).expand(len(experts), -1, 1)).squeeze(-1)).sum(0) / n
            kd = (m * (lp.exp() * (lp - log_p_theta.unsqueeze(0))).sum(-1)).sum(0) / n
            loss_cls, loss_kd = ce.mean(), kd.mean()
            loss_bn = torch.stack([o[1] for o in outs]).mean()
            loss = lambda_cls * loss_cls + lambda_kd * loss_kd + lambda_bn * loss_bn
            optimizer.zero_grad()
            loss.backward()
            clip = grad_clip if grad_clip > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), clip)
            finite = bool(torch.isfinite(loss) and torch.isfinite(grad_norm))
            if finite:
                optimizer.step()
            last = {"step": step, "loss": float(loss), "cls": float(loss_cls), "kd": float(loss_kd),
                    "bn": float(loss_bn), "grad_norm": float(grad_norm), "finite": finite}
            first = first or last
    finally:
        for p, f in zip(student.parameters(), flags):
            p.requires_grad_(f)
    return {"steps": int(steps), "batch": batch, "use_labels": len(use_labels), "first": first, "last": last}
