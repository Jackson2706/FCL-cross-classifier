"""Server-side consolidation of the global classifier on a fixed synthetic set.

CE on a synthetic set drawn once per boundary (``samples_per_class`` per usable
label, split into class chunks of ``subbatch`` and packed ``classes_per_batch``
chunks per batch in a seeded order), BN layers in eval mode, a fresh optimizer per
boundary, optional C1 transfer term ``lambda_kd * KL(q_y || p_g)`` at T = 1.

The batch construction and tensor operations are those of the historical
historical classifier path under its uniform / always_closed controls, so the
lambda_kd = 0 case is bit-identical to it.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def bn_eval(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


@torch.no_grad()
def build_synthetic_set(generator, use_labels, samples_per_class, nz, device, subbatch=16, classes_per_batch=8):
    """Fixed batches [(x, y, sample_index)] for one boundary. Consumes the global RNG
    exactly as the historical path: one randn per label, then one CPU randperm."""
    generator.eval()
    images, chunk_class = [], []
    for y in use_labels:
        labels = torch.full((samples_per_class,), y, device=device, dtype=torch.long)
        imgs = generator(torch.randn(samples_per_class, nz, device=device), labels)
        for part in imgs.split(subbatch):
            images.append(part)
            chunk_class.append(y)
    order = torch.randperm(len(images)).tolist()
    sizes = [len(p) for p in images]
    x_all = torch.cat(images)
    chunk_id = torch.repeat_interleave(torch.arange(len(images), device=device), torch.tensor(sizes, device=device))
    y_all = torch.tensor(chunk_class, device=device)[chunk_id]
    starts = torch.tensor([0] + sizes).cumsum(0).tolist()
    batches = []
    for start in range(0, len(order), classes_per_batch):
        idx = torch.cat([torch.arange(starts[c], starts[c + 1], device=device)
                         for c in order[start:start + classes_per_batch]])
        batches.append((x_all[idx], y_all[idx], idx))
    return x_all, y_all, batches


@torch.no_grad()
def uniform_teacher_targets(teachers, support, x_all, y_all, device, chunk=2048):
    """q_i = mean softmax (T = 1) of the eligible teachers of y_i; rows with no
    eligible teacher are NaN (caller falls back to CE only for them)."""
    q = torch.zeros(len(x_all), 0, device=device)
    count = torch.zeros(len(x_all), device=device)
    for k, (model, _) in sorted(teachers.items()):
        model.to(device).eval()
        rows = torch.tensor([int(k) in support.get(int(y), ()) for y in y_all.tolist()], device=device)
        if not rows.any():
            continue
        idx = rows.nonzero().squeeze(1)
        for part in idx.split(chunk):
            p = F.softmax(model(x_all[part]), dim=-1)
            if q.shape[1] == 0:
                q = torch.zeros(len(x_all), p.shape[1], device=device)
            q[part] += p
        count[idx] += 1
    if q.shape[1] == 0:
        return None
    q = q / count.clamp_min(1).unsqueeze(1)
    q[count == 0] = float("nan")
    return q


def train_classifier(model, batches, optimizer, epochs, targets=None, lambda_kd=0.0):
    """Returns a log dict. ``targets``: per-sample teacher distributions (rows may be NaN)."""
    before = [p.detach().clone() for p in model.parameters()]
    bn_eval(model)
    use_kd = targets is not None and lambda_kd > 0
    losses, skipped, fallback = [], 0, 0
    if use_kd:
        fallback = int(torch.isnan(targets[:, 0]).sum())
    for epoch in range(int(epochs)):
        total = 0.0
        for index in torch.randperm(len(batches)).tolist():
            x, y, idx = batches[index]
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="none").mean()
            if use_kd:
                q = targets[idx]
                ok = ~torch.isnan(q[:, 0])
                if ok.any():
                    q, log_p = q[ok], F.log_softmax(logits[ok], dim=-1)
                    kl = (q * (q.clamp_min(torch.finfo(q.dtype).tiny).log() - log_p)).sum(-1)
                    loss = loss + lambda_kd * kl.sum() / len(y)
            optimizer.zero_grad()
            loss.backward()
            if torch.isfinite(loss):
                optimizer.step()
            else:
                skipped += 1
            total += float(loss.detach())
        losses.append(total / max(1, len(batches)))
    model.train()
    update = math.sqrt(sum(float((p.detach() - q).pow(2).sum()) for p, q in zip(model.parameters(), before)))
    return {"epochs": int(epochs), "batches": len(batches), "epoch_loss": losses,
            "skipped_nonfinite": skipped, "kd_fallback_samples": fallback, "update_l2": update}
