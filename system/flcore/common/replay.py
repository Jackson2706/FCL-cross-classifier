"""Client-side replay budgets.

``oursv2_compat`` keeps the historical floor rule (and its set iteration order)
only so the parity test can compare against the old code. ``matched`` is the rule
every new run uses: the total synthetic budget is split over the missing classes
in sorted id order by largest remainder, optionally in proportion to weights
(FedDMS assignment shares); latents come from a seeded generator, not the global RNG.
"""

import numpy as np
import torch

REPLAY_MODES = {"oursv2_compat", "matched"}


def parse_ratio(value):
    """'real:synth' -> (real, synth) positive floats."""
    parts = str(value).split(":")
    if len(parts) != 2:
        raise ValueError('replay ratio must be "real:synthetic"')
    real, synth = (float(p) for p in parts)
    if not (np.isfinite([real, synth]).all() and real > 0 and synth > 0):
        raise ValueError("replay ratio components must be positive finite numbers")
    return real, synth


def largest_remainder(total, weights):
    """Integer counts summing to ``total``, proportional to ``weights``; ties -> lower index."""
    weights = np.asarray(weights, dtype=np.float64)
    if total < 0 or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("need total >= 0 and non-negative weights with positive sum")
    raw = total * weights / weights.sum()
    counts = np.floor(raw).astype(np.int64)
    for k in sorted(range(len(raw)), key=lambda k: (-(raw[k] - counts[k]), k))[: int(total - counts.sum())]:
        counts[k] += 1
    assert counts.sum() == total
    return counts


def replay_plan(mode, n_real, ratio, classes_so_far, real_classes, weights=None):
    """[(class_id, count)] for the synthetic part of one client's local round."""
    if mode not in REPLAY_MODES:
        raise ValueError(f"replay_mode must be one of {sorted(REPLAY_MODES)}")
    real, synth = parse_ratio(ratio)
    if mode == "oursv2_compat":
        missing = list(set(classes_so_far) - set(real_classes))  # historical order
        if not missing:
            return []
        per = max(1, int(n_real * (synth / real) // len(missing)))
        return [(c, per) for c in missing]
    missing = sorted(int(c) for c in set(classes_so_far) - set(real_classes))
    if weights is not None:  # keep only classes with a positive share
        missing = [c for c in missing if weights.get(c, 0.0) > 0]
    if not missing:
        return []
    total = int(n_real * synth // real)
    w = [1.0] * len(missing) if weights is None else [weights[c] for c in missing]
    return [(c, int(n)) for c, n in zip(missing, largest_remainder(total, w)) if n > 0]


@torch.no_grad()
def synthesize(generator, plan, nz, device, seed=None):
    """Images and labels for a replay plan. ``seed`` given -> private latent stream."""
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
    imgs, labels = [], []
    for class_id, count in plan:
        z = torch.randn(count, nz, generator=gen, device=device) if gen is not None \
            else torch.randn(count, nz).to(device)
        lbl = torch.full((count,), class_id, dtype=torch.long, device=device)
        imgs.append(generator(z, lbl).cpu())
        labels.append(lbl.cpu())
    return torch.cat(imgs), torch.cat(labels)
