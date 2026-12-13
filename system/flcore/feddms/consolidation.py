"""C1 example set and teacher sources for the FedDMS variants (Round 3 Sec. 3, addendum
"Variant mapping").

Example set X = P u S': for every usable label y the frozen probes of y plus
(``samples_per_class`` - |P_y|) generated samples, so |X| matches the B03 synthetic set. Batches
are built exactly as ``flcore.common.consolidation.build_synthetic_set`` (class chunks of 16,
8 chunks per batch, one seeded permutation). Only the KD target source differs:

  uploads           eligible final uploads, uniform mean (B03 / T0)
  probe             frozen barycenter targets on P (when strictly correct), uploads on S' (A02)
  projected_global  pre-consolidation global model with the centrally projected head (A03 / A04)
  steward           shared pre-consolidation backbone + each steward's projected head; teachers of
                    class y are the clients holding assigned probes of y whose projection was
                    FEASIBLE; no steward -> eligible uploads; none -> CE only (A05, A07, A08, FedDMS)
"""

import torch
import torch.nn.functional as F
from flcore.common.consolidation import uniform_teacher_targets


@torch.no_grad()
def build_example_set(generator, use_labels, samples_per_class, nz, device, probe_rows, probe_x,
                      subbatch=16, classes_per_batch=8):
    """Like build_synthetic_set, with the probes of each label placed first.
    ``probe_rows``: {label: bank indices}; ``probe_x``: bank images. Returns
    (x_all, y_all, batches, bank_index per row (-1 = generated))."""
    generator.eval()
    images, chunk_class, chunk_bank = [], [], []
    for y in use_labels:
        rows = probe_rows.get(int(y), [])
        n_gen = max(0, samples_per_class - len(rows))
        labels = torch.full((n_gen,), y, device=device, dtype=torch.long)
        gen = generator(torch.randn(n_gen, nz, device=device), labels) if n_gen else torch.zeros(0, device=device)
        parts = ([probe_x[rows].to(device)] if len(rows) else []) + ([gen] if n_gen else [])
        imgs = torch.cat(parts)
        bank = torch.tensor(list(rows) + [-1] * n_gen, dtype=torch.long)
        for part, bpart in zip(imgs.split(subbatch), bank.split(subbatch)):
            images.append(part)
            chunk_class.append(y)
            chunk_bank.append(bpart)
    order = torch.randperm(len(images)).tolist()
    sizes = [len(p) for p in images]
    x_all = torch.cat(images)
    bank_all = torch.cat(chunk_bank).to(device)
    chunk_id = torch.repeat_interleave(torch.arange(len(images), device=device), torch.tensor(sizes, device=device))
    y_all = torch.tensor(chunk_class, device=device)[chunk_id]
    starts = torch.tensor([0] + sizes).cumsum(0).tolist()
    batches = []
    for start in range(0, len(order), classes_per_batch):
        idx = torch.cat([torch.arange(starts[c], starts[c + 1], device=device)
                         for c in order[start:start + classes_per_batch]])
        batches.append((x_all[idx], y_all[idx], idx))
    return x_all, y_all, batches, bank_all


@torch.no_grad()
def features(model, x, chunk=1024):
    was = model.training
    model.eval()
    out = torch.cat([model.base(x[i:i + chunk]) for i in range(0, len(x), chunk)])
    model.train(was)
    return out


def probe_targets(teachers, support, x_all, y_all, bank_rows, Tbar, ok, device):
    """A02: frozen barycenter on probe rows with a strictly correct T-bar, uploads elsewhere."""
    q = uniform_teacher_targets(teachers, support, x_all, y_all, device)
    use = (bank_rows >= 0)
    if use.any():
        b = bank_rows[use].cpu()
        good = ok[b]
        rows = use.nonzero().squeeze(1)[good.to(device)]
        q[rows] = Tbar[b[good]].float().to(device)
    return q


@torch.no_grad()
def head_targets(feat, heads, rows_of, device, chunk=2048):
    """Mean softmax over heads per row: ``heads`` {k: (W [C, D+1])}, ``rows_of`` {k: bool rows}.
    Rows with no head are NaN."""
    q, cnt = None, torch.zeros(len(feat), device=device)
    for k, W in heads.items():
        rows = rows_of[k]
        if not rows.any():
            continue
        Wf = W.to(device).float()
        idx = rows.nonzero().squeeze(1)
        for part in idx.split(chunk):
            p = F.softmax(feat[part] @ Wf[:, :-1].T + Wf[:, -1], -1)
            q = torch.zeros(len(feat), p.shape[1], device=device) if q is None else q
            q[part] += p
        cnt[idx] += 1
    if q is None:
        return None
    q = q / cnt.clamp_min(1).unsqueeze(1)
    q[cnt == 0] = float("nan")
    return q


def merge_fallback(q_primary, q_fallback):
    """Rows of q_primary that are NaN take q_fallback (still NaN if both are)."""
    if q_primary is None:
        return q_fallback
    if q_fallback is None:
        return q_primary
    bad = torch.isnan(q_primary[:, 0])
    q_primary[bad] = q_fallback[bad]
    return q_primary
