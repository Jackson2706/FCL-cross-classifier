"""Steward-gated classifier aggregation T1 (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §6).

Backbone, BN buffers and the rows of not-yet-seen classes: the ordinary FedAvg result (T0, unchanged).
Historical row c (weight and bias):  w_c = sum_{k in S_c} m_{k,c} w_{k,c} / sum_{k in S_c} m_{k,c},
    S_c = accepted uploads whose client retains >= 1 real exemplar of c.
Current-task row c:                  the same with weights n_{k,c} = the client's current real samples of c.
No eligible accepted client for a row: the previous global row is kept and the fallback is recorded.
The accepted set is the server's upload list after dropout / time / finite-value filtering.
"""

import torch


@torch.no_grad()
def steward_gated_head(head, prev_W, prev_b, uploads, hist_classes, current_classes):
    """Overwrite rows of ``head`` (the FedAvg result) in place. ``uploads``: list of dicts
    {"id", "W" [C, D], "b" [C] or None, "retained" {c: m}, "current" {c: n}}. Returns a per-class log."""
    log = {}
    for kind, classes, key in (("historical", hist_classes, "retained"), ("current", current_classes, "current")):
        for c in sorted(int(x) for x in classes):
            elig = [(u, float(u[key].get(c, 0))) for u in uploads if u[key].get(c, 0) > 0]
            total = sum(w for _, w in elig)
            if total <= 0:
                head.weight[c] = prev_W[c].to(head.weight)
                if head.bias is not None:
                    head.bias[c] = prev_b[c].to(head.bias)
                log[c] = {"kind": kind, "eligible": 0, "fallback": "previous global row"}
                continue
            head.weight[c] = sum(w * u["W"][c].to(head.weight) for u, w in elig) / total
            if head.bias is not None:
                head.bias[c] = sum(w * u["b"][c].to(head.bias) for u, w in elig) / total
            log[c] = {"kind": kind, "eligible": len(elig), "weight_total": total,
                      "clients": sorted(int(u["id"]) for u, _ in elig)}
    return log
