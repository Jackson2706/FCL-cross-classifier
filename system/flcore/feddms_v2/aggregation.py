"""Classifier-row aggregation, M3 Stage I [A.1]-[A.5] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §5).

Applied in place to ``head`` = the framework's FedAvg result over the ACCEPTED uploads (backbone, BN buffers and
every row averaged with alpha_k = n_k^new / sum n^new [A.1]). Modes:
  fedavg    nothing changes (true FedAvg control)
  ordinary  historical rows: the FedAvg rows (alpha over accepted clients) [A.4]
  steward   historical row c: sum_{k in E_c} beta_kc w_kc, beta = m_kc / sum_{E_c} m, E_c = {accepted k: a_kc = 1,
            m_kc > 0} [A.2]
ordinary and steward share: new row c weighted by n_kc^new over accepted k with n_kc^new > 0 [A.3]; rows of classes
not yet seen keep the previous global weight AND bias [A.5]; an empty contributor set keeps the previous row
(logged fallback). Weight and bias always share the same coefficients.
"""

import torch

MODES = ("fedavg", "ordinary", "steward")


@torch.no_grad()
def aggregate_rows(head, prev_W, prev_b, uploads, hist, new, mode):
    """``uploads``: [{"id", "W" [C, d], "b" [C] or None, "m" {c: m_kc}, "assigned" set, "n_new" {c: n}}] (accepted
    only). Returns {c: record}."""
    if mode not in MODES:
        raise ValueError(f"aggregation mode {mode!r} not in {MODES}")
    log = {}
    if mode == "fedavg":
        return log

    def set_row(c, contrib, kind):
        total = sum(w for _, w in contrib)
        if total <= 0:
            head.weight[c] = prev_W[c].to(head.weight)
            if head.bias is not None:
                head.bias[c] = prev_b[c].to(head.bias)
            log[c] = {"kind": kind, "contributors": 0, "fallback": "previous global row"}
            return
        head.weight[c] = sum(w * u["W"][c].to(head.weight) for u, w in contrib) / total
        if head.bias is not None:
            head.bias[c] = sum(w * u["b"][c].to(head.bias) for u, w in contrib) / total
        log[c] = {"kind": kind, "contributors": len(contrib), "weight_total": float(total),
                  "clients": sorted(int(u["id"]) for u, _ in contrib)}

    hist, new = sorted(int(c) for c in hist), sorted(int(c) for c in new)
    if mode == "steward":
        for c in hist:
            set_row(c, [(u, float(u["m"].get(c, 0))) for u in uploads
                        if c in u["assigned"] and u["m"].get(c, 0) > 0], "historical")
    for c in new:
        set_row(c, [(u, float(u["n_new"].get(c, 0))) for u in uploads if u["n_new"].get(c, 0) > 0], "new")
    for c in sorted(set(range(head.weight.shape[0])) - set(hist) - set(new)):
        head.weight[c] = prev_W[c].to(head.weight)
        if head.bias is not None:
            head.bias[c] = prev_b[c].to(head.bias)
    return log
