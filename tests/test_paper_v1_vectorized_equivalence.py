"""The vectorized paper_v1 server stages equal the per-class loop reference (same RNG, same fixture)."""

import copy
import os
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))

import _paper_v1_loop_reference as ref  # noqa: E402  (frozen copy of the loop implementation)
from flcore.servers import fedrua_paper_v1 as new  # noqa: E402
from test_fedrua_paper_v1 import MEAN, STD, _cfg, _pool, _server  # noqa: E402


def _run(module, control, gate):
    pool = _pool({0: [0, 1], 1: [1, 2], 2: [2], 3: [3]})  # singletons: 0, 3
    for k, info in pool.items():
        info["update_factor"] = 0.5 + 0.1 * k
    server = _server(pool)
    cfg = _cfg(paper_reliability_control=control, paper_gate_control=gate)
    cfg = {k.replace("PAPER_V1_", ""): v for k, v in cfg.items()}
    torch.manual_seed(11)
    gen_rec, boundary = module.train_generator(server, cfg, [0, 1, 2, 3], 0, steps=3)
    cls_rec = module.train_classifier(server, cfg, boundary, 0, 8, MEAN, STD)
    params = [p.detach().clone() for p in server.global_model.parameters()]
    gparams = [p.detach().clone() for p in server.global_generator.parameters()]
    return gen_rec, cls_rec, params, gparams


@pytest.mark.parametrize("control,gate", [("none", "calibrated"), ("random_predictive_teachers", "calibrated"),
                                          ("mean_weight_matched", "admission_matched_random"),
                                          ("singleton_neutral", "always_open")])
def test_vectorized_matches_loop_reference(control, gate):
    a, b = _run(ref, control, gate), _run(new, control, gate)
    for key in ("loss", "cls", "kd", "stat"):
        assert a[0]["last_step"][key] == pytest.approx(b[0]["last_step"][key], rel=1e-4, abs=1e-5), key
    for branch in ("multi", "singleton"):
        wa, wb = a[0]["last_step"]["weights"][branch], b[0]["last_step"]["weights"][branch]
        assert (wa is None) == (wb is None)
        if wa:
            assert wa["mean"] == pytest.approx(wb["mean"], rel=1e-4, abs=1e-7)
    ga, gb = a[1]["gate"], b[1]["gate"]
    assert ga["tau"] == pytest.approx(gb["tau"], rel=1e-4)
    assert ga["calibration_dbar"] == pytest.approx(gb["calibration_dbar"], rel=1e-4)
    assert ga["admitted_samples"] == gb["admitted_samples"]
    assert a[1]["weights"]["multi"]["mean"] == pytest.approx(b[1]["weights"]["multi"]["mean"], rel=1e-4)
    assert a[1]["classifier_update_l2"] == pytest.approx(b[1]["classifier_update_l2"], rel=1e-3)
    for x, y in zip(a[2] + a[3], b[2] + b[3]):
        assert torch.allclose(x, y, rtol=1e-3, atol=1e-5)
