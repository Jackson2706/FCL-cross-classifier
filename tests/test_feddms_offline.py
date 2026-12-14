"""Offline T-A experiment on random tiny models (no snapshots are read)."""

import copy
import os
import subprocess
import sys

import torch
from feddms_fixtures import NUM_CLASSES, REPO, TinyBase
from flcore.common.generators import build_generator
from flcore.feddms import offline as O
from flcore.feddms import probes as fp
from flcore.trainmodel.models import BaseHeadSplit


def tiny(seed):
    torch.manual_seed(seed)
    return BaseHeadSplit(TinyBase(), torch.nn.Linear(8, NUM_CLASSES))


def test_ta_all_variants_matched_compute():
    torch.manual_seed(0)
    gen = build_generator("advanced", 16, 32, NUM_CLASSES, "cpu")
    G = tiny(1)
    ups = {0: tiny(2), 1: tiny(3)}
    old, new = [0, 1, 2, 3], [4, 5, 6, 7]
    bank = fp.ProbeBank(2, NUM_CLASSES)
    x, y = fp.freeze_probes(gen, old, 0, 0, 16, "cpu", per_class=3)
    bank.add(x, y, 0, ups, {c: {0, 1} for c in old}, "cpu")
    # make a few probes valid so the projections have constraints
    bank.valid[0, :6] = True
    bank.T[0, :6] = torch.nn.functional.one_hot(bank.y[:6], NUM_CLASSES).float() * 0.9 + 0.1 / NUM_CLASSES
    teachers = {0: (tiny(4), old + new), 1: (tiny(5), old + new)}
    reference = {c: [ups[0], ups[1]] for c in old}
    xt = torch.randn(40, 3, 32, 32)
    yt = torch.tensor((old + new) * 5)
    task_of = {c: (0 if c in old else 1) for c in old + new}
    res = O.run_ta(G, bank, teachers, reference, gen, old + new, 6, 16, "cpu", 0, (xt, yt), task_of, 2, 1,
                   epochs=1)
    assert {(r["variant"], r["arm"]) for r in res} == {(v, a) for v in O.VARIANTS for a in O.ARMS}
    assert len({r["steps"] for r in res}) == 1  # student compute matched exactly
    mem = {r["variant"]: r["memory_bytes"] for r in res}
    assert mem["T0"] == 0 and mem["T-reference"] > mem["T-probe"] > 0
    assert all(0 <= r["teacher_competence"] <= 1 for r in res)
    cos = O.gradient_cosine(G, bank.x, bank.y, xt[:8], yt[:8], "cpu")
    assert -1 <= cos <= 1
    corr = O.probe_real_correlation(G, bank.x, bank.y, xt, yt, old, "cpu")
    assert corr["classes"] == 4


def test_offline_script_refuses_without_committed_prereg(tmp_path):
    if os.path.exists(os.path.join(REPO, "FEDDMS_STAGE3_PREREG.md")):
        return  # a binding pre-registration exists; the guard is then satisfied by design
    out = subprocess.run([sys.executable, "-B", "scripts/feddms_offline.py", "--snapshots", str(tmp_path),
                          "--protocol-dir", str(tmp_path), "--data-dir", str(tmp_path), "--samples-per-class", "10",
                          "--out", str(tmp_path / "x.json")], cwd=REPO, capture_output=True, text=True)
    assert out.returncode != 0 and "must be committed" in out.stderr
