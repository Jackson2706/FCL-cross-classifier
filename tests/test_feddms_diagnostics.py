"""Recovery diagnostics: correct inputs, known answers, and no effect on training."""

import os

import numpy as np
import pytest
import torch
from feddms_fixtures import CPT, build_server, genreplay_args, make_world, state_digest
from flcore.common import diagnostics as D
from flcore.servers.server_genreplay import GenReplayServer


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def _sorted(x, y):
    key = x.flatten(1).sum(1) + 1000 * y.double()
    i = torch.argsort(key)
    return x[i], y[i]


def test_load_rows_matches_global_evaluator_inputs(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    server = build_server(GenReplayServer, genreplay_args(data_dir, proto_dir, str(tmp_path / "o"), replay_mode="matched",
                                                          compat_visualization_draw=False))
    order = np.load(os.path.join(proto_dir, "class_order.npy"))[0]
    xe, ye = server.global_eval._task_data(0)
    xl, yl = D.load_rows(data_dir, order[:CPT], (500, 500 + server.global_eval.test_per_class))
    xe, ye = _sorted(xe, ye)
    xl, yl = _sorted(xl, yl)
    assert torch.equal(ye, yl) and torch.equal(xe, xl)


def test_split_report_and_probe_known_answers():
    task_of = {0: 0, 1: 0, 2: 1, 3: 1}
    y = torch.tensor([0, 1, 2, 3])
    logits = torch.full((4, 4), -9.0)
    for i, c in enumerate([2, 1, 2, 3]):  # sample of class 0 predicted as new-task class 2
        logits[i, c] = 9.0
    rep = D.split_report(logits, y, task_of, b=1)
    assert rep["per_task"] == [0.5, 1.0] and rep["old"] == 0.5 and rep["old_pred_into_new_task"] == 0.5
    g = torch.Generator().manual_seed(0)
    f = torch.randn(400, 8, generator=g)
    yy = torch.arange(400) % 4
    f[:, :4] += 6 * torch.nn.functional.one_hot(yy, 4)  # linearly separable
    assert D.linear_probe(f[:200], yy[:200], f[200:], yy[200:], task_of, 1)["avg_seen"] == 1.0


def test_diagnostics_do_not_change_training(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    states = []
    for on in (False, True):
        args = genreplay_args(data_dir, proto_dir, str(tmp_path / f"o{on}"), replay_mode="matched",
                              compat_visualization_draw=False, consolidation_kd_weight=1.0,
                              recovery_diagnostics=on, recovery_diagnostics_syn_per_class=3)
        server = build_server(GenReplayServer, args)
        server.train()
        states.append(state_digest(server))
    assert states[0] == states[1]
    import glob
    files = glob.glob(str(tmp_path / "**" / "diagnostics.jsonl"), recursive=True)
    assert len(files) == 1 and len(open(files[0]).read().splitlines()) == 4  # one row per boundary
