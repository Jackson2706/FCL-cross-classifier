"""Parity: A01 with the legacy switches reproduces the recorded C0 trajectory bit for bit.

Before the historical method was removed (CHECKPOINT 1a), A01 with
``replay_mode: legacy_floor`` and ``compat_visualization_draw: true`` was compared
live with it on this synthetic protocol. That reference trajectory is recorded in
tests/fixtures/parity_c0_digests.json: after every ordinary round (Server.eval) and
every boundary (Server.eval_task), digests of the global model, every client model
and Adam state, the generator and its Adam state, the Python/NumPy/Torch RNG states
and the accuracy matrix. A01 runs with RNG-isolated global evaluation and snapshot
dumps on, so the test also shows those leave training untouched.
The digests depend on CPU numerics: they are tied to the feddms env (torch 2.6.0).
"""

import json
import os

import pytest
from feddms_fixtures import build_server, genreplay_args, make_world, state_digest
from flcore.servers import serverbase
from flcore.servers.server_genreplay import GenReplayServer

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "parity_c0_digests.json")


def run_recorded(server, monkeypatch):
    records = []
    orig_eval, orig_eval_task = serverbase.Server.eval, serverbase.Server.eval_task

    def eval_hook(self, task, glob_iter, flag):
        records.append(("round", task, glob_iter, state_digest(self)))
        return orig_eval(self, task, glob_iter, flag)

    def eval_task_hook(self, task, glob_iter, flag):
        out = orig_eval_task(self, task, glob_iter, flag)
        records.append(("boundary", task, glob_iter, state_digest(self)))
        return out

    monkeypatch.setattr(serverbase.Server, "eval", eval_hook)
    monkeypatch.setattr(serverbase.Server, "eval_task", eval_task_hook)
    server.train()
    monkeypatch.undo()
    return records


def compare(a, b):
    assert len(a) == len(b), (len(a), len(b))
    for (ka, ta, ga, da), (kb, tb, gb, db) in zip(a, b):
        assert (ka, ta, ga) == (kb, tb, gb)
        diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
        assert not diff, f"{ka} task={ta} round={ga}: mismatched {diff}"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def test_a01_legacy_matches_recorded_c0_trajectory(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    args = genreplay_args(data_dir, proto_dir, str(tmp_path / "out"), offlog=True,
                          snapshot_dir=str(tmp_path / "snap"), snapshot_boundaries=[0, 1, 2, 3],
                          snapshot_rounds=[[1, 0], [1, 1], [3, 0]])
    records = run_recorded(build_server(GenReplayServer, args), monkeypatch)
    assert len(os.listdir(tmp_path / "snap")) == 8 + 3 + 1  # boundaries pre/post + rounds + MANIFEST
    with open(FIXTURE) as handle:
        recorded = [tuple(r) for r in json.load(handle)]
    assert len(recorded) == 4 * 2 + 4
    compare(recorded, records)


def test_legacy_switches_are_needed(world, tmp_path, monkeypatch):
    """The recorded comparison can fail: dropping the historical draw diverges at boundary 0."""
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    args = genreplay_args(data_dir, proto_dir, str(tmp_path / "out"), compat_visualization_draw=False)
    with open(FIXTURE) as handle:
        recorded = [tuple(r) for r in json.load(handle)]
    with pytest.raises(AssertionError, match="boundary task=0"):
        compare(recorded, run_recorded(build_server(GenReplayServer, args), monkeypatch))
