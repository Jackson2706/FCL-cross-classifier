"""Parity: A01 in oursv2_compat mode == historical OursV2 under C0, bit for bit.

Both servers run the same tiny synthetic protocol on CPU. After every ordinary
round (Server.eval) and every boundary (Server.eval_task, after the call) we record
digests of the global model, every client model and Adam state, the generator and
its Adam state, the Python/NumPy/Torch RNG states and the accuracy matrix.
A01 additionally runs its RNG-isolated global evaluation and snapshot dumps, so
the test also shows those leave training untouched.

This test is the licence to delete FedRUA; after the deletion it is replaced by the
recorded-digest fixture (tests/fixtures/parity_c0_digests.json).
"""

import json
import os

import pytest
from feddms_fixtures import build_server, c0_args, genreplay_args, make_world, state_digest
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


def a01_records(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    args = genreplay_args(data_dir, proto_dir, str(tmp_path / "out"), offlog=True,
                          snapshot_dir=str(tmp_path / "snap"), snapshot_boundaries=[0, 1, 2, 3],
                          snapshot_rounds=[[1, 0], [1, 1], [3, 0]])
    records = run_recorded(build_server(GenReplayServer, args), monkeypatch)
    assert len(os.listdir(tmp_path / "snap")) == 8 + 3 + 1  # boundaries pre/post + rounds + MANIFEST
    return records


def test_a01_compat_matches_oursv2_c0(world, tmp_path, monkeypatch):
    server_ourv2 = pytest.importorskip("flcore.servers.server_ourv2")
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    reference = run_recorded(build_server(server_ourv2.OursV2, c0_args(data_dir, proto_dir, str(tmp_path / "ref"))),
                             monkeypatch)
    ours = a01_records(world, tmp_path, monkeypatch)
    compare(reference, ours)
    assert len(ours) == 4 * 2 + 4
    # Record the reference so the comparison survives the removal of OursV2.
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w") as handle:
        json.dump([list(r) for r in reference], handle, indent=0, sort_keys=True)


def test_a01_compat_matches_recorded_c0_digests(world, tmp_path, monkeypatch):
    if not os.path.exists(FIXTURE):
        pytest.skip("recorded digests not yet generated")
    with open(FIXTURE) as handle:
        recorded = [tuple(r) for r in json.load(handle)]
    compare(recorded, a01_records(world, tmp_path, monkeypatch))
