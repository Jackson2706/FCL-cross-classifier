"""Method-level tests of the clean framework on the tiny synthetic world (CPU)."""

import pytest
import torch
from feddms_fixtures import CPT, K, T, build_server, genreplay_args, make_world, state_digest
from flcore.common import consolidation, generator_training
from flcore.servers import serverbase
from flcore.servers.server_feddms import FedDMSServer
from flcore.servers.server_genreplay import GenReplayServer


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def matched_args(world, tmp_path, **kw):
    data_dir, proto_dir, _ = world
    base = dict(replay_mode="matched", compat_visualization_draw=False, offlog=False)
    base.update(kw)
    return genreplay_args(data_dir, proto_dir, str(tmp_path / "out"), **base)


def run_digests(server, monkeypatch):
    out = []
    orig = serverbase.Server.eval

    def hook(self, task, glob_iter, flag):
        out.append(state_digest(self))
        return orig(self, task, glob_iter, flag)

    monkeypatch.setattr(serverbase.Server, "eval", hook)
    server.train()
    monkeypatch.undo()
    out.append(state_digest(server))
    return out


def test_b0_has_no_generator_and_never_consolidates(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(generator_training, "train_generator", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(consolidation, "train_classifier", lambda *a, **k: calls.append(1))
    server = build_server(GenReplayServer, matched_args(world, tmp_path, method_id="B01", generator_replay=False))
    server.train()
    assert server.global_generator is None and calls == []
    assert all(c.generator is None for c in server.clients)
    assert len(server.global_eval.matrices["post"]) == T


def test_b03_with_zero_kd_equals_a01(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a01 = run_digests(build_server(GenReplayServer, matched_args(world, tmp_path)), monkeypatch)
    b03 = run_digests(build_server(GenReplayServer, matched_args(world, tmp_path, method_id="B03",
                                                                 consolidation_kd_weight=0.0)), monkeypatch)
    assert a01 == b03


def test_b03_kd_changes_consolidation_and_targets_are_distributions(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}
    orig = consolidation.uniform_teacher_targets

    def spy(*a, **k):
        q = orig(*a, **k)
        seen["q"] = q
        return q

    a01 = run_digests(build_server(GenReplayServer, matched_args(world, tmp_path)), monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(consolidation, "uniform_teacher_targets", spy)  # run_digests undid earlier patches
    b03_server = build_server(GenReplayServer, matched_args(world, tmp_path, method_id="B03",
                                                            consolidation_kd_weight=1.0))
    b03 = run_digests(b03_server, monkeypatch)
    assert a01[:2] == b03[:2]  # identical until the first consolidation
    assert a01[-1]["global"] != b03[-1]["global"]
    q = seen["q"]
    assert torch.allclose(q.sum(1), torch.ones(len(q)), atol=1e-5)
    assert b03_server.boundary_log[-1]["classifier"]["kd_fallback_samples"] == 0


def test_feddms_all_off_equals_a01(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kw = dict(offlog=True, snapshot_dir=str(tmp_path / "snap_a"), snapshot_boundaries=[0, 2], snapshot_rounds=[[1, 0]])
    a01 = run_digests(build_server(GenReplayServer, matched_args(world, tmp_path, **kw)), monkeypatch)
    kw["snapshot_dir"] = str(tmp_path / "snap_f")
    fed = run_digests(build_server(FedDMSServer, matched_args(world, tmp_path, method_id="Ours", **kw)), monkeypatch)
    assert a01 == fed


@pytest.mark.parametrize("mode", ["disabled", "offline"])
def test_wandb_mirror_does_not_change_training(world, tmp_path, monkeypatch, mode):
    from flcore.tracking import WandbTracker, normalize_wandb_config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    plain = run_digests(build_server(GenReplayServer, matched_args(world, tmp_path)), monkeypatch)
    args = matched_args(world, tmp_path, wandb={"enabled": True, "mode": mode, "project": "feddms-test"})
    server = build_server(GenReplayServer, args)
    tracker = WandbTracker(normalize_wandb_config(args), vars(args), str(tmp_path / "out"))
    server.tracker = tracker
    try:
        tracked = run_digests(server, monkeypatch)
    finally:
        tracker.finish()
    assert plain == tracked


def test_global_eval_equals_summed_client_eval_after_send(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = build_server(GenReplayServer, matched_args(world, tmp_path, num_tasks=T))
    server.selected_clients = server.select_clients()
    for c in server.selected_clients:
        c.train(task=0)
    server.receive_models()
    server.aggregate_parameters()
    server.send_models()
    accs = server.global_eval.accuracy(server.global_model)
    for t in range(T):
        correct = total = 0
        for c in server.clients:
            a, n = c.test_metrics(task=t)
            correct, total = correct + a, total + n
        assert total == CPT * server.global_eval.test_per_class
        assert accs[t] == pytest.approx(correct / total, abs=0)


def test_global_eval_is_rng_and_bn_invariant(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = build_server(GenReplayServer, matched_args(world, tmp_path))
    model = server.global_model
    model.train()
    state = torch.random.get_rng_state()
    buffers = [b.clone() for b in model.buffers()]
    server.global_eval.accuracy(model)
    assert torch.equal(state, torch.random.get_rng_state())
    assert model.training
    assert all(torch.equal(a, b) for a, b in zip(buffers, model.buffers()))


def test_global_eval_rejects_wrong_test_count(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = build_server(GenReplayServer, matched_args(world, tmp_path, test_images_per_class=100))
    with pytest.raises(AssertionError, match="shared order"):
        server.global_eval.accuracy(server.global_model)
